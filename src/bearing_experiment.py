"""Four-class bearing fault diagnosis: simulation, CWRU, CNN, SVM and robustness."""
import argparse, copy, csv, json, hashlib, platform, random
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly, hilbert
from scipy.stats import kurtosis, skew
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
NAMES=['Normal','Inner','Outer','Ball']
FS,L=12000,2048
RATIOS=[0,5.4152,3.5848,4.7135]
RPM=[1797,1772,1750,1730]
SOURCE_IDS=[97,109,135,122]

def csv_write(path, headers, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(rows)

def noise(x,snr,rng):
    z=rng.normal(size=x.shape)
    return (x+z*np.sqrt(np.mean(x*x,axis=-1,keepdims=True)/(10**(snr/10)*np.maximum(np.mean(z*z,axis=-1,keepdims=True),1e-12)))).astype(np.float32)

def norm(x):
    return ((x-x.mean(axis=-1,keepdims=True))/np.maximum(x.std(axis=-1,keepdims=True),1e-6)).astype(np.float32)

def simulate(c,rng,n=L,snr=5,fr=None):
    t=np.arange(n)/FS; fr=rng.uniform(28.8,30) if fr is None else fr
    x=.08*np.sin(2*np.pi*fr*t+rng.uniform(0,2*np.pi))
    if c:
        rate=fr*RATIOS[c]; u=np.arange(420)/FS
        h=np.exp(-rng.uniform(180,360)*u)*np.sin(2*np.pi*rng.uniform(2200,3200)*u)
        for tk in np.arange(rng.uniform(0,1/rate),t[-1],1/rate):
            tk+=rng.normal(0,.00015); j=round(tk*FS)
            if not 0<=j<n:continue
            a=rng.uniform(.7,1.3)
            if c in (1,3): a*=1+.65*np.cos(2*np.pi*fr*(1 if c==1 else .39828)*tk)
            m=min(len(h),n-j); x[j:j+m]+=a*h[:m]
    return noise(x,snr,rng)

def amplitude_spectrum(x):
    """Hann-windowed, mean-removed one-sided FFT amplitude."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("Expected a finite one-dimensional record of at least 3 samples")
    window = np.hanning(len(x))
    frequency = np.fft.rfftfreq(len(x), 1 / FS)
    amplitude = 2 * np.abs(np.fft.rfft((x - x.mean()) * window)) / window.sum()
    # DC and, for even record lengths, Nyquist have no negative-frequency partner.
    amplitude[0] *= .5
    if len(x) % 2 == 0:
        amplitude[-1] *= .5
    return frequency, amplitude

def signal_plot(x,name,rpm,out,kind):
    f,amp=amplitude_spectrum(np.abs(hilbert(x)))
    c=NAMES.index(name);target=RATIOS[c]*rpm/60;peak=''
    fig,ax=plt.subplots(1,2,figsize=(11,3.5))
    ax[0].plot(np.arange(L)/FS,x[:L],lw=.65,color='#23658c')
    ax[0].set(xlabel='Time (s)',ylabel='Amplitude',title='Vibration waveform')
    ax[1].plot(f,amp,lw=.85,color='#23658c')
    ax[1].set(xlim=(0,450),xlabel='Frequency (Hz)',ylabel='Envelope amplitude',title='Hilbert envelope spectrum')
    if c:
        for k in (1,2,3):
            if k*target<=450:ax[1].axvline(k*target,color='#d57832',ls='--',lw=1,label='Theoretical harmonics' if k==1 else None)
        ax[1].legend(fontsize=8)
        mask=np.abs(f-target)<=5
        if mask.any():peak=float(f[mask][amp[mask].argmax()])
    fig.suptitle(f'{kind}: {name} | {rpm:.0f} rpm')
    fig.tight_layout();fig.savefig(out/f'{name}_signal.png',dpi=160);plt.close(fig)
    return [name,rpm,rpm/60,target if c else '',peak,FS/len(x)]

def plots(out):
    rng=np.random.default_rng(7)
    rows=[signal_plot(simulate(c,rng,FS*2,fr=30),name,1800,out,'Simulation') for c,name in enumerate(NAMES)]
    csv_write(out/'frequency_check.csv',['class','rpm','shaft_hz','theory_hz','local_peak_hz','resolution_hz'],rows)

def synthetic(seed,n):
    rng=np.random.default_rng(seed)
    return np.array([simulate(c,rng,snr=rng.uniform(0,12)) for c in range(4) for _ in range(n)]),np.repeat(np.arange(4),n),[(f'sim_{seed}_{c}_{i}',0) for c in range(4) for i in range(n)]

def real(root,loads,normal_fs,fault_fs,manifest,split,plot_dir=None):
    xs=[];ys=[];provenance=[];freq=[]
    for load in loads:
        for c,name in enumerate(NAMES):
            p=root/f'{name}_{load}.mat';mat=loadmat(p)
            key=f'X{SOURCE_IDS[c]+load:03d}_DE_time'
            if key not in mat:raise ValueError(f'{p}: missing expected {key}')
            x=np.asarray(mat[key],dtype=np.float64).ravel()
            if not np.isfinite(x).all():raise ValueError(f'{p}: nonfinite samples')
            fs=normal_fs if c==0 else fault_fs
            r=resample_poly(x,1,fs//FS) if fs!=FS else x.copy()
            n=len(r)//L
            if n==0:raise ValueError(f'{p}: too short')
            xs.append(r[:n*L].reshape(n,L).astype(np.float32));ys.extend([c]*n)
            rpmkeys=[k for k in mat if k.upper().replace('_','')==f'X{SOURCE_IDS[c]+load:03d}RPM']
            if len(rpmkeys)>1:raise ValueError(f'{p}: ambiguous RPM fields: {rpmkeys}')
            if rpmkeys:
                value=np.asarray(mat[rpmkeys[0]])
                if value.size!=1 or not np.issubdtype(value.dtype,np.number) or np.iscomplexobj(value):
                    raise ValueError(f'{p}: RPM must be a finite positive real scalar')
                rpm=float(value.item())
                if not np.isfinite(rpm) or rpm<=0:raise ValueError(f'{p}: RPM must be a finite positive real scalar')
                rpm_source='MAT'
            else:
                rpm=RPM[load];rpm_source='nominal'
            manifest.append([split,p.name,c,load,key,fs,len(x),len(r),n,rpm,rpm_source,hashlib.sha256(p.read_bytes()).hexdigest(),hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()])
            provenance.extend([(p.name,i*L) for i in range(n)])
            if plot_dir is not None:
                plot_dir.mkdir(parents=True,exist_ok=True)
                freq.append(signal_plot(r[:FS*2],name,rpm,plot_dir,'CWRU 3 HP'))
    if plot_dir is not None:csv_write(plot_dir/'frequency_check.csv',['class','rpm','shaft_hz','theory_hz','local_peak_hz','resolution_hz'],freq)
    return np.concatenate(xs),np.array(ys),provenance

def model():
    from torch import nn
    def b(a,c,k,s):return nn.Sequential(nn.Conv1d(a,c,k,s,padding=k//2),nn.BatchNorm1d(c),nn.ReLU(),nn.MaxPool1d(2))
    return nn.Sequential(b(1,16,63,4),b(16,32,7,1),b(32,64,5,1),nn.AdaptiveAvgPool1d(8),nn.Flatten(),nn.Dropout(.2),nn.Linear(512,4))

def features(x):
    x=norm(x);rms=np.sqrt(np.mean(x*x,axis=1));peak=np.max(np.abs(x),axis=1)
    spec=np.abs(np.fft.rfft(x,axis=1))**2
    bands=np.array([a.sum(axis=1) for a in np.array_split(spec,8,axis=1)]).T
    env=np.abs(hilbert(x,axis=1));es=np.abs(np.fft.rfft(env-env.mean(axis=1,keepdims=True),axis=1))**2
    eb=np.array([es[:,i:j].sum(axis=1) for i,j in [(1,10),(10,20),(20,28),(28,36),(36,80)]]).T
    return np.nan_to_num(np.column_stack([np.ptp(x,axis=1),peak/np.maximum(rms,1e-8),kurtosis(x,axis=1),skew(x,axis=1),bands/np.maximum(spec.sum(axis=1,keepdims=True),1e-8),eb/np.maximum(es.sum(axis=1,keepdims=True),1e-8)]))

def run(a):
    out=a.out
    if out.exists() and any(out.iterdir()):raise ValueError(f'Output directory not empty: {out}')
    out.mkdir(parents=True,exist_ok=True)
    if a.mode=='plot':plots(out);return
    if a.mode=='sim':
        plots(out);tr,va,te=synthetic(10,240),synthetic(20,60),synthetic(30,60)
    else:
        m=[]
        tr,va,te=[real(a.data,loads,a.normal_fs,a.fault_fs,m,s,out/'signals' if s=='test' else None) for loads,s in [([0,1],'train'),([2],'val'),([3],'test')]]
        if len({r[-1] for r in m})!=16:raise ValueError('Duplicated selected signal content')
        csv_write(out/'manifest.csv',['split','file','label','load','key','source_fs','raw_points','resampled_points','windows','rpm','rpm_source','file_sha256','channel_sha256'],m)
    cfg={'mode':a.mode,'augment_noise':a.augment_noise,'seed':a.seed,'epochs':a.epochs,'target_fs':FS,'window':L,'stride':L,'normal_fs':a.normal_fs,'fault_fs':a.fault_fs,'classes':NAMES,'python':platform.python_version(),'counts':{s:{n:int((d[1]==c).sum()) for c,n in enumerate(NAMES)} for s,d in zip(['train','val','test'],[tr,va,te])}}
    if a.mode=='cwru':cfg.update(train_loads=[0,1],validation_loads=[2],test_loads=[3])
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    if a.prepare_only:
        for s,d in zip(['train','val','test'],[tr,va,te]):
            np.savez_compressed(out/f'{s}.npz',X=norm(d[0])[:,None,:],y=d[1],raw=d[0],source=np.array([v[0] for v in d[2]]),start=np.array([v[1] for v in d[2]]))
        return
    import torch
    from torch import nn
    from torch.utils.data import DataLoader,TensorDataset
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True)
    net=model();cfg.update(torch=torch.__version__,parameters=sum(p.numel() for p in net.parameters()))
    opt=torch.optim.Adam(net.parameters(),lr=.001);loss=nn.CrossEntropyLoss()
    def loader(d,shuffle=False):
        return DataLoader(TensorDataset(torch.from_numpy(norm(d[0])[:,None,:]),torch.from_numpy(d[1]).long()),batch_size=64,shuffle=shuffle)
    def predict(x):
        net.eval()
        with torch.no_grad():return np.concatenate([net(t).argmax(1).numpy() for t in torch.from_numpy(norm(x)[:,None,:]).split(64)])
    best=-1;history=[];aug_rng=np.random.default_rng(a.seed+500)
    noisy_val=[noise(va[0],snr,np.random.default_rng(5000+snr)) for snr in (5,0)] if a.augment_noise else []
    for ep in range(a.epochs):
        net.train();total=0;epoch_train=tr
        if a.augment_noise:
            xx=tr[0].copy();choices=aug_rng.choice([-1,20,10,5,0],size=len(xx),p=[.4,.1,.15,.2,.15])
            for snr in (20,10,5,0):
                mask=choices==snr
                if mask.any():xx[mask]=noise(xx[mask],snr,aug_rng)
            epoch_train=(xx,tr[1],tr[2])
        for x,y in loader(epoch_train,True):
            opt.zero_grad();v=loss(net(x),y);v.backward();opt.step();total+=v.item()*len(y)
        acc=np.mean(predict(va[0])==va[1]);score=float(np.mean([acc]+[np.mean(predict(x)==va[1]) for x in noisy_val]))
        history.append([ep+1,total/len(tr[1]),acc,score])
        if score>best:best=score;state=copy.deepcopy(net.state_dict());best_epoch=ep+1
        print(ep+1,history[-1],flush=True)
    net.load_state_dict(state);torch.save(state,out/'cnn.pt')
    cfg.update(best_epoch=best_epoch,best_validation_accuracy=float(history[best_epoch-1][2]),best_selection_score=float(best))
    np.savetxt(out/'history.csv',history,delimiter=',',header='epoch,train_loss,val_accuracy,val_selection_score',comments='')
    h=np.array(history)
    for i,title in [(1,'Training loss'),(2,'Validation accuracy')]:
        fig,ax=plt.subplots();ax.plot(h[:,0],h[:,i]);ax.set(xlabel='Epoch',ylabel=title);fig.tight_layout();fig.savefig(out/(title.replace(' ','_')+'.png'));plt.close(fig)
    ft,fv=features(tr[0]),features(va[0]);candidates=[]
    for C in (1,10,100):
        clf=make_pipeline(StandardScaler(),SVC(C=C,gamma='scale',class_weight='balanced'));clf.fit(ft,tr[1]);candidates.append((float(clf.score(fv,va[1])),C,clf))
    best_svm=max(candidates,key=lambda i:i[0]);svm=best_svm[2];joblib.dump(svm,out/'svm.joblib')
    csv_write(out/'svm_validation.csv',['C','accuracy'],[(c,v) for v,c,_ in candidates])
    cfg['svm_C']=best_svm[1];(out/'config.json').write_text(json.dumps(cfg,indent=2))
    methods={'CNN':predict,'SVM':lambda x:svm.predict(features(x))}
    rows=[];predictions=[];cm_rows=[]
    for name,fn in methods.items():
        for cond in ['clean',20,10,5,0]:
            for seed in ([-1] if cond=='clean' else [101,102,103]):
                x=te[0] if cond=='clean' else noise(te[0],cond,np.random.default_rng(seed));pred=fn(x)
                report=classification_report(te[1],pred,labels=range(4),target_names=NAMES,zero_division=0,output_dict=True)
                matrix=confusion_matrix(te[1],pred,labels=range(4))
                rows.append([name,cond,seed,report['accuracy'],report['macro avg']['f1-score']])
                cm_rows.extend([name,cond,seed,NAMES[i],NAMES[j],int(matrix[i,j])] for i in range(4) for j in range(4))
                if cond=='clean':
                    (out/f'{name}_report.json').write_text(json.dumps(report,indent=2))
                    predictions.extend([name,i,te[2][i][0],te[2][i][1],NAMES[y],NAMES[p],int(y==p)] for i,(y,p) in enumerate(zip(te[1],pred)))
                    csv_write(out/f'{name}_confusion.csv',['true/pred',*NAMES],[[n,*r] for n,r in zip(NAMES,matrix)])
                    ConfusionMatrixDisplay(matrix,display_labels=NAMES).plot(cmap='Blues');plt.tight_layout();plt.savefig(out/f'{name}_confusion.png',dpi=150);plt.close()
    csv_write(out/'comparison.csv',['method','added_snr_db','seed','accuracy','macro_f1'],rows)
    csv_write(out/'predictions.csv',['method','window_id','source','start_12k','true','prediction','correct'],predictions)
    csv_write(out/'noise_confusions.csv',['method','added_snr_db','seed','true','predicted','count'],cm_rows)
    summary=[];fig,ax=plt.subplots(figsize=(7,4));conditions=['clean',20,10,5,0]
    for name in methods:
        means=[];stds=[]
        for cond in conditions:
            arr=np.array([r[3:] for r in rows if r[0]==name and r[1]==cond]);avg=arr.mean(axis=0);sd=arr.std(axis=0,ddof=1) if len(arr)>1 else np.zeros(2)
            summary.append([name,cond,len(arr),avg[0],sd[0],avg[1],sd[1]]);means.append(avg[0]*100);stds.append(sd[0]*100)
        ax.errorbar(range(5),means,yerr=stds,marker='o',capsize=3,label=name)
    ax.set(xticks=range(5),xticklabels=['Original','20','10','5','0'],xlabel='Added SNR (dB)',ylabel='Accuracy (%)',title='Noise robustness');ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'noise_robustness.png',dpi=160);plt.close(fig)
    csv_write(out/'noise_summary.csv',['method','added_snr_db','repeats','accuracy_mean','accuracy_sd','macro_f1_mean','macro_f1_sd'],summary)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['plot','sim','cwru'],default='sim');p.add_argument('--data',type=Path,default=Path('data'));p.add_argument('--out',type=Path)
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--normal-fs',type=int,choices=[12000,48000],default=48000);p.add_argument('--fault-fs',type=int,choices=[12000,48000],default=48000)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--threads',type=int,default=2);p.add_argument('--prepare-only',action='store_true');p.add_argument('--augment-noise',action='store_true')
    a=p.parse_args()
    if min(a.epochs,a.threads)<1:p.error('epochs and threads must be positive')
    if a.prepare_only and (a.mode!='cwru' or a.augment_noise):p.error('prepare-only requires cwru and no augmentation')
    if not a.out:a.out=Path('prepared_diagnosis' if a.prepare_only else f'results/reproduced/{a.mode}'+('_noise_augmented' if a.augment_noise else ''))
    run(a)
