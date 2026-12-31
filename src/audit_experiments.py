"""Recalculate all saved experiment metrics and audit raw-to-window provenance.

Run only against the trusted local experiment bundle: joblib loads serialized models.
"""
import argparse,csv,hashlib,json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from sklearn.metrics import confusion_matrix,classification_report
import joblib
import torch
from bearing_experiment import model,norm,noise,features,NAMES,SOURCE_IDS,L,FS,synthetic

def read(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def digest(x):return hashlib.sha256(x).hexdigest()
def check_equal(a,b):np.testing.assert_array_equal(a,b)

def audit_data(root,prepared):
    manifest=read(prepared/'manifest.csv')
    assert read(prepared/'manifest.csv')==read(root/'docs/cwru_preprocessing_manifest.csv')
    downloads={r['filename']:r for r in read(root/'docs/cwru_verified_downloads.csv')}
    assert len(manifest)==len(downloads)==16
    assert len({r['channel_sha256'] for r in manifest})==16
    assert {(r['file'],int(r['load'])) for r in manifest}=={(f'{c}_{i}.mat',i) for c in NAMES for i in range(4)}
    sets=defaultdict(list);all_windows={}
    for r in manifest:
        c=int(r['label']);load=int(r['load']);name=r['file']
        assert name==f'{NAMES[c]}_{load}.mat'
        assert r['split']==('train' if load<2 else 'val' if load==2 else 'test')
        assert r['key']==f'X{SOURCE_IDS[c]+load:03d}_DE_time'
        assert int(Path(downloads[name]['url']).stem)==SOURCE_IDS[c]+load
        file=root/'data'/name;fh=digest(file.read_bytes())
        assert fh==r['file_sha256']==downloads[name]['sha256']
        x=np.asarray(loadmat(file)[r['key']],dtype='<f8').ravel()
        assert np.isfinite(x).all() and len(x)==int(r['raw_points'])==int(downloads[name]['raw_points'])
        assert digest(x.tobytes())==r['channel_sha256']
        fs=int(r['source_fs']);res=resample_poly(x,1,fs//FS) if fs!=FS else x.copy()
        assert len(res)==int(r['resampled_points'])
        n=int(r['windows']);assert n==len(res)//L
        windows=res[:n*L].reshape(n,L).astype(np.float32)
        for w in windows:
            key=digest(w.tobytes())
            assert key not in all_windows, f'Duplicate raw window: {name}, {all_windows.get(key)}'
            all_windows[key]=name
        sets[r['split']].append((windows,np.full(n,c),np.full(n,name),np.arange(n)*L))
    # The extra X098 array in record 99 must be ignored; prove its duplication.
    a=loadmat(root/'data/Normal_1.mat');b=loadmat(root/'data/Normal_2.mat')
    check_equal(a['X098_DE_time'],b['X098_DE_time'])
    assert not np.array_equal(b['X098_DE_time'],b['X099_DE_time'])
    arrays={}
    for split,expected in [('train',352),('val',236),('test',236)]:
        raw,y,source,start=[np.concatenate(v) for v in zip(*sets[split])]
        with np.load(prepared/f'{split}.npz',allow_pickle=False) as data:
            for k,v in [('raw',raw),('y',y),('source',source),('start',start),('X',norm(raw)[:,None,:])]:
                check_equal(data[k],v)
            assert len(raw)==expected and np.isfinite(data['X']).all()
        arrays[split]=(raw,y)
        print(f'{split}: {expected} exact raw-to-NPZ windows, counts={np.bincount(y).tolist()}')
    print(f'SHA-256: all 16 file and selected channel records match; {len(all_windows)} distinct raw windows; Normal_2 duplicate channel excluded')
    return arrays

def audit_models(root,prepared,models_root,arrays):
    for folder in ('sim','cwru','cwru_noise_augmented'):
        p=root/'results'/folder
        cfg=json.loads((p/'config.json').read_text())
        if folder=='sim':
            raw,y,_=synthetic(30,60);val_raw,val_y,_=synthetic(20,60)
        else:
            raw,y=arrays['test'];val_raw,val_y=arrays['val']
            assert read(p/'manifest.csv')==read(prepared/'manifest.csv')
        net=model()
        net.load_state_dict(torch.load(models_root/folder/'cnn.pt',map_location='cpu',weights_only=True))
        net.eval()
        assert sum(v.numel() for v in net.parameters())==cfg['parameters']==17220
        clf=joblib.load(models_root/folder/'svm.joblib')
        def cnn(x):
            with torch.no_grad():return np.concatenate([net(t).argmax(1).numpy() for t in torch.from_numpy(norm(x)[:,None,:]).split(64)])
        methods={'CNN':cnn,'SVM':lambda x:clf.predict(features(x))}
        history=read(p/'history.csv')
        assert len(history)==cfg['epochs']==20
        scores=[float(r['val_selection_score']) for r in history]
        assert int(float(history[int(np.argmax(scores))]['epoch']))==cfg['best_epoch']
        # Confirm loaded weights reproduce selected validation score.
        val_acc=float(np.mean(cnn(val_raw)==val_y));acc=[val_acc]
        if cfg['augment_noise']:
            acc += [np.mean(cnn(noise(val_raw,s,np.random.default_rng(5000+s)))==val_y) for s in (5,0)]
        np.testing.assert_allclose([val_acc,np.mean(acc)],[cfg['best_validation_accuracy'],cfg['best_selection_score']],atol=1e-12)
        svm_val=read(p/'svm_validation.csv')
        selected=max(svm_val,key=lambda r:float(r['accuracy']))
        assert int(selected['C'])==cfg['svm_C']==clf.named_steps['svc'].C
        np.testing.assert_allclose(clf.score(features(val_raw),val_y),float(selected['accuracy']))
        records=read(p/'comparison.csv');matrices=read(p/'noise_confusions.csv')
        preds=read(p/'predictions.csv');summary=read(p/'noise_summary.csv')
        stats=defaultdict(list);count=0
        for r in records:
            method=r['method'];cond=r['added_snr_db'];seed=int(r['seed'])
            x=raw if cond=='clean' else noise(raw,int(cond),np.random.default_rng(seed))
            if cond!='clean':
                power=np.mean(raw.astype('float64')**2,axis=1)
                added=np.mean((x.astype('float64')-raw)**2,axis=1)
                np.testing.assert_allclose(10*np.log10(power/added),int(cond),atol=2e-5)
            pred=methods[method](x)
            report=classification_report(y,pred,labels=range(4),target_names=NAMES,zero_division=0,output_dict=True)
            acc=report['accuracy'];f1=report['macro avg']['f1-score']
            np.testing.assert_allclose([acc,f1],[float(r['accuracy']),float(r['macro_f1'])],atol=1e-12)
            cm=confusion_matrix(y,pred,labels=range(4))
            stored=[v for v in matrices if v['method']==method and v['added_snr_db']==cond and int(v['seed'])==seed]
            assert len(stored)==16
            for v in stored:assert cm[NAMES.index(v['true']),NAMES.index(v['predicted'])]==int(v['count'])
            if cond=='clean':
                expect=[v for v in preds if v['method']==method]
                check_equal(pred,[NAMES.index(v['prediction']) for v in expect])
                check_equal(y,[NAMES.index(v['true']) for v in expect])
                saved=json.loads((p/f'{method}_report.json').read_text())
                for cls in NAMES+['macro avg','weighted avg']:
                    for metric in ('precision','recall','f1-score','support'):
                        np.testing.assert_allclose(saved[cls][metric],report[cls][metric],atol=1e-12)
                np.testing.assert_allclose(saved['accuracy'],acc,atol=1e-12)
                check_equal(cm,[[int(v[c]) for c in NAMES] for v in read(p/f'{method}_confusion.csv')])
            stats[method,cond].append([acc,f1]);count+=1
        assert count==26 and len(summary)==10
        for r in summary:
            values=np.array(stats[r['method'],r['added_snr_db']]);assert int(r['repeats'])==len(values)
            mean=values.mean(0);sd=values.std(0,ddof=1) if len(values)>1 else [0,0]
            np.testing.assert_allclose([*mean,*sd],[float(r['accuracy_mean']),float(r['macro_f1_mean']),float(r['accuracy_sd']),float(r['macro_f1_sd'])],atol=1e-12)
        print(f'{folder}: {count} model/condition/seed comparisons, per-class metrics, confusion matrices and summaries PASS; selected epoch={cfg["best_epoch"]}, SVM C={cfg["svm_C"]}')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--prepared',type=Path);p.add_argument('--models-root',type=Path);a=p.parse_args()
    prepared=a.prepared or a.root/'prepared_diagnosis'
    models_root=a.models_root or a.root/'results/reproduced'
    torch.set_num_threads(2)
    audit_models(a.root,prepared,models_root,audit_data(a.root,prepared))
    print('AUDIT PASS')
