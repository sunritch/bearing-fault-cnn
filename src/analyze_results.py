"""Verify saved models and produce combined CWRU robustness plot."""
import argparse,csv
from pathlib import Path
import numpy as np
import torch
import joblib
import matplotlib.pyplot as plt
from bearing_experiment import model,norm,noise,features,NAMES

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepared',type=Path,default=Path('prepared_diagnosis'));p.add_argument('--results',type=Path,default=Path('results/reproduced'));a=p.parse_args()
    torch.set_num_threads(2)
    with np.load(a.prepared/'test.npz') as d:raw,y=d['raw'],d['y']
    for folder in ['cwru','cwru_noise_augmented']:
        net=model();net.load_state_dict(torch.load(a.results/folder/'cnn.pt',map_location='cpu',weights_only=True));net.eval()
        with torch.no_grad():pred=np.concatenate([net(t).argmax(1).numpy() for t in torch.from_numpy(norm(raw)[:,None,:]).split(64)])
        with (a.results/folder/'predictions.csv').open() as f:expected=np.array([NAMES.index(r['prediction']) for r in csv.DictReader(f) if r['method']=='CNN'])
        np.testing.assert_array_equal(pred,expected)
        svm=joblib.load(a.results/folder/'svm.joblib')
        with (a.results/folder/'predictions.csv').open() as f:expected=np.array([NAMES.index(r['prediction']) for r in csv.DictReader(f) if r['method']=='SVM'])
        np.testing.assert_array_equal(svm.predict(features(raw)),expected)
        print(folder,'reload verification PASS')
    fig,ax=plt.subplots(figsize=(8,4.5))
    for folder,method,label in [('cwru','CNN','CNN baseline'),('cwru_noise_augmented','CNN','CNN noise-augmented'),('cwru','SVM','SVM baseline')]:
        with (a.results/folder/'noise_summary.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['method']==method]
        ax.errorbar(range(5),[100*float(r['accuracy_mean']) for r in rows],yerr=[100*float(r['accuracy_sd']) for r in rows],marker='o',capsize=3,label=label)
    ax.set(xticks=range(5),xticklabels=['Original','20','10','5','0'],ylim=(0,105),xlabel='Added SNR (dB)',ylabel='Accuracy (%)',title='CWRU cross-load noise robustness')
    ax.legend(loc='lower left');ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(a.results/'cwru_robustness_comparison.png',dpi=170);plt.close(fig)
if __name__=='__main__':main()
