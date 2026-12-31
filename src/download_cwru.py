"""Download and validate the exact 16 official CWRU MAT records."""
import argparse,csv,hashlib
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
from scipy.io import loadmat
import numpy as np

def validate(p,ident):
    mat=loadmat(p)
    x=np.asarray(mat[f'X{ident:03d}_DE_time']).ravel()
    if len(x)<8192 or not np.isfinite(x).all():raise ValueError(f'Invalid waveform: {p}')
    return len(x),hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=Path('data'));p.add_argument('--manifest',type=Path,default=Path(__file__).resolve().parents[1]/'docs/cwru_download_manifest.csv');a=p.parse_args()
    a.data.mkdir(parents=True,exist_ok=True)
    with a.manifest.open() as f:rows=list(csv.DictReader(f))
    def fetch(row):
        path=a.data/row['filename'];ident=int(Path(row['url']).stem)
        if not path.exists():
            temp=path.with_suffix('.part')
            try:
                with urlopen(row['url'],timeout=120) as src,temp.open('wb') as dst:
                    while chunk:=src.read(1024*1024):dst.write(chunk)
                validate(temp,ident);temp.replace(path)
            finally:temp.unlink(missing_ok=True)
        n,sha=validate(path,ident)
        print(f'{path.name}: {n} points, verified',flush=True)
        return {**row,'raw_points':n,'sha256':sha}
    with ThreadPoolExecutor(max_workers=4) as ex:result=list(ex.map(fetch,rows))
    with (a.data/'verified_downloads.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=result[0].keys());w.writeheader();w.writerows(result)
if __name__=='__main__':main()
