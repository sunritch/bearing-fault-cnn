"""Check preprocessed arrays, source separation and channel hashes."""
from pathlib import Path
import csv,numpy as np
p=Path('prepared_diagnosis')
with (p/'manifest.csv').open() as f:rows=list(csv.DictReader(f))
assert len(rows)==16 and len({r['channel_sha256'] for r in rows})==16
assert {r['split'] for r in rows}=={'train','val','test'}
used=set()
for name,expected in [('train',352),('val',236),('test',236)]:
    with np.load(p/f'{name}.npz') as a:
        assert a['X'].shape==(expected,1,2048) and a['raw'].shape==(expected,2048)
        np.testing.assert_allclose(a['X'].mean(axis=-1),0,atol=1e-6)
        np.testing.assert_allclose(a['X'].std(axis=-1),1,atol=1e-5)
        sources=set(a['source']);assert used.isdisjoint(sources);used|=sources
        print(name,a['X'].shape,np.bincount(a['y']))
print('Data verification PASS')
