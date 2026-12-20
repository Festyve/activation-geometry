"""Verify the result tables and key numerical conclusions without fetching weights."""
import re
from pathlib import Path
from summarize import read,models,OUT
import numpy as np
for p in Path('.').glob('*.md'):
    for url in re.findall(r'\]\(([^)]+)\)',p.read_text()):
        if not url.startswith('https://'): assert Path(url).exists(),url
for m in models:
    a=read(m,'effects');f=read(m,'full'); b=read(m,'checks')
    assert len(a)==216 and len(f)==256 and len(read(m,'donors'))==768
    assert len(read(m,'random'))==606 and len(read(m,'controls'))==76
    assert len(np.unique(a[a['task']=='pairs']['item']))==96
    assert np.all(b['proj_error']<1e-10)
    assert np.all(b['projected_oblique_lb']<=b['projected_oracle']+1e-12)
    if m!='pythia-14m':
        t=f[f['amp']==1]
        assert np.mean(t['fit'])<np.mean(t['pca'])
    for key in ['weighted','fit','fisher','pca','jac','displacement']:
        assert np.isfinite(f[key]).all() and f[key].min()>-1e-12
    print(m,'checked')
x=np.genfromtxt(OUT/'sae_all_high_matches.csv',names=True,encoding='utf8',dtype=None,delimiter=',')
pairs=[{(r['u'],r['v']) for r in x if r['seed']==i} for i in [1,2]]
assert len(pairs[0]&pairs[1])==754
s=np.genfromtxt(OUT/'sae_downstream.csv',names=True,encoding='utf8',dtype=None,delimiter=',')
assert (s['fd_fit']<s['fd_seed0']).sum()==4
print('SAE checks passed.')
