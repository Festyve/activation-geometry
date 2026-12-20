"""Verify plain data and Safetensors files. Pass --download to fetch missing files."""
from extract import ROOT,path,models
import hashlib,json,sys,subprocess

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def entries():
    for m in models:
        repo=('EleutherAI/' if 'pythia' in m else 'Qwen/')+m
        for f in ['config.json','tokenizer.json','model.safetensors']+([] if m=='pythia-14m' else ['tokenizer_config.json']):
            yield path(m)/f, f'https://huggingface.co/{repo}/resolve/main/{f}'
    for seed in ['seed0','seed1','seed2']:
        for f in ['sae.safetensors','cfg.json']:
            yield ROOT/seed/f, f'https://huggingface.co/dwightware4/sae-pythia-160m-32k-3seeds/resolve/main/{seed}/{f}'
if __name__=='__main__':
    if '--record' in sys.argv:
        hashes={url:digest(p) for p,url in entries()}
        open('hashes.json','w').write(json.dumps(hashes,indent=2))
    else:
        hashes=json.load(open('hashes.json'))
        for p,url in entries():
            if not p.exists() and '--download' in sys.argv:
                p.parent.mkdir(exist_ok=True,parents=True)
                part=p.with_suffix(p.suffix+'.part')
                subprocess.run(['curl','-fLsS','--retry','3',url,'-o',str(part)],check=True)
                if digest(part)!=hashes[url]:raise ValueError('Digest mismatch for '+url)
                part.rename(p)
            if digest(p)!=hashes[url]:raise ValueError('Digest mismatch for '+url)
            print('verified',p)
