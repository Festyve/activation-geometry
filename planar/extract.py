"""Cache frozen model measurements, no remote code. Set ROOTDIR for local checkpoint folders."""
import numpy as np, json, os, sys, time
from pathlib import Path
ROOT = Path(os.getenv('ROOTDIR','weights'))
OUT=Path('results')
OUT.mkdir(exist_ok=True)
models=['pythia-14m','pythia-160m','pythia-410m','Qwen2.5-0.5B','Qwen2.5-1.5B']
def path(m):
    p=ROOT/m
    if not p.exists() and m=='pythia-14m' and ROOT.name=='study' and (ROOT.parent/'model.safetensors').exists(): p=ROOT.parent
    return p
def corpus(m):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(path(m)/'tokenizer.json'))
    def word(t):
        # The pilot used single vocabulary rows for space-prefixed words.
        i=tok.token_to_id('Ġ'+t)
        assert i is not None,t
        return i
    pilot=list(zip('New United San Los Great North Hong South Sri World Middle Prime'.split(),
                   'York States Francisco Angeles Britain America Kong Africa Lanka War East Minister'.split()))
    allpairs=[s.split() for s in Path('pairs.txt').read_text().splitlines()]
    groups={}
    for group,pairs,starts in [('pilot',pilot,['I live in','We visited','They went to','He is from']),
            ('pairs',allpairs,['The phrase is','We read about','The next words are','The article mentions'])]:
        rows=[]
        for j,pref in enumerate(starts):
            for i,(x,y) in enumerate(pairs):
                text=' '+pref+' '+x
                ids=tok.encode(text,add_special_tokens=False).ids
                assert ids[-1]==word(x)
                if group=='pilot': assert ids==[word(t) for t in text.split()]
                rows.append((ids,i,j,text))
        groups[group]=([word(b) for a,b in pairs],rows)
    for group,names in [('months','January February March April May June July August September October November December'.split()),('digits',list('123456789'))]:
        rows=[]
        # Qwen separates the space and the digit. Score the next digit after the space.
        extra=' ' if group=='digits' and m.startswith('Qwen') else ''
        target=[tok.encode(('' if extra else ' ')+n,add_special_tokens=False).ids for n in names]
        assert all(len(x)==1 for x in target)
        for k in range(2,6):
            for i in range(k,len(names)):
                text=' '+', '.join(names[i-k:i])+','+extra
                ids=tok.encode(text,add_special_tokens=False).ids
                assert tok.encode(text+('' if extra else ' ')+names[i],add_special_tokens=False).ids==ids+target[i]
                rows.append((ids,i,k-2,text))
        groups[group]=([t[0] for t in target],rows)
    return groups

def extract(m):
    import torch
    from transformers import AutoModelForCausalLM
    start=time.time()
    torch.set_num_threads(4)
    groups=corpus(m)
    model=AutoModelForCausalLM.from_pretrained(path(m),dtype=torch.float32,local_files_only=True,
                  attn_implementation='eager',use_safetensors=True).eval().requires_grad_(False)
    py=m.startswith('pythia')
    net=model.gpt_neox if py else model.model
    last=net.layers[-1].mlp
    norm=net.final_layer_norm if py else net.norm
    d=net.config.hidden_size
    U=model.get_output_embeddings().weight
    print(m,'loaded in',round(time.time()-start,2),'s',flush=True)
    live={}
    def hook(name):
        def capture(module,args,out):
            live[name]=args[0][:,-1].clone()
            live[name+'out']=out[:,-1].clone()
        return capture
    handles=[last.register_forward_hook(hook('x')),norm.register_forward_hook(hook('pre'))]
    if m=='pythia-160m': handles.append(net.layers[5].mlp.register_forward_hook(hook('sae')))
    saved={}
    with torch.inference_mode():
        for group,(choices,rows) in groups.items():
            saved[group+'_choices']=np.array(choices)
            saved[group+'_id']=np.array([r[1] for r in rows])
            saved[group+'_template']=np.array([r[2] for r in rows])
            keys=['x','xout','pre','preout']+(['saeout'] if len(handles)>2 else [])
            arrays={k:np.zeros((len(rows),d),np.float32) for k in keys}
            for n in sorted({len(r[0]) for r in rows}):
                ix=np.array([i for i,r in enumerate(rows) if len(r[0])==n])
                for a in range(0,len(ix),64):
                    b=ix[a:a+64]
                    ids=torch.tensor([rows[i][0] for i in b])
                    out=net(input_ids=ids,use_cache=False).last_hidden_state
                    assert torch.equal(out[:,-1],live['preout'])
                    for k in keys: arrays[k][b]=live[k].numpy()
            score=arrays['preout']@U[choices].numpy().T
            saved[group+'_scores']=score
            print(group,'accuracy',int((score.argmax(1)==saved[group+'_id']).sum()),'/',len(rows),round(time.time()-start,1),flush=True)
            for k,v in arrays.items(): saved[group+'_'+k]=v
            (OUT/(m+'-'+group+'-tokens.json')).write_text(json.dumps({'choices':choices,'rows':rows}))
    for h in handles: h.remove()
    def save(k,p): saved[k]=p.detach().cpu().numpy().copy()
    save('gamma',norm.weight)
    if py: save('beta',norm.bias)
    saved['eps']=np.array(net.config.layer_norm_eps if py else net.config.rms_norm_eps)
    mods=[last.dense_h_to_4h,last.dense_4h_to_h] if py else [last.gate_proj,last.down_proj,last.up_proj]
    for i,mod in enumerate(mods):
        save('W'+str(i),mod.weight)
        if mod.bias is not None: save('b'+str(i),mod.bias)
    for group,(choices,_) in groups.items(): save(group+'_read',U[choices])
    # Cholesky square root of the centered output-head Gram. Right multiplication
    # gives the exact centered-logit norm (RMS over all output rows) in d dimensions.
    gram=np.zeros((d,d),np.float64)
    total=np.zeros(d,np.float64)
    for block in U.split(8192,dim=0):
        a=block.detach().numpy().astype(np.float64)
        total+=a.sum(axis=0)
        gram+=a.T@a
    gram=gram/len(U)-np.outer(total/len(U),total/len(U))
    saved['G']=np.linalg.cholesky(gram)
    test=saved['pilot_preout'][:3].astype(float)
    assert np.allclose(np.linalg.norm(test@saved['G'],axis=1),np.std(test@U.numpy().T,axis=1),rtol=1e-8)
    np.savez(ROOT/(m+'-cache.npz'),**saved)
    print('cached',m,round(time.time()-start,1),'s',flush=True)

if __name__=='__main__':
    for m in sys.argv[1:]: extract(m)
