"""Qwen with one layer materialized at a time. All model computations float32.
Right padding has no influence at real positions because attention is causal.
"""
import time,sys
from extract import *
def stream(m):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig,AutoModel
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    start=time.time()
    torch.set_num_threads(4)
    groups=corpus(m)
    cfg=AutoConfig.from_pretrained(path(m),local_files_only=True)
    assert cfg.tie_word_embeddings and cfg.model_type=='qwen2'
    with torch.device('meta'): net=AutoModel.from_config(cfg,attn_implementation='eager')
    net.requires_grad_(False).eval()
    net.rotary_emb=Qwen2RotaryEmbedding(cfg)
    d=cfg.hidden_size
    rows=[r for c,rs in groups.values() for r in rs]
    end=torch.tensor([len(r[0])-1 for r in rows])
    ids=torch.zeros(len(rows),end.max().item()+1,dtype=torch.long)
    for i,r in enumerate(rows): ids[i,:len(r[0])]=torch.tensor(r[0])
    def pick(x): return x[torch.arange(len(rows)),end].detach().cpu().numpy().copy()
    saved={}; live={}
    with torch.inference_mode(), safe_open(path(m)/'model.safetensors',framework='pt',device='cpu') as f:
        U=f.get_tensor('model.embed_tokens.weight')
        def install(s,k):
            k.load_state_dict({v:f.get_tensor(s+'.'+v).float() for v in k.state_dict()},assign=True)
        def load_hook(i):
            def before(mod,args): install('model.layers.'+str(i),mod)
            def after(mod,args,out):
                if i!=cfg.num_hidden_layers-1: mod.to_empty(device='meta')
                if i%4==3: print(i+1,'layers',round(time.time()-start,2),flush=True)
            return before,after
        for i,layer in enumerate(net.layers):
            pre,post=load_hook(i)
            layer.register_forward_pre_hook(pre);layer.register_forward_hook(post)
        install('model.norm',net.norm)
        def grab(mod,args,out): live.update(x=pick(args[0]),xout=pick(out))
        def final(mod,args,out): live.update(pre=pick(args[0]),preout=pick(out))
        last=net.layers[-1].mlp
        last.register_forward_hook(grab);net.norm.register_forward_hook(final)
        print(m,ids.shape,flush=True)
        out=net(inputs_embeds=U[ids].float(),use_cache=False)
        assert np.array_equal(live['preout'],pick(out.last_hidden_state))
        offset=0
        for group,(choices,rr) in groups.items():
            saved[group+'_choices']=np.array(choices)
            saved[group+'_id']=np.array([r[1] for r in rr])
            saved[group+'_template']=np.array([r[2] for r in rr])
            for k,v in live.items(): saved[group+'_'+k]=v[offset:offset+len(rr)]
            offset+=len(rr)
            read=U[choices].float().numpy()
            saved[group+'_read']=read
            score=saved[group+'_preout']@read.T
            saved[group+'_scores']=score
            print(group,'accuracy',int((score.argmax(1)==saved[group+'_id']).sum()),'/',len(rr),flush=True)
            (OUT/(m+'-'+group+'-tokens.json')).write_text(json.dumps({'choices':choices,'rows':rr}))
        saved['gamma']=net.norm.weight.numpy()
        saved['eps']=np.array(cfg.rms_norm_eps)
        for j,mod in enumerate([last.gate_proj,last.down_proj,last.up_proj]): saved['W'+str(j)]=mod.weight.numpy()
        gram=np.zeros((d,d));total=np.zeros(d)
        test=saved['pilot_preout'][:3].astype(float)
        checks=[]
        for block in U.split(8192,dim=0):
            a=block.double().numpy()
            total+=a.sum(axis=0)
            gram+=a.T@a
            checks.append(test@a.T)
        gram=gram/len(U)-np.outer(total/len(U),total/len(U))
        saved['G']=np.linalg.cholesky(gram)
        assert np.allclose(np.linalg.norm(test@saved['G'],axis=1),np.std(np.hstack(checks),axis=1),rtol=1e-8)
        np.savez(ROOT/(m+'-cache.npz'),**saved)
        print('cached',m,round(time.time()-start,1),'s',flush=True)
if __name__=='__main__':stream(sys.argv[1])
