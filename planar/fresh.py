"""Collect the MLP input and residual for new held-out prompts.
Use the same HF implementation on all checkpoints. Qwen streams as in stream.py."""
import sys,time
from extract import ROOT,OUT,models,path
import numpy as np,json
def new(m):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoConfig, AutoModel
    from safetensors import safe_open
    isq=m.startswith('Qwen')
    torch.set_num_threads(4)
    tok=Tokenizer.from_file(str(path(m)/'tokenizer.json'))
    words=open('adjectives.txt').read().split()
    prompts=[' '+s+' '+w for s in ['It was a very','She found the most'] for w in words]
    seq=[tok.encode(t,add_special_tokens=False).ids for t in prompts]
    assert len(set(map(len,seq)))==1
    ids=torch.tensor(seq)
    assert len(set(ids[:64,-1].tolist()))==64
    live={}
    def capture(k):
        def grab(mod,args,out):
            live[k]=args[0][:,-1].detach().clone().numpy()
            live[k+'out']=out[:,-1].detach().clone().numpy()
        return grab
    with torch.inference_mode():
        if isq:
            from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
            cfg=AutoConfig.from_pretrained(path(m),local_files_only=True)
            with torch.device('meta'): net=AutoModel.from_config(cfg,attn_implementation='eager')
            net.requires_grad_(False).eval()
            net.rotary_emb=Qwen2RotaryEmbedding(cfg)
            with safe_open(path(m)/'model.safetensors',framework='pt',device='cpu') as f:
                def install(s,k):
                    k.load_state_dict({v:f.get_tensor(s+'.'+v).float() for v in k.state_dict()},assign=True)
                for i,layer in enumerate(net.layers):
                    def pre(mod,args,i=i):install('model.layers.'+str(i),mod)
                    def post(mod,args,out):mod.to_empty(device='meta')
                    layer.register_forward_pre_hook(pre);layer.register_forward_hook(post)
                install('model.norm',net.norm)
                net.norm.register_forward_hook(capture('pre'))
                net.layers[-1].mlp.register_forward_hook(capture('x'))
                net(inputs_embeds=f.get_tensor('model.embed_tokens.weight')[ids].float(),use_cache=False)
        else:
            net=AutoModel.from_pretrained(path(m),dtype=torch.float32,local_files_only=True,
                    attn_implementation='eager',use_safetensors=True).eval().requires_grad_(False)
            net.final_layer_norm.register_forward_hook(capture('pre'))
            net.layers[-1].mlp.register_forward_hook(capture('x'))
            net(input_ids=ids,use_cache=False)
    (OUT/(m+'-fresh-tokens.json')).write_text(json.dumps(dict(prompts=prompts,tokens=seq)))
    np.savez(ROOT/(m+'-fresh.npz'),**live)
    print(m,ids.shape,flush=True)
if __name__=='__main__':
    for m in models:new(m)
