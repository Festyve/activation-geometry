"""Exploratory test on EleutherAI/pythia-14m, NumPy only.
Usage: python3 pythia_pilot.py PATH_TO_WEIGHTS_DIRECTORY
The directory needs model.safetensors, config.json and tokenizer.json.
Keep activation_test.py in the same directory as this script.
"""
from pathlib import Path
import sys, json, hashlib, math
import numpy as np
from activation_test import audit
root = Path(sys.argv[1])
for filename, digest in [('model.safetensors','116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1'),
                         ('config.json','f97f966a66c444890ed461fff2a51eefb15d74303df05b948124719f199b0b17'),
                         ('tokenizer.json','870f4e2baa6b683221fa52004d5d6f40ab8c9d31961617304b78c910c2c3caf2')]:
    if hashlib.sha256((root/filename).read_bytes()).hexdigest()!=digest:
        raise ValueError('Different file version: '+filename)
vocab=json.loads((root/'tokenizer.json').read_text())['model']['vocab']
with (root/'model.safetensors').open('rb') as f:
    meta=json.loads(f.read(int.from_bytes(f.read(8),'little')))
    start=f.tell()
    W={}
    for k,item in meta.items():
        if k=='__metadata__': continue
        assert item['dtype']=='F16'
        a,b=item['data_offsets']
        f.seek(start+a)
        W[k.removeprefix('gpt_neox.')]=np.frombuffer(f.read(b-a),'<f2').reshape(item['shape']).astype(float)

def linear(x,k): return x@W[k+'.weight'].T+W[k+'.bias']
def scale(x): return np.sqrt(x.var(-1,keepdims=True)+1e-5)
def norm(x,k): return (x-x.mean(-1,keepdims=True))/scale(x)*W[k+'.weight']+W[k+'.bias']
erf=np.vectorize(math.erf,otypes=[float])
def gelu(x): return .5*x*(1+erf(x/math.sqrt(2)))
def attn(x,k):
    n=x.shape[1]
    q,l,v=linear(x,k+'query_key_value').reshape(len(x),n,4,3,32).transpose(3,0,2,1,4)
    theta=np.arange(n)[:,None]*10000.**(-np.arange(4)/4)
    def rotate(t):
        a,b=t[...,:4],t[...,4:8]
        c,s=np.cos(theta),np.sin(theta)
        return np.concatenate([a*c-b*s,b*c+a*s,t[...,8:]],axis=-1)
    z=rotate(q)@rotate(l).swapaxes(-1,-2)/np.sqrt(32)
    z=np.where(np.tri(n,dtype=bool),z,-np.inf)
    z=np.exp(z-z.max(-1,keepdims=True))
    y=(z/z.sum(-1,keepdims=True))@v
    return linear(y.transpose(0,2,1,3).reshape(x.shape),k+'dense')
def forward(ids):
    x=W['embed_in.weight'][ids]
    for i in range(6):
        k=f'layers.{i}.'
        a=attn(norm(x,k+'input_layernorm'),k+'attention.')
        r=norm(x,k+'post_attention_layernorm')
        if i==5: return r[:,-1], (x+a)[:,-1]
        x=x+a+linear(gelu(linear(r,k+'mlp.dense_h_to_4h')),k+'mlp.dense_4h_to_h')

def dataset(names):
    choices=np.array([vocab['Ġ'+t] for t in names])
    rows=[]
    if names[0]=='York':
        first='New United San Los Great North Hong South Sri World Middle Prime'.split()
        for count,prefix in enumerate(['I live in','We visited','They went to','He is from'],start=2):
            ids=np.array([[vocab['Ġ'+t] for t in prefix.split()+[a]] for a in first])
            r,res=forward(ids)
            target=np.arange(len(first))
            rows.append((r,res,target,target*0+count))
        return choices,[np.concatenate(t) for t in zip(*rows)]
    for count in (2,3,4,5):
        target=np.arange(count,len(choices))
        ids=np.stack([np.array([[m,vocab[',']] for m in choices[j-count:j]]).ravel() for j in target])
        r,res=forward(ids)
        rows.append((r,res,target,target*0+count))
    return choices, [np.concatenate(t) for t in zip(*rows)]

A='layers.5.mlp.dense_h_to_4h'
B='layers.5.mlp.dense_4h_to_h'
def run(label,names,disjoint=False):
    choices,(r,res,y,count)=dataset(names)
    train=count<=3
    if disjoint: train=(y%2==0)
    test=~train
    if disjoint and label.endswith("reverse"): train,test=test,train
    z=linear(r,A)
    out=res+linear(gelu(z),B)
    logits=norm(out,'final_layer_norm')@W['embed_out.weight'][choices].T
    acc=logits.argmax(1)==y
    print(label,'within-list top-1, train and test:',acc[train].sum(),'/',sum(train),acc[test].sum(),'/',sum(test))
    # Score is the correct continuation logit minus the mean over all 12 choices.
    read=W['embed_out.weight'][choices]
    g=(read[y]-read.mean(0))*W['final_layer_norm.weight']
    g-=g.mean(1,keepdims=True)
    g/=scale(out)
    coeff=g@W[B+'.weight']
    # GELU''(z) = (2-z^2) * standard normal density.
    D=coeff*(2-z*z)*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    R=r[train]-r[train].mean(0)
    _,s,V=np.linalg.svd(R,full_matrices=False)
    step=.25*np.sqrt(np.mean(s[:2]**2)/len(R))
    print('step',round(step,5),'top-two variance share',round(sum(s[:2]**2)/sum(s**2),3))
    dgelu=.5*(1+erf(z/math.sqrt(2)))+z*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    centered=out-out.mean(1,keepdims=True)
    S=scale(out)**2
    m=(out*g).sum(1)
    den_coeff=(centered@W[B+'.weight'])/(128*S)
    DD=den_coeff*(2-z*z)*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    def measure(P,extra=False):
        dirs=W[A+'.weight']@P
        H=np.einsum('nk,ki,kj->nij',D,dirs,dirs)
        # Hessian of the full score with the final LayerNorm recomputed.
        J=(dgelu[:,:,None]*dirs[None,:,:]).transpose(0,2,1)@W[B+'.weight'].T
        J-=J.mean(-1,keepdims=True)
        t=np.einsum('nij,nj->ni',J,centered)/(128*S)
        dm=np.einsum('nij,nj->ni',J,g)
        outer=lambda x,y:x[:,:,None]*y[:,None,:]
        U=(J@J.transpose(0,2,1))/(128*S[:,:,None])+np.einsum('nk,ki,kj->nij',DD,dirs,dirs)
        exact=H-outer(dm,t)-outer(t,dm)+m[:,None,None]*(3*outer(t,t)-U)
        def evaluate(M,freeze):
            _,_,phi,_=audit(M[train])
            low,hi,_,bound=audit(M[test])
            u=np.array([np.cos(phi),np.sin(phi)])
            v=np.array([-u[1],u[0]])
            rms=lambda a: np.sqrt(np.mean(a[test]**2))
            def change(q):
                diff=gelu(z+dirs@q)-gelu(z)
                if freeze: return np.sum(diff*coeff,1)
                post=out+diff@W[B+'.weight'].T
                return np.sum(post*g,1)*scale(out).ravel()/scale(post).ravel()-m
            def cross(d):
                return (change(d*(u+v))-change(d*(u-v))-change(d*(v-u))+change(-d*(u+v)))/4
            if extra:
                assert np.allclose(cross(.001)/1e-6,u@M@v,atol=1e-6,rtol=1e-4)
            single=np.sqrt(.5*sum(rms((change(step*w)-change(-step*w))/2)**2 for w in (u,v)))
            mixed=[rms(cross(step*f)) for f in (.5,1.,2.)]
            return [low,hi,bound,rms(u@M@v),single,*mixed]
        return np.array([evaluate(H,True),evaluate(exact,False)])
    result=measure(V[:2].T,True)
    rng=np.random.default_rng(410)
    rand=np.stack([measure(np.linalg.qr(rng.normal(size=(128,2)))[0]) for _ in range(100)])
    for mode,label2 in enumerate(['frozen','full']):
        print(label2,'best_orth worst_orth oblique_lb fit_on_train single mix_half mix mix_double')
        for key,x in [('PCA',result),('random median',np.median(rand,axis=0)),('random p95',np.quantile(rand,.95,axis=0))]:
            print(f'{key:16}', ' '.join(f'{a:.6g}' for a in x[mode]))
        print('random mixed >= PCA (half, base, double):',np.sum(rand[:,mode,5:]>=result[mode,5:],axis=0),'/ 100')
run('months','January February March April May June July August September October November December'.split())
run('numbers',list(map(str,range(1,13))))
run('collocations','York States Francisco Angeles Britain America Kong Africa Lanka War East Minister'.split())
run('collocations, even-to-odd pair indices','York States Francisco Angeles Britain America Kong Africa Lanka War East Minister'.split(),True)
run('collocations, pair indices reverse','York States Francisco Angeles Britain America Kong Africa Lanka War East Minister'.split(),True)
