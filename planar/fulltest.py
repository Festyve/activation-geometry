"""Full-softmax follow-up. Estimate all angles before loading the new test inputs."""
from donor import delta
from geometry import *
from extract import models,path
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize_scalar
import time,sys

def load_head(m):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(4)
    name='embed_out.weight' if m.startswith('pythia') else 'model.embed_tokens.weight'
    with safe_open(path(m)/'model.safetensors',framework='pt',device='cpu') as f:
        return f.get_tensor(name).float().numpy()

def normal(L,r):
    return (r*L.gamma/L.scale(r)+L.obj.data.get('beta',0.))

def metric(L,P,W):
    # Hessian of pre-normalization residual, pushed through derivative
    # of final normalization at the unperturbed point.
    _,_,xx,xy,yy=L.derivs(P)
    def Dz(h):
        return (h-L.r*dot(L.r,h)/(L.d*L.s**2))*L.gamma/L.s
    A=np.stack([normal(L,L.r),Dz((xx-yy)*.5),Dz(xy)],axis=1)
    stats=[]
    for i in range(0,L.n,24):
        a=A[i:i+24]
        vals=np.concatenate([a.reshape(-1,L.d)@W[j:j+8192].astype(float).T for j in range(0,len(W),8192)],axis=1)
        v=vals.reshape(len(a),3,-1)
        p=softmax(v[:,0:1],axis=-1)
        u=v[:,1:]-(p*v[:,1:]).sum(2,keepdims=True)
        stats.append((u*p)@u.transpose(0,2,1))
    return np.concatenate(stats)

def moment(L,P):
    # Average over every distinct donor in the same prefix.
    x=(L.x@P).reshape(2,96,2)
    D=x[:,:,None]-x[:,None]
    a,b=D[...,0],D[...,1]
    v=np.stack([.5*(a*a-b*b),a*b],-1)
    return (v.transpose(0,1,3,2)@v/95).reshape(-1,2,2)
def objective(q,K,S):
    return .5*np.mean(((K@q)*q).sum(-2)*((S@q)*q).sum(-2),axis=0)
def minimize_angle(K,S):
    # The loss is a trigonometric polynomial of degree <=8 in phi.
    def fn(t):return objective(np.array([-np.sin(2*t),np.cos(2*t)]).reshape(2,-1),K,S)
    h=np.pi/(2*1024)
    scores=fn(h*np.arange(1024))
    indices=np.where((scores<=np.roll(scores,1))&(scores<np.roll(scores,-1)))[0]
    if not len(indices):return 0.
    choices=[minimize_scalar(lambda x:float(fn(x)[0]),bounds=((i-1)*h,(i+1)*h),method='bounded',options={'xatol':1e-13}) for i in indices]
    return min(choices,key=lambda a:a.fun).x

def test(m):
    start=time.time()
    obj=Data(m)
    W=load_head(m)
    T=obj.group('pairs',np.arange(192))
    P,h,_=pca(T.x)
    F,J,_=T.fields(P)
    K=metric(T,P,W)
    S=moment(T,P)
    I=np.broadcast_to(np.eye(2),K.shape)
    j=J.mean(0)
    angles={'fit':axis(F['projected'].mean(0)),'pca':0.,'jac':.5*np.arctan2(2*j[0,1],j[0,0]-j[1,1]),
            'displacement':minimize_angle(I,S),'weighted':minimize_angle(K,S),'fisher':minimize_angle(K,I)}
    est=lambda a:float(objective(np.array([-np.sin(2*a),np.cos(2*a)])[:,None],K,S)[0])
    write_csv(m+'-angles.csv',[dict(method=k,phi_deg=v*180/np.pi,leading_KL=est(v)) for k,v in angles.items()])
    assert est(angles['weighted']) <= min(map(est,angles.values()))+1e-12
    print(m,'fit',[(k,round(float(v*180/np.pi),2)) for k,v in angles.items()],flush=True)
    # The held-out inputs have no completion labels. Layer uses a dummy one-row score
    # only to check consistency with the stored post-norm outputs.
    with np.load(ROOT/(m+'-fresh.npz')) as d:
        for k in d.files:obj.data['fresh_'+k]=d[k].astype(float)
    obj.data.update(fresh_template=np.repeat(np.arange(2),64),fresh_id=np.zeros(128,int),
                    fresh_read=W[:1].astype(float),fresh_scores=obj.data['fresh_preout']@W[:1].astype(float).T)
    L=obj.group('fresh')
    rng=np.random.default_rng(2219)
    p=np.empty((2,64),int)
    for i in range(2):
        a=rng.permutation(64);p[i,a]=np.roll(a,1)+64*i
    p=p.ravel()
    D=((L.x[p]-L.x)@P)@P.T
    rows=[]
    for amp in [.1,1.]:
        d=amp*D
        actual=normal(L,L.r+delta(L,d));base=normal(L,L.r)
        preds={'none':base}
        for k,phi in angles.items():
            u=(P@rotation(phi))[:,:1]
            x=(d@u)@u.T
            a=delta(L,x);b=delta(L,d-x)
            preds[k]=normal(L,L.r+a+b)
            preds[k+'_raw']=normal(L,L.r+a)+normal(L,L.r+b)-base
        values=np.stack([actual,*preds.values()],axis=1)
        akeys=list(preds)
        for b0 in range(0,len(values),8):
            z=values[b0:b0+8]
            # Chunk vocabulary for memory and stable float64 scores.
            chunks=[z.reshape(-1,L.d)@W[j:j+8192].astype(float).T for j in range(0,len(W),8192)]
            logits=np.concatenate(chunks,axis=1).reshape(len(z),len(akeys)+1,-1)
            del chunks
            top=logits.argmax(-1)
            logits-=logsumexp(logits,axis=2,keepdims=True)
            prob=np.exp(logits[:,0])
            for i in range(len(z)):
                row=dict(model=m,amp=amp,item=(b0+i)%64,template=L.t[b0+i],donor=p[b0+i]%64,
                         distance=mag(d[b0+i])[0]/h)
                for l,key in enumerate(akeys,1):
                    row[key]=np.sum(prob[i]*(logits[i,0]-logits[i,l]))
                    row['miss_'+key]=int(top[i,l]!=top[i,0])
                rows.append(row)
            del logits
        print(m,amp,'mean KL',[(k,round(float(np.mean([r[k] for r in rows[-128:]])),10)) for k in ['none',*angles]],round(time.time()-start,2),flush=True)
        write_csv(m+'-full.csv',rows)
if __name__=='__main__':
    for m in (sys.argv[1:] or models):test(m)
