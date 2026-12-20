"""Pythia-160M post-MLP-5 perturbations. Cache prefixes, recompute final position
through blocks 6..11 in float64. Compare clean states with independent HF runs."""
import time
from screen import *
from extract import path
from safetensors import safe_open
from primary import angle_difference, rng_mean

class Tail:
    def __init__(self):
        self.obj=Data('pythia-160m')
        a=self.obj.data
        self.G=a['G'];self.gamma=a['gamma']
        self.beta=a['beta']
        self.task=a['pairs_read']
        ids=a['pairs_id'];t=a['pairs_template']
        self.ix=np.r_[np.flatnonzero((ids%2==0)&(t<2)),np.flatnonzero((ids%2!=0)&(t>=2))]
        self.id=ids[self.ix];self.t=t[self.ix]
        self.x=a['pairs_saeout'][self.ix]
        self.d=768;self.h=12;self.ds=64
        self.prefix={}
        self.W={}
        with safe_open(str(path('pythia-160m')/'model.safetensors'),framework='np') as f:
            for k in f.keys():
                if k.startswith('gpt_neox.layers.'): self.W[k[16:]]=f.get_tensor(k).astype(float)
            data=json.loads((OUT/'pythia-160m-pairs-tokens.json').read_text())['rows']
            seq=[data[i][0] for i in self.ix]
            emb=f.get_tensor('gpt_neox.embed_in.weight')
            self.base=emb[[s[-1] for s in seq]].astype(float)
            pre=[next(seq[j][:-1] for j in range(len(seq)) if self.t[j]==k) for k in range(4)]
            assert all(r[:-1]==pre[k] for r,k in zip(seq,self.t))
            self.length=np.array([len(p) for p in pre])
            for k,p in enumerate(pre):
                r=emb[p].astype(float)
                for l in range(12):
                    key=str(l)+'.'
                    q,K,V=self.qkv(r,key,np.arange(len(p)))
                    self.prefix[l,k]=(K,V)
                    z=np.einsum('ihk,jhk->ihj',q,K)/8
                    z=np.where(np.tri(len(p),dtype=bool)[:,None,:],z,-np.inf)
                    prob=np.exp(z-z.max(-1,keepdims=True))
                    att=np.einsum('ihj,jhk->ihk',prob/prob.sum(-1,keepdims=True),V)
                    r=self.finish(r,att,key)
        for layer in range(6):self.base=self.step(self.base,self.t,layer)
        clean=self.forward(self.base,self.t)
        ref=a['pairs_pre'][self.ix]
        self.err=np.linalg.norm(clean-ref)/np.linalg.norm(ref)
        print('relative difference from HF before final normalization',self.err,flush=True)
        assert self.err<.0001,self.err
    def linear(self,x,k):return x@self.W[k+'.weight'].T+self.W[k+'.bias']
    def norm(self,x,k):
        u=x-x.mean(-1,keepdims=True)
        return u/np.sqrt(1e-5+(u*u).mean(-1,keepdims=True))*self.W[k+'.weight']+self.W[k+'.bias']
    def qkv(self,x,k,pos):
        q,K,V=self.linear(self.norm(x,k+'input_layernorm'),k+'attention.query_key_value').reshape(-1,12,3,64).transpose(2,0,1,3)
        arg=pos[:,None,None]*10000.**(-np.arange(8)/8.)
        c,s=np.cos(arg),np.sin(arg)
        def rot(v):
            a,b=v[:,:,:8],v[:,:,8:16]
            return np.concatenate([a*c-b*s,b*c+a*s,v[:,:,16:]],2)
        return rot(q),rot(K),V
    def finish(self,x,att,k):
        z=self.linear(self.norm(x,k+'post_attention_layernorm'),k+'mlp.dense_h_to_4h')
        return x+self.linear(att.reshape(-1,768),k+'attention.dense')+self.linear(z*ndtr(z),k+'mlp.dense_4h_to_h')
    def step(self,x,t,l):
        k=str(l)+'.'
        q,K,V=self.qkv(x,k,self.length[t])
        att=np.empty_like(q)
        for a in np.unique(t):
            mask=t==a
            pk,pv=self.prefix[l,a]
            z=np.concatenate([np.einsum('ihd,jhd->ihj',q[mask],pk),dot(q[mask],K[mask])],axis=-1)/8
            p=np.exp(z-z.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
            att[mask]=np.einsum('ihj,jhd->ihd',p[:,:,:-1],pv)+p[:,:,-1:]*V[mask]
        return self.finish(x,att,k)
    def forward(self,x,t):
        for layer in range(6,12):x=self.step(x,t,layer)
        return x
    def eval(self,shifts,ix):
        z=self.base[ix]+shifts[:,None,:]
        t=np.tile(self.t[ix],len(shifts)); z=z.reshape(-1,self.d)
        r=np.vstack([self.forward(z[i:i+768],t[i:i+768]) for i in range(0,len(z),768)])
        u=r-r.mean(-1,keepdims=True)
        return ((u*self.gamma)@self.G).reshape(len(shifts),-1,self.d)

def grid(T,P,h,ix):
    d=h*.05
    A=np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1],[1,1],[1,-1],[-1,1],[-1,-1]])
    z,p,m,q,n,e,f,g,k=T.eval(d*A@P.T,ix)
    u=(p-m)/(2*d);v=(q-n)/(2*d)
    scale=mag(z);B=frame(z,u,v)
    H=[(p+m-2*z)/d**2,(e-f-g+k)/(4*d*d),(q+n-2*z)/d**2]
    G=gram3([perp(a,B)/scale for a in H])
    J=np.stack([remove(a,B[0])/scale for a in [u,v]],1)
    return G,J@J.transpose(0,2,1)

def run():
    start=time.time()
    T=Tail()
    D=unit(seed(0)['W_dec'].astype(float))
    train=slice(0,96);test=slice(96,None)
    rows=[];raw=[]
    for k,r in enumerate(csv.DictReader((OUT/'sae_panel.csv').open())):
        X=D[[int(r['u']),int(r['v'])]].T
        P=polar(X)
        h=.25*np.sqrt(np.var(T.x[train]@P,axis=0).mean())
        G,J=grid(T,P,h,slice(None))
        fit=axis(G[train].mean(0));oracle=axis(G[test].mean(0))
        j=J[train].mean(0)
        angles={'fit':fit,'jac':.5*np.arctan2(2*j[0,1],j[0,0]-j[1,1]),'seed0':0.,
                'seed1':float(r['theta1']),'seed2':float(r['theta2']),'rot45':fit+np.pi/4}
        lab=dict(subset=r['subset'],u=r['u'],v=r['v'])
        row=dict(**lab,h=h,fit_deg=np.degrees(fit),oracle_diff=angle_difference(fit,oracle),
                 hf_err=T.err,n_test=len(T.id[test]))
        val={name:energy(G[test],phi) for name,phi in angles.items()}
        val['random']=rng_mean(G[test])
        val['oracle']=energy(G[test],oracle)
        # Finite four-corner responses through six transformer layers.
        for name,Q in [('fit',P@rotation(fit)),('seed0',P),('rawseed0',X),('jac',P@rotation(angles['jac'])),('rot45',P@rotation(fit+np.pi/4))]:
            y=T.eval(h*np.array([[1,1],[1,-1],[-1,1],[-1,-1]])@Q.T,test)
            val['fd_'+name]=four_res(y)
            if name=='fit': val['single']=four_single(unit(y))
        for a in val:row[a]=np.sqrt(val[a].mean())
        for i in range(96):
            raw.append(dict(**lab,item=T.id[96+i],template=T.t[96+i],**{a:val[a][i] for a in val}))
        rows.append(row)
        print(k,r['subset'],'fit/seed0 %.3f, fit/random %.3f, angle %.2f elapsed %.1f'%(row['fd_fit']/row['fd_seed0'],row['fit']/row['random'],row['fit_deg'],time.time()-start),flush=True)
        write_csv('sae_downstream.csv',rows);write_csv('sae_effects.csv',raw)
if __name__=='__main__':run()
