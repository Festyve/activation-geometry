"""Numerical tools. Coordinates of a Hessian are ordered xx, xy, yy."""
from extract import ROOT,OUT
import numpy as np, json, csv
from scipy.special import ndtr,expit

def sq(v): return (v*v).sum(-1)
def dot(u,v): return (u*v).sum(-1,keepdims=True)
def mag(u): return np.sqrt(dot(u,u))
def unit(u): return u/np.maximum(1e-30,mag(u))
def remove(y,q): return y-dot(y,q)*q

def frame(y,u,v):
    # Rank-adaptive modified Gram-Schmidt. Inputs are n by d.
    q=unit(y)
    p=remove(u,q)
    p=np.where(mag(p)>1e-10*mag(u),unit(p),0)
    r=remove(remove(v,q),p)
    r=np.where(mag(r)>1e-10*mag(v),unit(r),0)
    return q,p,r

def perp(a,basis):
    for q in basis: a=remove(a,q)
    return a

def rotation(phi):
    c=np.cos(phi);s=np.sin(phi)
    return np.array([[c,-s],[s,c]])

def pca(x):
    a=x-x.mean(0)
    _,s,v=np.linalg.svd(a,full_matrices=False)
    return v[:2].T, .25*np.sqrt(np.mean(s[:2]**2)/len(x)),sum(s[:2]**2)/sum(s**2)

def gram3(H):
    xx,xy,yy=H
    a=np.stack([.5*(xx+yy),.5*(xx-yy),xy],axis=1)
    return a@a.transpose(0,2,1)

def axis(g):
    g=g[...,1:,1:]
    # r(phi) = [-sin(2phi),cos(2phi)]. Minimum r'G r.
    return .25*np.arctan2(2*g[...,0,1],g[...,0,0]-g[...,1,1])

def energy(g,phi):
    t=2*phi
    return g[...,1,1]*np.sin(t)**2+g[...,2,2]*np.cos(t)**2-g[...,1,2]*np.sin(2*t)

def lower(g):
    """Squared lower bound over all unit direction pairs, including oblique."""
    C=g[1:,1:]
    if g[0,0]>1e-30:
        C=C-np.outer(g[0,1:],g[0,1:])/g[0,0]
    vals=np.linalg.eigvalsh(g[1:,1:])
    return max(0,np.linalg.eigvalsh(C)[0],max(0,np.sqrt(max(0,vals[0]))-np.sqrt(max(0,g[0,0])))**2)

def four_res(z):
    # z has 4 x n x d centered, de-biased logits. Symmetric leave-one-corner-out.
    # If positive rescaling makes them additive, every corner lies in the span of the other three.
    z=unit(z)
    res=[]
    for i in range(4):
        b=frame(*[z[j] for j in range(4) if j!=i])
        res.append(sq(perp(z[i],b))/16)
    return np.mean(res,axis=0)

def four_mix(z):
    return sq((z[0]-z[1]-z[2]+z[3])/4)
def four_single(z):
    return (sq((z[0]+z[1]-z[2]-z[3])/4)+sq((z[0]-z[1]+z[2]-z[3])/4))/2

class Data:
    def __init__(self,name):
        a=np.load(ROOT/(name+'-cache.npz'))
        self.m=name; self.py=name.startswith('pythia')
        self.data={k:(v.astype(float) if v.dtype.kind=='f' else v) for k,v in a.items()}
        a.close()
    def group(self,g,idx=None):
        return Layer(self,g,idx)

class Layer:
    def __init__(self,obj,g,idx=None):
        self.obj=obj; self.g=g
        a=obj.data
        self.py=obj.py
        def get(k):
            x=a[g+'_'+k]
            return x if idx is None else x[idx]
        self.x=get('x'); self.z=get('pre'); self.t=get('template'); self.id=get('id')
        self.base_acc=get('scores').argmax(1)==self.id
        self.W=a['W0'].T; self.V=a['W1'].T
        self.G=a['G']; self.gamma=a['gamma']; self.eps=a['eps']
        self.n,self.d=self.x.shape
        self.r=self.center(self.z)
        self.s=self.scale(self.r)
        self.R=a[g+'_read']
        self.task=(self.R[self.id]-self.R.mean(0))*self.gamma
        self.task=self.center(self.task)
        self.gate=self.x@self.W+a.get('b0',0.)
        if not self.py: self.U=a['W2'].T;self.up=self.x@self.U
        x=self.gate
        if self.py:
            self.base=x*ndtr(x)
            norm=np.exp(-.5*x*x)/np.sqrt(2*np.pi)
            self.f1=ndtr(x)+x*norm
            self.f2=(2-x*x)*norm
        else:
            f=expit(x); d=f*(1-f)
            self.silu=x*f
            self.base=self.silu*self.up
            self.f1=f+x*d
            self.f2=d*(2+x*(1-2*f))
        self.error_mlp=float(np.abs(self.base@self.V+a.get('b1',0.)-get('xout')).max())
        self.error_out=float(np.abs((self.r*self.gamma/self.s+a.get('beta',0.))@self.R.T-get('scores')).max())
        assert self.error_out < .01 and self.error_mlp<.05,(self.error_mlp,self.error_out)
    def center(self,v): return v-v.mean(-1,keepdims=True) if self.py else v
    def scale(self,v): return np.sqrt(self.eps+(v*v).mean(-1,keepdims=True))
    def logit(self,v): return (v*self.gamma)@self.G
    def changes(self,dirs,ix=slice(None)):
        """directions shape points x d. Centered residual delta after the MLP."""
        x=self.gate[ix][None]+(dirs@self.W)[:,None,:]
        if self.py: a=x*ndtr(x)
        else: a=x*expit(x)*(self.up[ix][None]+(dirs@self.U)[:,None,:])
        b=a-self.base[ix][None]
        return self.center(b.reshape(-1,b.shape[-1])@self.V).reshape(len(dirs),-1,self.d)
    def hidden_derivs(self,P):
        x,y=(self.W.T@P).T
        if self.py:
            return [self.f1*x,self.f1*y,self.f2*x*x,self.f2*x*y,self.f2*y*y]
        a,b=(self.U.T@P).T
        f=self.f1*self.up;g=self.f2*self.up
        return [f*x+self.silu*a,f*y+self.silu*b,
                g*x*x+2*self.f1*x*a,g*x*y+self.f1*(x*b+y*a),g*y*y+2*self.f1*y*b]
    def derivs(self,P):
        return [self.center(v@self.V) for v in self.hidden_derivs(P)]
    def fields(self,P):
        dx,dy,xx,xy,yy=self.derivs(P)
        j=[dx,dy]; H=[xx,xy,yy]; y=self.logit(self.r)
        J=[self.logit(t) for t in j]; A=[self.logit(t) for t in H]
        S=self.d*self.s**2
        t=[dot(self.r,t)/S for t in j]
        full=[]
        for k,(l,r) in enumerate([(0,0),(0,1),(1,1)]):
            b=(dot(self.r,H[k])+dot(j[l],j[r]))/S
            full.append(A[k]-t[l]*J[r]-t[r]*J[l]+(3*t[l]*t[r]-b)*y)
        F=frame(y,*J)
        normal=[perp(h,F) for h in A]
        # Verify the projection identity, including the actual scale derivative terms.
        diff=max(mag(perp(h,F)-p).max() for h,p in zip(full,normal))/max(mag(a).max() for a in A)
        assert diff<1e-7,diff
        scale=mag(y)
        fields={k:gram3([h/scale for h in a]) for k,a in [('projected',normal),('fixed',A),('intact',full)]}
        jac=np.stack([remove(u,F[0])/scale for u in J],axis=1)
        return fields,jac@jac.transpose(0,2,1),float(diff)

def write_csv(fname,rows):
    with (OUT/fname).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
