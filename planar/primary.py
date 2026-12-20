"""Discovery on one set of items. Test on new items and new prefixes.
Secondary sets split on sequence length, not item. Test rotations within the fitted plane."""
import sys,time
from geometry import *

def angle_difference(a,b): return abs((a-b+np.pi/4)%(np.pi/2)-np.pi/4)*180/np.pi
def rng_mean(G):return (G[...,1,1]+G[...,2,2])/2

def finite(L,Q,h,test):
    # Independent sign combinations in the plane.
    corners=np.array([[1,1],[1,-1],[-1,1],[-1,-1]])
    z=L.r[test]+L.changes((corners@Q.T)*h,test)
    y=L.logit(z)
    y0=L.logit(L.r[test])
    scaled=y/mag(y0)
    full=scaled*L.s[test]/L.scale(z)
    # Predict the missing corner by addition of the other three before final normalization.
    # Compare centered output directions to remove overall scale.
    err=[]
    for i in range(4):
        pred=y[i^1]+y[i^2]-y[i^3]
        err.append(sq(unit(pred)-unit(y[i]))/16)
    return dict(invariant=four_res(scaled),fixed_fd=four_mix(scaled),intact_fd=four_mix(full),
                single=four_single(full),predict=np.mean(err,axis=0))

def split(obj,g,side,logs):
    start=time.time()
    ids=obj.data[g+'_id']; tt=obj.data[g+'_template']
    if g=='pairs':
        train=(ids%2==side)&(tt<2)
        test=(ids%2!=side)&(tt>=2)
    else:
        train=tt<2;test=~train
    ix=np.r_[np.where(train)[0],np.where(test)[0]]
    n=train.sum()
    train=slice(0,n);test=slice(n,None)
    L=obj.group(g,ix)
    P,h,share=pca(L.x[train])
    Fs,J,err=L.fields(P)
    basis={k:float(axis(v[train].mean(0))) for k,v in Fs.items()}
    j=J[train].mean(0)
    jac=.5*np.arctan2(2*j[0,1],j[0,0]-j[1,1])
    angles={'fit':basis['projected'],'pca':0.,'jac':jac,'perp45':basis['projected']+np.pi/4,
            'intact':basis['intact'],'fixed':basis['fixed']}
    label=dict(model=obj.m,task=g,split=side)
    row=dict(**label,ntrain=n,ntest=L.n-n,correct=int(sum(L.base_acc[test])),h=h,
             variance=share,proj_error=err,mlp_error=L.error_mlp,read_error=L.error_out)
    for method,G in Fs.items():
        M=G[test].mean(0); a=basis[method]
        row.update({method+'_'+k:v for k,v in dict(phi=np.degrees(a),diff_deg=angle_difference(a,axis(M)),
              fit=np.sqrt(energy(M,a)),random=np.sqrt(rng_mean(M)),oracle=np.sqrt(max(0.,energy(M,axis(M)))),
              oblique_lb=np.sqrt(lower(M)),train_ratio=np.sqrt(energy(G[train].mean(0),a)/rng_mean(G[train].mean(0)))).items()})
    logs['checks'].append(row)
    G=Fs['projected'][test]
    # Test-prompt metrics kept per observation for clustered resampling.
    d={k:energy(G,v) for k,v in angles.items()}
    d.update(random=rng_mean(G),fixed_random=rng_mean(Fs['fixed'][test]),intact_random=rng_mean(Fs['intact'][test]))
    for key,GG in Fs.items():
        d[key+'_own']=energy(GG[test],basis[key])
        d[key+'_pca']=energy(GG[test],0.)
        d[key+'_jac']=energy(GG[test],jac)
    for suffix,phi in angles.items():
        values=finite(L,P@rotation(phi),h,test)
        d.update({key+'_'+suffix:val for key,val in values.items()})
    # Convergence to analytic formula as step decreases. No re-fitting to finite effects.
    small=finite(L,P@rotation(angles['fit']),h*.015625,test)
    for key,z in [('fixed_fd','fixed'),('intact_fd','intact'),('invariant','projected')]:
        den=energy(Fs[z][test],angles['fit']).mean()
        row['local_ratio_'+key]=np.sqrt(small[key].mean()/den)/(h*.015625)**2
    if g=='pairs':
        for q,s in [(0.5,'small'),(2.,'large')]:
            for k in ['fit','pca','perp45']:
                val=finite(L,P@rotation(angles[k]),h*q,test)
                d[s+'_'+k]=val['invariant']
    else:
        for k in ['small_fit','small_pca','small_perp45','large_fit','large_pca','large_perp45']: d[k]=np.full(len(G),np.nan)
    for i in range(len(G)):
        logs['effects'].append(dict(**label,item=int(L.id[n+i]),template=int(L.t[n+i]),correct=int(L.base_acc[n+i]),
            **{k:v[i] for k,v in d.items()}))
    print(obj.m,g,side,'test',row['correct'],'/',len(G),'fit/random',round(row['projected_fit']/row['projected_random'],3),
          'fd/rot',round(np.sqrt(2*d['invariant_fit'].mean()/(d['invariant_fit']+d['invariant_perp45']).mean()),3),
          'sec',round(time.time()-start,1),flush=True)
def run(m):
    obj=Data(m)
    logs={'checks':[],'effects':[]}
    for g,side in [('pairs',0),('pairs',1),('months',0),('digits',0)]:split(obj,g,side,logs)
    for key,rows in logs.items():write_csv(m+'-'+key+'.csv',rows)
if __name__=='__main__':
    for m in sys.argv[1:]:run(m)
