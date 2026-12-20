"""Summarize fixed-fit estimates. Intervals condition on training sets and held-out templates."""
from geometry import *
from extract import models

def read(m,fn):
    return np.genfromtxt(OUT/(m+'-'+fn+'.csv'),names=True,delimiter=',',dtype=None,encoding='utf-8')
def interval(A,x,y,root=True):
    # All repeated contexts for a single stem are one unit.
    # For full-vocabulary runs, hold the sampled donor map fixed.
    ids=np.unique(A['item'])
    b=np.array([[np.mean(t[A['item']==i]) for t in [x,y]] for i in ids])
    rng=np.random.default_rng(20261219)
    k=rng.integers(0,len(b),(5000,len(b)))
    av=b[k].mean(axis=1)
    val=(av[:,0]/av[:,1])**(.5 if root else 1.)
    return [(x.mean()/y.mean())**(.5 if root else 1.),*np.percentile(val,[2.5,97.5])]
def summarize():
    results=[];rep=[];act=[];controls=[];cis=[]
    for m in models:
        a=read(m,'effects');b=read(m,'checks')
        for row in read(m,'pilot'):rep.append({k:row[k] for k in row.dtype.names})
        for task in ['pairs','months','digits']:
            c=a[a['task']==task]; d=b[b['task']==task]
            def rms(t):return np.sqrt(np.mean(t))
            row=dict(model=m,task=task,acc=c['correct'].sum(),n=len(c),axis_shift=d['projected_diff_deg'].mean(),
                    fit_over_random=rms(c['fit'])/rms(c['random']),lb_over_random=rms(d['projected_oblique_lb']**2)/rms(c['random']),
                    single=rms(c['single_fit']),projected=rms(c['invariant_fit']),relative=rms(c['invariant_fit'])/rms(c['single_fit']),
                    intact=rms(c['intact_fd_fit']),frozen=rms(c['fixed_fd_fit']))
            for field in ['invariant','predict']:
                for meth in ['pca','jac','fixed','intact','two_angles']:
                    y=c[field+'_'+meth] if meth!='two_angles' else (c[field+'_fit']+c[field+'_perp45'])/2
                    x=c[field+'_fit']
                    row[field+'_'+meth]=rms(x)/rms(y)
                    if task=='pairs':
                        est,l,u=interval(c,x,y)
                        cis.append(dict(model=m,test='pairs',metric=field,base=meth,ratio=est,lo=l,hi=u))
            if task=='pairs':
                for amp in ['small','large']:
                    row[amp]=rms(c[amp+'_fit'])/rms((c[amp+'_fit']+c[amp+'_perp45'])/2)
            else:row['small']=row['large']=None
            results.append(row)
        for fn in ['donors','full']:
            table=read(m,fn)
            for dose in ([1.] if fn=='donors' else [.1,1.]):
                t=table if fn=='donors' else table[table['amp']==dose]
                row=dict(model=m,task=fn,dose=dose,count=len(t),median_distance=np.median(t['distance']),max_distance=t['distance'].max(),
                         original=t['unchanged' if fn=='donors' else 'none'].mean(),
                         switched=t['switched' if fn=='donors' else 'miss_none'].mean())
                for key in ['fit','pca','jac','weighted','fisher','displacement','intact','fixed','rot']:
                    if key not in t.dtype.names:
                        row[key]=row['raw_'+key]=row['wrong_'+key]=None
                        continue
                    row[key]=np.mean(t[key]);row['raw_'+key]=np.mean(t['raw_'+key if fn=='donors' else key+'_raw'])
                    row['wrong_'+key]=np.mean(t[('bad_' if fn=='donors' else 'miss_')+key])
                    if key!='fit':
                        est,l,u=interval(t,t['fit'],t[key],False)
                        cis.append(dict(model=m,test=fn+str(dose),metric='KL',base=key,ratio=est,lo=l,hi=u))
                row['top1contribution']=np.max(t['fit'])/t['fit'].sum()
                row['medianfit']=np.median(t['fit']);row['medianpca']=np.median(t['pca'])
                row['better']=np.mean(t['fit']<t['pca'])
                act.append(row)
        c=read(m,'controls')
        for metric in ['unit','equal_tangent']:
            u=c[c['metric']==metric]
            row=dict(model=m,metric=metric)
            for g,v in [('pairs','pca'),('months','pca'),('digits','pca'),('pilot','pca'),('pairs','template_removed'),('pairs','item_means'),('subset','pca'),('subset','random')]:
                r=u[(u['group']==g)&(u['plane']==v)]
                row[g+'_'+v]=r['fit_ratio'].mean()
            controls.append(row)
    for name,rows in [('overview',results),('prediction',act),('intervals',cis),('controls',controls),('pilot',rep)]:
        write_csv(name+'.csv',rows)
    for r in results:
        if r['task']=='pairs':
            print(r['model'],r['acc'],' '.join(f'{r[k]:.4f}' for k in ['fit_over_random','lb_over_random','invariant_pca','invariant_jac','invariant_two_angles','predict_pca','predict_jac','relative','small','large']))
    for r in act:
        if r['task']=='full' and r['dose']==1.:
            print(r['model'],'KL x 1e6',*[round(float(r[k]*1e6),3) for k in ['original','fit','pca','jac','weighted','displacement','fisher','raw_fit']], 'changed and miss',r['switched'],r['wrong_fit'],'max share',r['top1contribution'])
    for r in cis:
        if r['test']=='full1.0' and r['base']=='pca':print(r)
if __name__=='__main__':summarize()
