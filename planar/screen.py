"""Compare within-plane rotation separately from subspace tilt."""
from match import *
def polar(A):
    # symmetric orthogonalization of input columns, nearest orthonormal pair.
    U,w,V=np.linalg.svd(A,full_matrices=False)
    return U@V
def angle(pair,D):
    p=polar(pair.T@D)
    return np.arctan2(p[1,0],p[0,0])
def folded(t):return abs((t+np.pi/4)%(np.pi/2)-np.pi/4)*180/np.pi
def measure():
    D=[unit(seed(i)['W_dec'].astype(float)) for i in range(3)]
    rows=[]
    for r in csv.DictReader((OUT/'sae_matches.csv').open()):
        a,b=int(r['u']),int(r['v'])
        x=D[0][[a,b]].T
        if float(r['plane1'])<.60: continue
        P=polar(x)
        row=dict(u=a,v=b,strength=float(r['power']),count=int(r['count']),cos=float(r['cos']))
        for key,k in [('1',1),('2',2)]:
            y=D[k][[int(r['u'+key]),int(r['v'+key])]].T
            coord=P.T@y
            worst=np.linalg.svd(P.T@polar(y),compute_uv=False)[1]
            assert abs(worst-float(r['plane'+key]))<2e-5
            # Compute line angle errors after projection. Use matched order from search.
            err=np.degrees(np.arccos(np.clip(abs(np.sum((P.T@x)*unit(coord.T).T,axis=0)),0,1)))
            phi=angle(P,y)
            row.update({'rot'+key:folded(phi),'theta'+key:phi,'plane'+key:worst,
                        'best'+key:float(r['best'+key]),'avgline'+key:np.mean(err)})
        rows.append(row)
    write_csv('sae_angles.csv',rows)
    for th in [.7,.75,.8,.85,.9,.95]:
        a=[r for r in rows if min(r['plane1'],r['plane2'])>=th]
        print(th,len(a),'rot1 median,p95,max',np.percentile([r['rot1'] for r in a],[50,95,100]),'>=10',sum(r['rot1']>=10 for r in a),'>=20',sum(r['rot1']>=20 for r in a),'max avgline1',max(r['avgline1'] for r in a))
    a=[r for r in rows if min(r['plane1'],r['plane2'])>=.85]
    print('raw disagreement subset rotation median, max',np.percentile([r['rot1'] for r in a if r['best1']<.94],[50,100]))
    # Four most rotated, four highest replication, four weakly replicated. No repeated seed-0 feature.
    keep=[];used=set()
    for tag,pool in [('top_rotation',sorted(a,key=lambda r:-r['rot1'])),('stable',sorted(a,key=lambda r:-min(r['plane1'],r['plane2']))),
                     ('weaker',sorted([r for r in rows if .60<=min(r['plane1'],r['plane2'])<.75],key=lambda r:-r['strength']))]:
        n=0
        for r in pool:
            if {r['u'],r['v']}&used:continue
            used.update((r['u'],r['v']))
            keep.append(dict(**r,subset=tag))
            n+=1
            if n==4:break
    write_csv('sae_panel.csv',keep)
if __name__=='__main__':measure()
