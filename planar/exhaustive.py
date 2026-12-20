"""Enumerate all target matches above .85. No nearest-neighbor cutoff in this audit."""
from screen import *
def exhaustive():
    a=list(csv.DictReader((OUT/'sae_matches.csv').open()))
    D=unit(seed(0)['W_dec'].astype(float))
    ids=sorted(set(int(r[x]) for r in a for x in ['u','v']))
    idx={v:i for i,v in enumerate(ids)}
    out=[]
    # If the smallest principal cosine is >= tau, every unit target vector
    # in the matched plane projects into the reference plane with norm >= tau.
    for k in [1,2]:
        T=unit(seed(k)['W_dec'].astype(float))
        C=D[ids]@T.T
        for r in a:
            u,v=int(r['u']),int(r['v'])
            x,y=C[idx[u]],C[idx[v]]
            c=D[u]@D[v]
            z=x*x+y*y-2*c*x*y
            pool=np.flatnonzero(z>=(.85**2-1e-9)*(1-c*c))
            if len(pool)<2: continue
            P=polar(D[[u,v]].T)
            for i,j in combinations(pool,2):
                if abs(T[i]@T[j])>.5:continue
                Y=T[[i,j]].T
                cosine=np.linalg.svd(P.T@polar(Y),compute_uv=False)[1]
                if cosine<.85:continue
                phi=angle(P,Y)
                V=unit((P.T@Y).T)
                errors=np.degrees(np.arccos(np.clip(abs(D[[u,v]]@P@V.T),0,1)))
                worst=min(max(errors[0,0],errors[1,1]),max(errors[0,1],errors[1,0]))
                out.append(dict(seed=k,u=u,v=v,other_i=i,other_j=j,cosine=cosine,rotation=folded(phi),worst_line_deg=worst))
    write_csv('sae_all_high_matches.csv',out)
    sets=[set((r['u'],r['v']) for r in out if r['seed']==k) for k in (1,2)]
    both=sets[0]&sets[1]
    print('joint',len(both),'max from all matches',max(r['rotation'] for r in out if (r['u'],r['v']) in both))
    for k in (1,2):
        sub=[r for r in out if r['seed']==k and (r['u'],r['v']) in both]
        print('all',k,len(sets[k-1]),'both',len(sub),'med/max',np.percentile([r['rotation'] for r in sub],[50,100]),'worst individual line',max(r['worst_line_deg'] for r in sub))
if __name__=='__main__':exhaustive()
