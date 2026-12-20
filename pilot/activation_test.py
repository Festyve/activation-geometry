"""Synthetic sanity check for a test of shared additive coordinates.
Run with python3 activation_test.py (requires NumPy). No model weights used.
Each readout is f(z) = z^T H z / 2 on the same 2-D activation plane.
The code estimates each H through function calls. It never trains an LLM.
"""
import numpy as np

def finite_hessian(f, z, h):
    """Central differences of one fixed scalar score. Keep other inputs fixed."""
    x, y = h * np.eye(2)
    center = f(z)
    xx = (f(z+x) - 2*center + f(z-x))/h**2
    yy = (f(z+y) - 2*center + f(z-y))/h**2
    xy = (f(z+x+y) - f(z+x-y) - f(z-x+y) + f(z-x-y))/(4*h**2)
    return np.array([[xx, xy], [xy, yy]])

def audit(H, trace_tol=0.):
    """Equal weight per row. Returns RMS interaction amplitudes in score units
    per squared activation unit. Last value is a lower bound, not an estimate.
    Use trace_tol=0 outside noiseless synthetic data. See the research note.
    """
    H = np.asarray(H, dtype=float)
    a = (H[:,0,0] + H[:,1,1]) / 2
    B = np.column_stack(((H[:,0,0]-H[:,1,1])/2, H[:,0,1]))
    n = len(a)
    lam, V = np.linalg.eigh(B.T@B/n)
    low, high = np.sqrt(np.maximum(lam,0))
    angle = np.arctan2(-V[0,0],V[1,0]) / 2
    # Relax the scalar dot product of the two unit directions to any real.
    # The reverse triangle inequality supplies a second, continuous bound.
    if np.linalg.norm(a) > trace_tol:
        w = a/np.linalg.norm(a)
        residual = B - np.outer(w, w@B)
        projected = np.sqrt(max(0.,np.linalg.eigvalsh(residual.T@residual/n)[0]))
    else:
        projected = 0.
    lower = max(projected,low-np.linalg.norm(a)/np.sqrt(n),0.)
    return low,high,angle,lower

def main():
    rng = np.random.default_rng(23)
    I = np.eye(2)
    D = np.diag([1.,-1.])
    X = np.array([[0.,1.],[1.,0.]])
    cases = {'fixed axes': [D,-D], 'rotational symmetry': [I,-I],
             'incompatible': [D,X]}
    target = {'fixed axes':[0,1,0], 'rotational symmetry':[0,0,0],
              'incompatible':[1/np.sqrt(2)]*3}
    z = rng.normal(size=(64,2))
    print('Synthetic test. RMS mixed curvature, 100 random rotations per case.')
    print('case                     min orth.   max orth.   any-angle lower bound')
    for name, pair in cases.items():
        results = []
        for theta in rng.uniform(0,2*np.pi,size=100):
            Q = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
            A = Q.T @ np.array(pair) @ Q
            assert np.allclose(np.mean(A.transpose(0,2,1)@A,axis=0),I)
            estimated = np.array([finite_hessian(lambda v: .5*v@M@v,p,.25)
                                  for p in z for M in A])
            lo,hi,phi,lb = audit(estimated)
            results.append([lo,hi,lb])
            # Check a finite four-corner contrast on fresh hidden states.
            u = np.array([np.cos(phi),np.sin(phi)])
            v = np.array([-u[1],u[0]])
            step = .35
            fresh = rng.normal(size=(12,2))
            def score(p):
                return .5*np.einsum('ni,cij,nj->nc',p,A,p)
            delta = (score(fresh+step*(u+v))-score(fresh+step*u)
                     -score(fresh+step*v)+score(fresh))/step**2
            assert abs(np.sqrt(np.mean(delta**2))-lo) < 1e-7
        assert np.allclose(results,target[name],atol=1e-7)
        print(f'{name:22}', '  '.join(f'{x:10.6f}' for x in np.mean(results,axis=0)))
    # Counterexample to overinterpreting a positive score.
    # The SAME two scalars can be computed independently, then multiplied.
    # A test of additive downstream use cannot rule this possibility out.
    print('All checks passed. No inference about pretrained models follows.')
if __name__ == '__main__':
    main()
