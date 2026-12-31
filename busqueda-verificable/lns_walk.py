"""Projected LNS: fix r=13 (U,V) terms; W refit exactly each move.

Fitness = residual = number of inconsistent equations across the 6 coord systems.
Move: change one GF(4) coeff of one U[k] or V[k] row (or swap/mix rows).
Accept if residual decreases; simulated-annealing-lite with restarts.
"""
import numpy as np, itertools, sys, json, time, random
sys.path.insert(0,'/home/director/CascadeProjects/kaggle-google-quantum/gf46_search')
from field import gf4_mul, gf4_inv
from karatsuba15 import U15, V15, T6, ext6_mul_digits
from refit import gf4_solve, tensor_hat, M4

def residual_and_W(U, V, T):
    """Return (residual, W) — residual = # RHS eqs unsatisfiable (0 => valid scheme)."""
    r = U.shape[0]
    P = np.zeros((r, 36), dtype=np.uint8)
    for k in range(r):
        for a in range(6):
            for b in range(6):
                P[k, a*6+b] = M4[U[k,a], V[k,b]]
    W = np.zeros((6, r), dtype=np.uint8)
    resid = 0
    for c in range(6):
        bvec = T[:,:,c].reshape(-1)
        sol, bad = gf4_solve_res(P, bvec)
        resid += bad
        if sol is not None:
            W[c] = sol
    return resid, W

def gf4_solve_res(A, b):
    """Row-reduce; return (solution-or-None, #inconsistent eqs)."""
    r, e = A.shape
    M = np.concatenate([A.T, b.reshape(-1,1)], axis=1).astype(np.uint8)
    rows, cols = M.shape[0], r
    piv_cols, pr = [], 0
    for col in range(cols):
        piv = next((rr for rr in range(pr, rows) if M[rr,col]), None)
        if piv is None: continue
        M[[pr,piv]] = M[[piv,pr]]
        ip = gf4_inv(M[pr,col])
        for j in range(cols+1):
            M[pr,j] = gf4_mul(ip, M[pr,j])
        for rr in range(rows):
            if rr != pr and M[rr,col]:
                f = M[rr,col]
                for j in range(cols+1):
                    M[rr,j] ^= gf4_mul(f, M[pr,j])
        piv_cols.append(col); pr += 1
        if pr == rows: break
    bad = int(M[pr:, cols].astype(bool).sum())
    if bad:
        return None, bad
    x = np.zeros(cols, dtype=np.uint8)
    for i, col in enumerate(piv_cols):
        x[col] = M[i, cols]
    return x, 0

def neighbors(U, V, rng):
    """Yield candidate (U',V') single-coeff mutations."""
    r = U.shape[0]
    k = rng.randrange(r)
    which = rng.randrange(2)
    j = rng.randrange(6)
    val = rng.randrange(4)
    U2, V2 = U.copy(), V.copy()
    if which == 0:
        U2[k, j] = val
    else:
        V2[k, j] = val
    return U2, V2

def walk(steps=20000, seed=0, keep_pairs=None):
    rng = random.Random(seed)
    # choose best drop-pair by initial residual
    best = None
    for drop in itertools.combinations(range(15), 2):
        keep = [i for i in range(15) if i not in drop]
        res, W = residual_and_W(U15[keep], V15[keep], T6)
        if best is None or res < best[0]:
            best = (res, keep)
    res0, keep = best
    U, V = U15[keep].copy(), V15[keep].copy()
    cur_res, cur_W = residual_and_W(U, V, T6)
    best_res = cur_res
    T0 = time.time()
    accepts = 0
    for s in range(steps):
        U2, V2 = neighbors(U, V, rng)
        res2, W2 = residual_and_W(U2, V2, T6)
        if res2 <= cur_res:
            U, V, cur_res, cur_W = U2, V2, res2, W2
            accepts += 1
            if res2 < best_res:
                best_res = res2
                print(f'step {s}: residual {res2}', flush=True)
            if res2 == 0:
                print('RANK-13 FOUND', flush=True)
                return 0, U, V, cur_W
    return best_res, U, V, cur_W

if __name__ == '__main__':
    res, U, V, W = walk(steps=int(sys.argv[1]) if len(sys.argv)>1 else 5000)
    print('final best residual:', res)
    if res == 0:
        np.savez('/home/director/CascadeProjects/kaggle-google-quantum/gf46_search/rank13.npz', U=U, V=V, W=W)
        print('saved rank13.npz')
