"""LNS with isotopy moves: random invertible GL(6,GF(4)) transforms applied to
candidate terms AND to the working target tensor. Residual is preserved by
construction (exact isotopy), but the walk teleports between basins whose
geometries differ — escapes plateaus that single-coeff mutations cannot.

Accumulators Ma, Mb, Mc map back any found solution to the ORIGINAL tensor T6.
"""
import numpy as np, itertools, sys, json, time, random, os
sys.path.insert(0,'/home/director/CascadeProjects/kaggle-google-quantum/gf46_search')
from field import gf4_mul, gf4_inv
from karatsuba15 import U15, V15, T6
from lns_walk import residual_and_W

LOG = os.environ.get('GF46_LOG', '/home/director/.local/state/devin-blackbox/gf46_r13.jsonl')
def emit(r):
    r['utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    open(LOG,'a').write(json.dumps(r)+'\n'); print(json.dumps(r), flush=True)

def gf4_matmul(A, B):
    n,m,p = A.shape[0], A.shape[1], B.shape[1]
    out = np.zeros((n,p), dtype=np.uint8)
    for i in range(n):
        for j in range(p):
            acc = 0
            for k in range(m):
                acc ^= gf4_mul(int(A[i,k]), int(B[k,j]))
            out[i,j] = acc
    return out

def gf4_inv_mat(M):
    n = M.shape[0]
    A = M.astype(np.uint8).copy()
    I = np.eye(n, dtype=np.uint8)
    for col in range(n):
        piv = next((r for r in range(col,n) if A[r,col]), None)
        if piv is None: return None
        A[[col,piv]] = A[[piv,col]]; I[[col,piv]] = I[[piv,col]]
        ip = gf4_inv(int(A[col,col]))
        for j in range(n):
            A[col,j] = gf4_mul(ip,int(A[col,j])); I[col,j] = gf4_mul(ip,int(I[col,j]))
        for r in range(n):
            if r != col and A[r,col]:
                f = int(A[r,col])
                for j in range(n):
                    A[r,j] ^= gf4_mul(f,int(A[col,j])); I[r,j] ^= gf4_mul(f,int(I[col,j]))
    return I

def rand_gl6(rng):
    while True:
        M = np.array([[rng.randrange(4) for _ in range(6)] for _ in range(6)], dtype=np.uint8)
        if gf4_inv_mat(M) is not None:
            return M

def apply_isotopy_tensor(T, side, M):
    """T'[a,b,c] with index on `side` contracted with M: T'[i,j,k] = sum_t M[i,t]*T[t,j,k] etc."""
    T2 = np.zeros_like(T)
    for i in range(6):
        for t in range(6):
            c = int(M[i,t])
            if not c: continue
            scaled = np.vectorize(lambda x: gf4_mul(c, int(x)))(T[t] if side==0 else (T[:,t,:] if side==1 else T[:,:,t])).astype(np.uint8)
            if side==0: T2[i,:,:] ^= scaled
            elif side==1: T2[:,i,:] ^= scaled
            else: T2[:,:,i] ^= scaled
    return T2

def iso_move(U,V,Twork, accs, rng):
    """Side 0/1: transform (U or V) and target together -> residual preserved (teleport).
    Side 2: transform only the target -> residual changes (jump to another basin);
    any found W maps back via accumulated Mc."""
    side = rng.randrange(3)
    M = rand_gl6(rng)
    if side==0:
        return gf4_matmul(U, M.T), V, apply_isotopy_tensor(Twork,0,M), [gf4_matmul(M,accs[0]), accs[1], accs[2]]
    if side==1:
        return U, gf4_matmul(V, M.T), apply_isotopy_tensor(Twork,1,M), [accs[0], gf4_matmul(M,accs[1]), accs[2]]
    return U, V, apply_isotopy_tensor(Twork,2,M), [accs[0], accs[1], gf4_matmul(M,accs[2])]

def mutate_coeff(U,V,rng):
    U2,V2 = U.copy(), V.copy()
    k = rng.randrange(U.shape[0]); j = rng.randrange(6)
    if rng.random()<0.5: U2[k,j] = rng.randrange(4)
    else: V2[k,j] = rng.randrange(4)
    return U2,V2

def run_base(si, res0, keep, gbest, rng, stall_limit, iso_rate, restart):
    U,V = U15[keep].copy(), V15[keep].copy()
    Tw = T6.copy()
    accs = [np.eye(6,dtype=np.uint8) for _ in range(3)]
    cur_res,cur_W = residual_and_W(U,V,Tw)
    if cur_res < gbest:
        gbest = cur_res
        emit({'kind':'best','base':si,'step':0,'residual':gbest,'source':'initial','restart':restart})
    stall=0; s=0; found=False
    while stall < stall_limit:
        s+=1
        if rng.random() < iso_rate:
            U2,V2,Tw2,accs2 = iso_move(U,V,Tw,[a.copy() for a in accs],rng)
            res2,W2 = residual_and_W(U2,V2,Tw2)
            if res2 <= cur_res:  # isotopy preserves -> accept always (teleport)
                U,V,Tw,accs,cur_res,cur_W = U2,V2,Tw2,accs2,res2,W2
                if cur_res < gbest:
                    gbest = cur_res
                    emit({'kind':'best','base':si,'step':s,'residual':gbest,'source':'isotopy','restart':restart})
                continue
            else:
                stall+=1; continue
        U2,V2 = mutate_coeff(U,V,rng)
        res2,W2 = residual_and_W(U2,V2,Tw)
        if res2 < cur_res:
            U,V,cur_res,cur_W = U2,V2,res2,W2; stall=0
            if res2 < gbest:
                gbest=res2; emit({'kind':'best','base':si,'step':s,'residual':res2,'restart':restart})
            if res2 == 0:
                np.savez('/home/director/CascadeProjects/kaggle-google-quantum/gf46_search/rank13_iso.npz',
                         U=U,V=V,W=cur_W,Ma=accs[0],Mb=accs[1],Mc=accs[2])
                emit({'kind':'FOUND','base':si,'step':s,'restart':restart}); found=True; break
        else:
            stall+=1
    emit({'kind':'base_done','base':si,'final_res':cur_res,'restart':restart})
    return gbest, found

def campaign():
    scored = []
    for drop in itertools.combinations(range(15),2):
        keep = [i for i in range(15) if i not in drop]
        res,_ = residual_and_W(U15[keep], V15[keep], T6)
        scored.append((res,keep))
    scored.sort()
    bases_env = os.environ.get('GF46_BASES')
    sel = [int(x) for x in bases_env.split(',')] if bases_env else list(range(len(scored)))
    restarts = int(os.environ.get('GF46_RESTARTS', '1'))
    stall_limit = int(os.environ.get('GF46_STALL', '30000'))
    iso_rate = float(os.environ.get('GF46_ISORATE', '0.03'))
    seed_base = int(os.environ.get('GF46_SEED', '700000'))
    emit({'kind':'iso_campaign','bases':len(sel),'min_init':scored[0][0],
          'restarts':restarts,'stall_limit':stall_limit,'iso_rate':iso_rate})
    gbest = 99
    for si in sel:
        res0,keep = scored[si]
        for restart in range(restarts):
            seed = seed_base+si if restarts==1 else seed_base + si*4096 + restart
            gbest, found = run_base(si, res0, keep, gbest,
                                    random.Random(seed), stall_limit, iso_rate, restart)
            if found:
                emit({'kind':'done','global_best':gbest}); return
    emit({'kind':'done','global_best':gbest})

if __name__ == '__main__':
    campaign()
