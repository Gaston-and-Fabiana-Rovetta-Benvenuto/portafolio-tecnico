"""Build our own GF(4^6) rank-15 bilinear scheme over GF(4).

Base: GF(4^3) mult via 5-point interpolation (Winograd bound 2*3-1=5).
  poly a(x)=a0+a1 t+a2 t^2 (deg<=2); eval at 0,1,om,om^2,inf (leading coeff).
  product coeffs p0..p4 = pointwise products; reduce mod irreducible deg-3 GF(4) poly.
Tower: GF(4^6)=GF(4^3)[y]/(y^2 - alpha). Karatsuba: 3 mults in GF(4^3).
Output: U,V (R x 6 GF(4) coeff rows), W (6 x R) with T_hat = sum_k W[:,k] U[k,:] V[k,:].
Convention: element = (d0..d5) GF(4) digits; GF(4^6) elem = a + b*y, a,b in GF(4^3)
as packed (a0,a1,a2) then (b0,b1,b2). GF(4) digits encoded 0..3 (2=om,3=om^2).
"""
import numpy as np
from field import gf4_mul, gf4_inv, gf4_pow

OM = 2
PT = [0, 1, 2, 3, 'inf']

# --- GF(4^3) multiplication tensor via 5-point eval+reduce mod irreducible ---
# find irreducible deg-3 poly over GF(4)
def find_irr3():
    import itertools
    from field import is_irreducible  # works for deg6 only; write deg-3 test inline
    def irr3(poly):
        # reducible iff has a root or factors: test all 64 elements as roots suffices? deg-3 irreducible iff no root
        def ev(x):
            r = 0
            xp = 1
            for c in poly:
                r ^= gf4_mul(c, xp); xp = gf4_mul(xp, x)
            return r
        return all(ev(x) != 0 for x in range(4))
    for t in itertools.product(range(4), repeat=3):
        if t[0] == 0: continue
        p = list(t) + [1]
        if irr3(p): return p
    raise RuntimeError

P3 = find_irr3()

def ext3_mul_digits(a, b):
    # a,b lists of 3 GF(4) digits
    t = [0]*5
    for i in range(3):
        for j in range(3):
            t[i+j] ^= gf4_mul(a[i], b[j])
    # reduce deg>=3 using P3 = p0+p1 x+p2 x^2+x^3
    for k in (4, 3):
        c = t[k]
        if c:
            for j in range(3):
                t[k-3+j] ^= gf4_mul(c, P3[j])
    return t[:3]

# Build the 5-term scheme for GF(4^3): terms are (u,v,w) with u,v in GF(4)^3, w in GF(4)^3
# eval points e: L_e(a) = a0 + a1*e + a2*e^2 ; for 'inf': a2
# product value at point p -> we need coefficient recovery:
# Given products at 5 points, the deg-4 product poly coeffs, then reduce to 3 coords.
# Represent as linear map: for each output coord c (0..2), w_c,p coefficient of p-product.
def eval_form(e):
    if e == 'inf': return [0, 0, 1]
    return [1, e, gf4_mul(e, e)]

# product poly coeff c_k = combination of values at points; use inverse Vandermonde
# points: 0,1,om,om^2,inf -> value_i for i<4: poly(pi); inf -> coeff x^4
# Solve: vals = M_e * coeffs, M_e[i][k]=p_i^k (i<4), M_e[4][4]=1
M_e = np.zeros((5, 5), dtype=np.uint8)
for i, p in enumerate(PT[:4]):
    xp = 1
    for k in range(5):
        M_e[i, k] = xp; xp = gf4_mul(xp, p)
M_e[4, 4] = 1

def gf4_mat_inv(M):
    n = M.shape[0]
    A = M.copy().astype(np.uint8)
    I = np.eye(n, dtype=np.uint8)
    for col in range(n):
        piv = next(r for r in range(col, n) if A[r, col])
        A[[col, piv]] = A[[piv, col]]; I[[col, piv]] = I[[piv, col]]
        ip = gf4_inv(A[col, col])
        for j in range(n):
            A[col, j] = gf4_mul(ip, A[col, j]); I[col, j] = gf4_mul(ip, I[col, j])
        for r in range(n):
            if r != col and A[r, col]:
                f = A[r, col]
                for j in range(n):
                    A[r, j] ^= gf4_mul(f, A[col, j]); I[r, j] ^= gf4_mul(f, I[col, j])
    return I

M_inv = gf4_mat_inv(M_e)  # coeffs = M_inv * vals

# reduce deg-4 -> 3 coords mod P3: output coord c as linear comb of product coeffs
# reduction map R3: t[0..4] -> r[0..2]
R3 = np.zeros((3, 5), dtype=np.uint8)
for k in range(5):
    t = [0]*5; t[k] = 1
    for kk in (4, 3):
        c = t[kk]
        if c:
            for j in range(3):
                t[kk-3+j] ^= gf4_mul(c, P3[j])
    for c in range(3):
        R3[c, k] = t[c]

def gf4_matmul(A, B):
    out = np.zeros((A.shape[0], B.shape[1]), dtype=np.uint8)
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            acc = 0
            for k in range(A.shape[1]):
                acc ^= gf4_mul(A[i, k], B[k, j])
            out[i, j] = acc
    return out

W3 = gf4_matmul(R3, M_inv)  # (3x5) output coords from pointwise product values
U3 = np.array([eval_form(p) for p in PT], dtype=np.uint8)  # (5x3) forms on a
V3 = U3.copy()  # symmetric

def tensor3_hat():
    M = np.array([[gf4_mul(x, y) for y in range(4)] for x in range(4)], dtype=np.uint8)
    T = np.zeros((3, 3, 3), dtype=np.uint8)
    for i in range(5):
        for a in range(3):
            for b in range(3):
                pr = M[U3[i, a], V3[i, b]]
                for c in range(3):
                    T[a, b, c] ^= M[pr, W3[c, i]]
    return T

T3 = np.zeros((3, 3, 3), dtype=np.uint8)
for a in range(3):
    for b in range(3):
        r = ext3_mul_digits([1 if i == a else 0 for i in range(3)],
                            [1 if i == b else 0 for i in range(3)])
        for c in range(3):
            T3[a, b, c] = r[c]

if __name__ == '__main__':
    print('P3 =', P3)
    print('GF(4^3) rank-5 scheme valid:', np.array_equal(tensor3_hat(), T3))

# --- Tower GF(4^6) = GF(4^3)[y]/(y^2 - alpha), Karatsuba -> R=15 ---
# Need alpha non-square in GF(4^3): use t (root of P3), test non-squareness.
def e3_from_int(v):
    return [(v >> (2*i)) & 3 for i in range(3)]

def e3_to_int(d):
    return sum(d[i] << (2*i) for i in range(3))

def e3_mul(a, b):
    return e3_to_int(ext3_mul_digits(e3_from_int(a), e3_from_int(b)))

def e3_pow(a, e):
    r = 1
    for _ in range(e):
        r = e3_mul(r, a)
    return r

# alpha non-square: element t=2 (x) -> check t^32 != t? squares: order divides 63; a is square iff a^32==a? No: a square iff a in image of sq map iff a^{63/gcd(2,63)}=... For cyclic group order 63 (odd!), EVERY element is a square since gcd(2,63)=1!
# -> y^2 - alpha never irreducible over GF(4^3) (odd-order group). Need different extension.
# Alternative: GF(4^6) = GF(4^2)^3? Build GF(4^6) directly via irreducible deg-6 poly over GF(4):
# but then our "tower" basis (a + b*y) doesn't apply. Instead:
# GF(4^6) = GF(2^12): use tower GF(4^6) = GF(4^3) tensor GF(4)? Simplest: use composite
# GF(4^6) = GF(2^6)? no. Use basis: GF(4^6) = GF(4^3)[y]/(y^2+y+alpha) (Artin-Schreier char2!)
# y^2+y=alpha solvable iff Tr(alpha)=0; pick alpha with Tr!=0 -> irreducible.
def e3_tr(a):
    return a ^ e3_pow(a, 4) ^ e3_pow(a, 16)

ALPHA = None
for cand in range(1, 64):
    if e3_tr(cand) != 0:
        ALPHA = cand
        break
print('Artin-Schreier alpha =', ALPHA)

# Karatsuba for (a+b y)(c+d y) mod y^2+y+alpha:
# = ac + ad y + bc y + bd y^2 = ac + bd*alpha + (ad+bc+bd) y
# Karatsuba: m0=ac, m1=bd, m2=(a+b)(c+d)=ac+ad+bc+bd
# result lo = m0 + alpha*m1 ; hi = m2 + m0 + m1
# 3 GF(4^3)-mults -> rank 3*5 = 15.
# Coordinates: GF(4^6) elem digits (0..5): (a0,a1,a2,b0,b1,b2), a,b in GF(4^3).

U15 = np.zeros((15, 6), dtype=np.uint8)
V15 = np.zeros((15, 6), dtype=np.uint8)
# term k in 0..4: m0 = L3_k(a)*L3_k(c) -> u=[U3[k],0], v=[V3[k],0]
# term 5..9:   m1 = L3_k(b)*L3_k(d) -> u=[0,U3[k]], v=[0,V3[k]]
# term 10..14: m2 = L3_k(a+b)*L3_k(c+d) -> u=[U3[k],U3[k]], v=[V3[k],V3[k]]
for k in range(5):
    U15[k] = list(U3[k]) + [0,0,0]
    V15[k] = list(V3[k]) + [0,0,0]
    U15[5+k] = [0,0,0] + list(U3[k])
    V15[5+k] = [0,0,0] + list(V3[k])
    U15[10+k] = list(U3[k]) + list(U3[k])
    V15[10+k] = list(V3[k]) + list(V3[k])

# W: result coords (lo in GF(4^3) coords 0..2, hi in 3..5)
# lo = m0 + alpha*m1 ; hi = m2 + m0 + m1
# for each mult term k: contribution vector W3[:,k] gives GF(4^3) coords of that product.
W15 = np.zeros((6, 15), dtype=np.uint8)
for k in range(5):
    # m0 -> lo: +W3[:,k]
    for c in range(3):
        W15[c, k] = W3[c, k]
    # m1 -> lo: alpha * W3[:,k] ; hi: +W3[:,k]
    aw = [gf4_mul(ALPHA_d, 0) for ALPHA_d in (0,)]  # placeholder
    for c in range(3):
        # alpha*e where e is GF(4^3) element with coords W3[:,k]:
        # compute in GF(4^3): e3_mul(ALPHA, elem)
        elem = int(W3[:,k][c])  # wrong: W3 column is a full GF(4^3) coord vector, need full col
    # do it properly: the GF(4^3) element produced by term k has coords wvec = W3[:,k]
    wv0 = [int(x) for x in W3[:, k]]
    alpha_wv = ext3_mul_digits(e3_from_int(ALPHA), wv0)
    for c in range(3):
        W15[c, 5+k] = alpha_wv[c]      # lo contribution alpha*m1
        W15[3+c, 5+k] = wv0[c]         # hi contribution +m1
    # m2 -> hi: +W3[:,k]
    for c in range(3):
        W15[3+c, 10+k] = wv0[c]
    # m0 also contributes to hi? hi = m2 + m0 + m1 -> yes! +W3[:,k]
    for c in range(3):
        W15[3+c, k] = wv0[c]           # m0's hi contribution

def tensor6_hat():
    M = np.array([[gf4_mul(x, y) for y in range(4)] for x in range(4)], dtype=np.uint8)
    T = np.zeros((6, 6, 6), dtype=np.uint8)
    for i in range(15):
        for a in range(6):
            for b in range(6):
                pr = M[U15[i, a], V15[i, b]]
                for c in range(6):
                    T[a, b, c] ^= M[pr, W15[c, i]]
    return T

# reference tensor: multiplication in coords (a,b)->(lo,hi) via y^2+y+alpha
def ref_mul6(x, y):
    a = e3_from_int(x & 63)      # wait: x is packed 12-bit: low 6 bits = a (3 GF4 digits), high = b
    b = e3_from_int((x >> 6) & 63)
    # a = digits 0..2, b = digits 3..5 -> a = x&0b111111? digits 0,1,2 = bits 0..5 -> a=x&63; b=(x>>6)&63
    a = [(x >> (2*i)) & 3 for i in range(3)]
    b = [(x >> (2*i)) & 3 for i in range(3, 6)]
    m0 = ext3_mul_digits(a, b)  # WRONG: m0 = a*c where first factor coords...
    return x

def ext6_mul_digits(a, b):
    # a,b: 6 GF4 digits; split lo/hi halves
    al, ah, bl, bh = a[:3], a[3:], b[:3], b[3:]
    m0 = ext3_mul_digits(al, bl)
    m1 = ext3_mul_digits(ah, bh)
    ab = [al[i] ^ ah[i] for i in range(3)]
    bb = [bl[i] ^ bh[i] for i in range(3)]
    m2 = ext3_mul_digits(ab, bb)
    aM1 = ext3_mul_digits(e3_from_int(ALPHA), m1)
    lo = [m0[i] ^ aM1[i] for i in range(3)]
    hi = [m2[i] ^ m0[i] ^ m1[i] for i in range(3)]
    return lo + hi

T6 = np.zeros((6, 6, 6), dtype=np.uint8)
for a in range(6):
    for b in range(6):
        r = ext6_mul_digits([1 if i == a else 0 for i in range(6)],
                            [1 if i == b else 0 for i in range(6)])
        for c in range(6):
            T6[a, b, c] = r[c]

if __name__ == '__main__':
    print('GF(4^6) rank-15 scheme valid:', np.array_equal(tensor6_hat(), T6))
