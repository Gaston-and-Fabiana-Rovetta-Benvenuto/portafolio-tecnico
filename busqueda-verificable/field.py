"""GF(4^6) multiplication tensor over GF(4), for rank-search of bilinear schemes.

GF(4) = GF(2)[w]/(w^2+w+1): elements 0,1,2,3 (2=om, 3=om+1), each 2 bits.
GF(4^6) element = 6 GF(4) digits, packed little-endian as 12-bit int.
Extension polynomial: x^6 + x + om  (irreducible over GF(4)? chosen and checked at runtime).
"""
import numpy as np

def gf4_add(a, b): return a ^ b

def gf4_mul(a, b):
    # polynomial basis {1, w}, w^2 = w+1
    a0, a1 = a & 1, a >> 1
    b0, b1 = b & 1, b >> 1
    c0 = a0 * b0 ^ a1 * b1          # 1*1 plus w*w -> w+1: const term gets a1b1
    c1 = a0 * b1 ^ a1 * b0 ^ a1 * b1
    return c0 | (c1 << 1)

def gf4_pow(a, e):
    r = 1
    for _ in range(e):
        r = gf4_mul(r, a)
    return r

def gf4_inv(a):
    assert a != 0
    return gf4_pow(a, 2)  # a^3=1 -> a^-1 = a^2

# GF(4^6) as GF(4)[x]/p, degree 6. Try x^6+x+2 first; fallback search for irreducible.
def ext_mul(a, b, poly):
    # a,b packed 12-bit (6 GF(4) digits); poly: list of 7 GF(4) coeffs, poly[6]=1
    tmp = [0] * 11
    for i in range(6):
        ai = (a >> (2 * i)) & 3
        if not ai:
            continue
        for j in range(6):
            bj = (b >> (2 * j)) & 3
            if bj:
                tmp[i + j] ^= gf4_mul(ai, bj)
    for k in range(10, 5, -1):
        c = tmp[k]
        if c:
            for j in range(6):
                tmp[k - 6 + j] ^= gf4_mul(c, poly[j])
    out = 0
    for i in range(6):
        out |= (tmp[i] & 3) << (2 * i)
    return out

def is_irreducible(poly):
    # x^{4^i} mod p for i=1..5 must not give x early; standard test via gcd(x^{4^i}-x, p)=1 for i<6 and x^{4^6}=x
    def poly_mod_x_pow(n, mod):
        # compute x^n mod p over GF(4), p as list len7
        # represent polys as dict exp->coef
        r = {0: 1}
        for _ in range(n):
            r = {e + 1: c for e, c in r.items()}
            if 6 in r:
                c = r.pop(6)
                for j in range(6):
                    r[j] = r.get(j, 0) ^ gf4_mul(c, mod[j])
            r = {e: c for e, c in r.items() if c}
        return r
    # x^{4^i} mod p
    cur = {1: 1}  # x
    for i in range(1, 7):
        # raise to 4th power: substitute x->x^4 means multiply powers: cur(x^4)=cur(x) composed? use direct: cur = cur(x)^4 mod p via x^{4e}
        new = {}
        for e, c in cur.items():
            new[4 * e] = c
        cur = new
        # reduce degrees >=6
        changed = True
        while changed:
            changed = False
            for e in sorted([e for e in cur if e >= 6], reverse=True):
                c = cur.pop(e)
                for j in range(6):
                    ne = e - 6 + j
                    cur[ne] = cur.get(ne, 0) ^ gf4_mul(c, poly[j])
                changed = True
        cur = {e: c for e, c in cur.items() if c}
        if i < 6:
            # gcd(x^{4^i}-x, p) must be 1: check x^{4^i} != x mod p
            if cur == {1: 1}:
                return False
    return cur == {1: 1}

def find_irreducible():
    import itertools
    for tail in itertools.product(range(4), repeat=6):
        if tail[0] == 0:
            continue
        poly = list(tail) + [1]
        if is_irreducible(poly):
            return poly
    raise RuntimeError('none found')

def build_tensor(poly):
    # T[a][b][c] = coeff of x^c in e_a * e_b over GF(4)
    T = np.zeros((6, 6, 6), dtype=np.uint8)
    for a in range(6):
        for b in range(6):
            p = ext_mul(1 << (2 * a), 1 << (2 * b), poly)
            for c in range(6):
                T[a, b, c] = (p >> (2 * c)) & 3
    return T
