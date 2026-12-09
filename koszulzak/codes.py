"""CSS code constructions and exact chain-complex integer-symplectic (Koszul) lifts."""

import numpy as np


def gf2_nullspace(M: np.ndarray) -> np.ndarray:
    rows, cols = M.shape
    Ar = M.copy().astype(np.uint8)
    pivs = []
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if Ar[i, c]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            Ar[[r, piv]] = Ar[[piv, r]]
        for i in range(rows):
            if i != r and Ar[i, c]:
                Ar[i] ^= Ar[r]
        pivs.append(c)
        r += 1
    free = [c for c in range(cols) if c not in pivs]
    basis = []
    for f in free:
        v = np.zeros(cols, dtype=np.uint8)
        v[f] = 1
        for idx, p in enumerate(pivs):
            v[p] = Ar[idx, f]
        basis.append(v)
    return np.array(basis, dtype=np.uint8)


def gf2_rank(M: np.ndarray) -> int:
    Ar = M.copy().astype(np.uint8)
    rows, cols = Ar.shape
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if Ar[i, c]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            Ar[[r, piv]] = Ar[[piv, r]]
        for i in range(r + 1, rows):
            if Ar[i, c]:
                Ar[i] ^= Ar[r]
        r += 1
    return r


def extract_logicals(H_comm: np.ndarray, H_stab: np.ndarray) -> np.ndarray:
    ker = gf2_nullspace(H_comm)
    cur = H_stab.copy()
    rk = gf2_rank(cur)
    logs = []
    for v in ker:
        cand = np.vstack([cur, v[None, :]])
        rk2 = gf2_rank(cand)
        if rk2 > rk:
            logs.append(v)
            cur = cand
            rk = rk2
    return np.array(logs, dtype=np.uint8)


def verify_symplectic_lift(H_X: np.ndarray, H_Z: np.ndarray, S_X: np.ndarray, S_Z: np.ndarray) -> bool:
    """Verify exact CSS mod-2 commutation, support match, and zero integer cross-talk S_X S_Z^T = 0."""
    css_ok = bool(np.all((H_X.astype(np.int64) @ H_Z.astype(np.int64).T) % 2 == 0))
    supp_x = bool(np.all(np.abs(S_X).astype(np.uint8) == H_X.astype(np.uint8)))
    supp_z = bool(np.all(np.abs(S_Z).astype(np.uint8) == H_Z.astype(np.uint8)))
    int_ok = bool(np.all(S_X.astype(np.int64) @ S_Z.astype(np.int64).T == 0))
    return css_ok and supp_x and supp_z and int_ok


def build_bb_code(ell: int, m: int, a_pows, b_pows):
    """Build a bivariate bicycle code and its exact integer-symplectic Koszul lift."""
    lm = ell * m

    def sm(dx, dy):
        M = np.zeros((lm, lm), dtype=np.uint8)
        for x in range(ell):
            for y in range(m):
                M[x * m + y, ((x + dx) % ell) * m + ((y + dy) % m)] = 1
        return M

    A = (sm(a_pows[0], 0) + sm(0, a_pows[1]) + sm(0, a_pows[2])) % 2
    B = (sm(0, b_pows[0]) + sm(b_pows[1], 0) + sm(b_pows[2], 0)) % 2
    H_X = np.hstack([A, B]) % 2
    H_Z = np.hstack([B.T, A.T]) % 2
    S_X = np.hstack([A.astype(np.float64), -B.astype(np.float64)])
    S_Z = np.hstack([B.T.astype(np.float64), A.T.astype(np.float64)])
    assert verify_symplectic_lift(H_X, H_Z, S_X, S_Z)
    L_Z = extract_logicals(H_X, H_Z)
    L_X = extract_logicals(H_Z, H_X)
    return H_X, H_Z, L_X, L_Z, S_X, S_Z


def build_tricycle_code(ell: int, m: int, n_p: int, poly_a, poly_b, poly_c):
    """Build a 3D trivariate tricycle code and its exact Koszul integer-symplectic lift."""
    g = ell * m * n_p

    def monom(ix, iy, iz):
        M = np.zeros((g, g), dtype=np.int64)
        for x in range(ell):
            for y in range(m):
                for z in range(n_p):
                    i = (x * m + y) * n_p + z
                    j = (((x + ix) % ell) * m + ((y + iy) % m)) * n_p + ((z + iz) % n_p)
                    M[i, j] += 1
        return M

    A = sum(monom(*p) for p in poly_a) % 2
    B = sum(monom(*p) for p in poly_b) % 2
    C = sum(monom(*p) for p in poly_c) % 2
    Z0 = np.zeros((g, g), dtype=np.int64)

    H_X = np.hstack([A.T, B.T, C.T]).astype(np.uint8)
    H_Z = np.vstack([
        np.hstack([C, Z0, A]),
        np.hstack([Z0, C, B]),
        np.hstack([B, A, Z0]),
    ]).astype(np.uint8)
    S_X = np.hstack([A.T, B.T, C.T]).astype(np.float64)
    S_Z = np.vstack([
        np.hstack([C, Z0, -A]),
        np.hstack([Z0, C, -B]),
        np.hstack([B, -A, Z0]),
    ]).astype(np.float64)
    assert verify_symplectic_lift(H_X, H_Z, S_X, S_Z)
    L_Z = extract_logicals(H_X, H_Z)
    L_X = extract_logicals(H_Z, H_X)
    return H_X, H_Z, L_X, L_Z, S_X, S_Z


def build_rotated_surface_code(d: int):
    """Build a distance-d rotated surface code with exact checkerboard symplectic lift."""
    n_q = d * d
    z_checks, x_checks = [], []
    for r in range(d - 1):
        for c in range(d - 1):
            if (r + c) % 2 == 0:
                z_checks.append([(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)])
            else:
                x_checks.append([(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)])
    for c in range(1, d - 1, 2):
        z_checks.append([(0, c), (0, c + 1)])
    for c in range(0, d - 1, 2):
        z_checks.append([(d - 1, c), (d - 1, c + 1)])
    for r in range(0, d - 1, 2):
        x_checks.append([(r, 0), (r + 1, 0)])
    for r in range(1, d - 1, 2):
        x_checks.append([(r, d - 1), (r + 1, d - 1)])

    mz, mx = len(z_checks), len(x_checks)
    H_Z = np.zeros((mz, n_q), dtype=np.uint8)
    S_Z = np.zeros((mz, n_q), dtype=np.float64)
    H_X = np.zeros((mx, n_q), dtype=np.uint8)
    S_X = np.zeros((mx, n_q), dtype=np.float64)
    for i, cs in enumerate(z_checks):
        for (r, c) in cs:
            H_Z[i, r * d + c] = 1
            S_Z[i, r * d + c] = 1.0
    for i, cs in enumerate(x_checks):
        for (r, c) in cs:
            H_X[i, r * d + c] = 1
            S_X[i, r * d + c] = 1.0 if ((r + c) % 2 == 0) else -1.0
    assert verify_symplectic_lift(H_X, H_Z, S_X, S_Z)
    L_Z = np.zeros(n_q, dtype=np.uint8)
    L_X = np.zeros(n_q, dtype=np.uint8)
    for k in range(d):
        L_Z[k * d + 0] = 1
        L_X[0 * d + k] = 1
    return H_Z, H_X, S_Z, S_X, L_Z, L_X
