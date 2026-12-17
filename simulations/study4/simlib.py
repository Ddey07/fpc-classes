"""simlib.py (v3) -- self-contained library for the class-test simulation study (numpy + scipy only).
v3 changes against v2: (i) the sign-change tests return p-values (bisection over the band level) instead of rejections at
fixed levels; (ii) the sign-change class and its two tests are also evaluated at each spacing h, on every offset subgrid
i, i+g, i+2g, ... (g = lag_for(p, h)), the resolution of the Chebyshev tests; (iii) the truth records S, C at each spacing
and the nesting checks O in C(h) in S(h); (iv) LEVELS gains 0.0125. The v2 functions s_certify and s_reject are kept
unchanged for the regression check.

Classes for the first k components (k = 2, 3), on an ordered grid of p points:
    S_k  sign-change property     v_j has exactly j-1 sign changes, j <= k
    C_k  Chebyshev property       consecutive-row minors of V_r = [v_1..v_r] of one strict sign, r <= k
    O_k  oscillatory covariance   all minors of order <= k nonnegative (+ nonsingular, positive lag-one correlations)
Tests (see DESIGN.md for the mathematics):
    1a  S_k confirm   simultaneous band on eigenvector entries and differences + eigengaps
    1b  S_k rule out  band on entries
    2a  C_k rule out  moment-inequality test on normalized consecutive minors (min and sum, minP)
    2b  C_k confirm   intersection-union t test, by lag g = 1, 2, 4 (rows i, i+g, ..., all offsets)
    3   O_k rule out  signed smallest canonical correlation of blocks (rows consecutive, columns disjoint from the rows;
                      order 3: columns on both sides), closed form, two-step bootstrap calibration, min or sum (Bonferroni).
                      Two constraint sets: FULL, and DYADIC (every column at distance 1, 2, 4, ... from the row block).
Observation schemes: regular grid; unequal grid (quadrature weights in the eigenproblem); values missing (pairwise-complete
covariance, statistics weighted by the number of curves available for each block).
"""
import itertools, time, platform, socket
import numpy as np
from scipy.stats import norm

LEVELS = (0.01, 0.0125, 0.025, 0.05, 0.10)    # v3: 0.0125 added (alpha/4 at 0.05)
LAGS = (1, 2, 4)
SPACINGS = (1, 2, 4)            # resolution in units of time: rows i, i+g, i+2g with g/(p-1) = h/11 of the domain (h = 1, 2, 4)

def lag_for(p, h):
    """Grid lag whose spacing in time is closest to h/11 of the domain (p = 12: lags 1, 2, 4; p = 24: 2, 4, 8; p = 48: 4, 9, 17; p = 96: 9, 17, 35)."""
    return max(1, int(round(h * (p - 1) / 11)))
F32 = np.float32

# =====================================================================================================================
# 1. designs
# =====================================================================================================================
def to_corr(S):
    d = np.sqrt(np.einsum('...ii->...i', S)); return S / d[..., :, None] / d[..., None, :]

def make_grid(p, scheme):
    """Time points in hours and quadrature weights (None on the equal grid)."""
    u = np.linspace(0, 1, p)
    if scheme != 'unequal': return 24 * u, None
    t = 24 * (0.3 * u + 0.7 * u ** 2)                                   # spacing grows by a factor of about 5.7 across the day
    w = np.empty(p); w[1:-1] = (t[2:] - t[:-2]) / 2; w[0] = (t[1] - t[0]) / 2; w[-1] = (t[-1] - t[-2]) / 2
    return t, w / w.mean()

def _ou(h, l=3.0): return np.exp(-h / l)
def _mat32(h, l=3.0): a = np.sqrt(3) * h / l; return (1 + a) * np.exp(-a)
def _se(h, l=3.0): return np.exp(-h ** 2 / (2 * l ** 2))

def _greens(p, seed=0):
    rng = np.random.default_rng(seed); b = np.cumsum(rng.uniform(0.15, 0.6, size=p)) + 1.0
    i, j = np.meshgrid(np.arange(p), np.arange(p), indexing='ij'); return b[np.minimum(i, j)] / b[np.maximum(i, j)]

def _ar2(p, theta, r=0.8):
    phi1, phi2 = 2 * r * np.cos(theta), -r ** 2; rho = np.zeros(p); rho[0] = 1.0; rho[1] = phi1 / (1 - phi2)
    for k in range(2, p): rho[k] = phi1 * rho[k - 1] + phi2 * rho[k - 2]
    i = np.arange(p); return rho[np.abs(i[:, None] - i[None, :])]

def _cheb(p, kind, d=0.0, seed=0, lam3=None):
    """Designed eigenvectors: v1 > 0, v2/v1 = u increasing ('interior'), with one zero step ('flat') or one decreasing step ('dip')."""
    t = np.linspace(0, 1, p); v1 = 1 + .6 * np.sin(np.pi * t); u = np.linspace(-1, 1, p).copy(); s = u[1] - u[0]; m = p // 4 + 1
    if kind == 'flat': u[m:] -= s
    if kind == 'dip': u[m:] -= s * (1 + d)
    Q, _ = np.linalg.qr(np.column_stack([v1, v1 * u, v1 * u ** 2])); Q = Q * np.where(Q.sum(0) >= 0, 1.0, -1.0)
    rng = np.random.default_rng(seed); F, _ = np.linalg.qr(np.column_stack([Q, rng.normal(size=(p, p - 3))])); F[:, :3] = Q
    lam = np.concatenate([[6, 3, 1.5] if lam3 is None else lam3, np.linspace(.6, .1, p - 3)]); return (F * lam) @ F.T

KERNEL_DESIGNS = ('se', 'matern32', 'ou', 'ou_nug', 'mcos0.1', 'mcos0.2', 'setrend', 'oumix', 'periodic', 'tilt', 'wiggle')
INDEX_DESIGNS = ('greens', 'ar2_0.1', 'ar2_0.3', 'cheb_int', 'cheb_flat', 'cheb_dip0.5', 'cheb_dip2')

def make_design(name, p, scheme='regular'):
    """Population covariance on the grid of the scheme. Returns (Sigma, t, w)."""
    t, w = make_grid(p, scheme); h = np.abs(t[:, None] - t[None, :]); s = t / 24.0; hs = np.abs(s[:, None] - s[None, :])
    if (name in INDEX_DESIGNS or name.startswith('tie')) and scheme == 'unequal': raise ValueError(f'{name} is defined on the index grid only')
    if name == 'se': S = _se(h)
    elif name == 'matern32': S = _mat32(h)
    elif name == 'ou': S = _ou(h)
    elif name == 'ou_nug': S = _ou(h) + 0.5 * np.eye(p)
    elif name.startswith('mcos'):
        e = float(name[4:]); S = to_corr((1 - e) * _mat32(h) + e * np.cos(np.pi * h / 6.0) * np.exp(-h / 8.0))
    elif name == 'setrend':
        tc = (t - t.mean()) / t.std(); u = 1 + 0.5 * tc; S = to_corr(_se(h) + 0.05 * np.outer(u, u))
    elif name == 'oumix': S = 0.5 * _ou(h, 2.0) + 0.5 * _ou(h, 6.0)
    elif name == 'periodic': S = to_corr(np.exp(-2 * np.sin(np.pi * h / 4.0) ** 2) * np.exp(-h ** 2 / (2 * 8.0 ** 2)))
    elif name == 'tilt':                                                # random level + random tilt + local noise: C_2 but not O_2
        b = (s - .5) * np.sqrt(12); S = np.ones((p, p)) + 0.6 * np.outer(b, b) + 0.3 * np.exp(-hs / 0.1)
    elif name == 'wiggle':                                              # level + tilt + a non-convex increasing component (+ noise)
        x = 0.5 + s; F = np.column_stack([np.ones(p), x, x ** 2 + 0.02 * np.sin(6 * np.pi * x)]); S = F @ F.T + 0.02 * np.exp(-hs / 0.1)
    elif name == 'greens': S = _greens(p)
    elif name.startswith('ar2_'): S = _ar2(p, float(name[4:]))
    elif name == 'cheb_int': S = _cheb(p, 'interior')
    elif name == 'cheb_flat': S = _cheb(p, 'flat')
    elif name.startswith('cheb_dip'): S = _cheb(p, 'dip', float(name[8:]))
    elif name.startswith('tie12_'):                                     # designed Chebyshev eigenvectors, lambda_1 = (1 + delta) lambda_2
        dl = float(name[6:]); S = _cheb(p, 'interior', lam3=[3 * (1 + dl), 3, 1.5])
    elif name.startswith('tie23_'):                                     # designed Chebyshev eigenvectors, lambda_2 = (1 + delta) lambda_3
        dl = float(name[6:]); S = _cheb(p, 'interior', lam3=[6, 1.5 * (1 + dl), 1.5])
    else: raise ValueError(name)
    return S, t, w

# =====================================================================================================================
# 2. small linear algebra, sign counts, minors
# =====================================================================================================================
def det_small(M):
    r = M.shape[-1]
    if r == 1: return M[..., 0, 0]
    if r == 2: return M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]
    a, b, c, d, e, f, g, h, i = (M[..., x, y] for x in range(3) for y in range(3))
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)

def s_minus(v):
    s = np.sign(v); s = s[s != 0]; return int((np.diff(s) != 0).sum())

def s_plus(v):
    best = {1: 0, -1: 0}; first = True
    for x in v:
        allowed = [1, -1] if x == 0 else [int(np.sign(x))]
        if first: best = {s: (0 if s in allowed else -10 ** 9) for s in (1, -1)}; first = False; continue
        best = {s: (max(best[s], best[-s] + 1) if s in allowed else -10 ** 9) for s in (1, -1)}
    return max(best.values())

def eig_desc(S):
    w, V = np.linalg.eigh(S); return w[..., ::-1], V[..., ::-1]

def cheb_minors(V, k, lag=1):
    """Hadamard-normalized minors of V_r on rows {i, i+lag, .., i+(r-1)lag}, every offset i, r = 1..k. V: (..., p, >= k)."""
    p = V.shape[-2]; rn = np.linalg.norm(V[..., :k], axis=-1); out = []
    for r in range(1, k + 1):
        n = p - (r - 1) * lag
        if n <= 0: out.append(np.zeros(V.shape[:-2] + (0,))); continue
        rows = np.arange(n)[:, None] + lag * np.arange(r)[None, :]
        out.append(det_small(V[..., rows, :r]) / np.prod(rn[..., rows], axis=-1))
    return out

def chon_min(R, k):
    """Smallest minor of order <= k on consecutive rows and arbitrary columns (exact for TN_k of a nonsingular matrix, Chon 1999)."""
    p = len(R); m = float(R.min())
    for r in range(2, k + 1):
        cols = np.array(list(itertools.combinations(range(p), r)))
        for i in range(p - r + 1):
            m = min(m, float(det_small(R[i:i + r][:, cols].transpose(1, 0, 2)).min()))
    return m

# =====================================================================================================================
# 3. oscillation statistics in closed form, constraint sets
# =====================================================================================================================
def curve_points(R):
    p = R.shape[-1]; idx = np.arange(p - 1); rho = R[..., idx, idx + 1]
    with np.errstate(divide='ignore', invalid='ignore'): u = R[..., :-1, :]; v = (R[..., 1:, :] - rho[..., None] * u) / np.sqrt(1 - rho ** 2)[..., None]
    return u, v

class Sets:
    """Index sets for one p: full and dyadic constraint sets for orders 1-3, and the variables of every block (for counts)."""
    def __init__(self, p, full3=True):
        self.p = p; pow2 = lambda d: (d > 0) & ((d & (d - 1)) == 0)
        self.cols2 = [np.array([j for j in range(p) if j not in (i, i + 1)]) for i in range(p - 1)]; self.a, self.b = np.triu_indices(p - 2, 1)
        m1 = [pow2(np.abs(np.r_[0:i, i + 1:p] - i)) for i in range(p)]
        d2 = lambda i, c: np.where(c < i, i - c, c - (i + 1))
        m2 = [pow2(d2(i, self.cols2[i][self.a])) & pow2(d2(i, self.cols2[i][self.b])) for i in range(p - 1)]
        self.dy12 = np.concatenate(m1 + m2); self.n1 = p * (p - 1); self.n12 = len(self.dy12)
        self.var12 = None                                               # built lazily (only needed with missing values)
        self.dy3 = []
        for i in range(p - 2):
            cols = sorted([i - d for d in 2 ** np.arange(10) if i - d >= 0] + [i + 2 + d for d in 2 ** np.arange(10) if i + 2 + d < p])
            J = [c for c in itertools.combinations(cols, 3) if not (c[2] < i or c[0] > i + 2)]; self.dy3.append(np.array(J, dtype=int).reshape(-1, 3))
        self.full3 = None
        if full3:
            comb = np.array(list(itertools.combinations(range(p - 3), 3))); self.full3 = []
            for i in range(p - 2):
                c = comb[~(comb[:, 2] < i) & ~(comb[:, 0] >= i)]; self.full3.append(np.where(c < i, c, c + 3))
            self.dy3_in_full = np.concatenate([np.all(pow2(np.where(J < i, i - J, J - (i + 2))), axis=1) for i, J in enumerate(self.full3)])

    def block_vars(self, order, which='full'):
        """(n_blocks, 2r) variable indices of every block, in the order of the statistics."""
        p = self.p
        if order == 12:
            v1 = [np.column_stack([np.full(p - 1, i), np.r_[0:i, i + 1:p]]) for i in range(p)]
            v1 = np.concatenate(v1); v1 = np.column_stack([v1, v1])                             # pad to 4 columns
            v2 = np.concatenate([np.column_stack([np.full(len(self.a), i), np.full(len(self.a), i + 1), self.cols2[i][self.a], self.cols2[i][self.b]]) for i in range(p - 1)])
            return np.concatenate([v1, v2])
        sets = self.full3 if which == 'full' else self.dy3
        return np.concatenate([np.column_stack([np.full(len(J), i), np.full(len(J), i + 1), np.full(len(J), i + 2), J]) for i, J in enumerate(sets)])

def pivots12(R, S_):
    """Orders 1 and 2 on the full diagonal-free set: signed smallest canonical correlation, closed form."""
    p = R.shape[-1]; u, v = curve_points(R); out = [R[..., i, np.r_[0:i, i + 1:p]] for i in range(p)]
    for i in range(p - 1):
        jj, ll = S_.cols2[i][S_.a], S_.cols2[i][S_.b]; uj, vj, ul, vl = u[..., i, jj], v[..., i, jj], u[..., i, ll], v[..., i, ll]
        r = R[..., jj, ll]
        with np.errstate(divide='ignore', invalid='ignore'):
            s = np.sqrt(1 - r ** 2); det = (uj * vl - vj * ul) / s; F = uj ** 2 + vj ** 2 + ((ul - r * uj) ** 2 + (vl - r * vj) ** 2) / s ** 2
            out.append(det / np.sqrt((F + np.sqrt(np.maximum(F ** 2 - 4 * det ** 2, 0))) / 2))
    return np.concatenate(out, -1)

def _adj_sym(a11, a22, a33, a12, a13, a23):
    c11 = a22 * a33 - a23 ** 2; c22 = a11 * a33 - a13 ** 2; c33 = a11 * a22 - a12 ** 2
    c12 = a13 * a23 - a12 * a33; c13 = a12 * a23 - a13 * a22; c23 = a12 * a13 - a11 * a23
    return c11, c22, c33, c12, c13, c23, a11 * c11 + a12 * c12 + a13 * c13

def pivots3(R, sets3, chunk=64, dtype=np.float64):
    """Order 3: rows {i, i+1, i+2}, columns {j < l < m}. Roots of det(G - lam K) = 0, G = R[J,I] R[I,I]^-1 R[I,J], K = R[J,J];
    statistic = det R[I,J] / sqrt(det R[I,I] det K lam_1 lam_2)."""
    single = R.ndim == 2; R = R[None] if single else R; B = R.shape[0]; out = np.empty((B, sum(len(s) for s in sets3)), dtype); pos = 0
    for i, J in enumerate(sets3):
        n = len(J)
        if n == 0: continue
        jj, ll, mm = J[:, 0], J[:, 1], J[:, 2]
        for s in range(0, B, chunk):
            Rc = R[s:s + chunk]; RI = Rc[:, i:i + 3, :]; RII = Rc[:, i:i + 3, i:i + 3]
            Gam = np.einsum('bap,bac->bpc', RI, np.linalg.solve(RII, RI)); dI = np.linalg.det(RII)[:, None]
            a, b_, c = RI[:, :, jj], RI[:, :, ll], RI[:, :, mm]
            d = (a[:, 0] * (b_[:, 1] * c[:, 2] - b_[:, 2] * c[:, 1]) - a[:, 1] * (b_[:, 0] * c[:, 2] - b_[:, 2] * c[:, 0]) + a[:, 2] * (b_[:, 0] * c[:, 1] - b_[:, 1] * c[:, 0]))
            g11, g22, g33, g12, g13, g23 = Gam[:, jj, jj], Gam[:, ll, ll], Gam[:, mm, mm], Gam[:, jj, ll], Gam[:, jj, mm], Gam[:, ll, mm]
            k12, k13, k23 = Rc[:, jj, ll], Rc[:, jj, mm], Rc[:, ll, mm]
            G11, G22, G33, G12, G13, G23, _ = _adj_sym(g11, g22, g33, g12, g13, g23); K11, K22, K33, K12, K13, K23, dK = _adj_sym(1.0, 1.0, 1.0, k12, k13, k23)
            e1 = (K11 * g11 + K22 * g22 + K33 * g33 + 2 * (K12 * g12 + K13 * g13 + K23 * g23)) / dK
            e2 = (G11 + G22 + G33 + 2 * (G12 * k12 + G13 * k13 + G23 * k23)) / dK; e3 = d ** 2 / (dI * dK)
            q = e1 / 3; pp = np.sqrt(np.maximum(e1 ** 2 - 3 * e2, 0)) / 3
            with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                r = np.nan_to_num(np.clip((2 * e1 ** 3 - 9 * e1 * e2 + 27 * e3) / 54 / pp ** 3, -1, 1), nan=1.0)
            l1 = q + 2 * pp * np.cos(np.arccos(r) / 3); sm = e1 - l1
            l2 = (sm + np.sqrt(np.maximum(sm ** 2 - 4 * e3 / np.maximum(l1, 1e-300), 0))) / 2
            den = dI * dK * l1 * l2; ok = (dI > 1e-12) & (dK > 1e-12) & (den > 0)
            with np.errstate(divide='ignore', invalid='ignore'): out[s:s + chunk, pos:pos + n] = np.where(ok, d / np.sqrt(np.where(ok, den, 1.0)), np.nan)
        pos += n
    return out[0] if single else out

def two_step(t, d, levels=LEVELS, chunk=64):
    """H0: theta_j >= 0 for all j.  t (m,) standardized estimates, d (B, m) standardized recentred bootstrap deviations.
    Step 1 (beta = a/5): K = (1-beta) quantile of max_j d_bj, slack lam_j = max(t_j - K, 0).
    Step 2: p_min = beta + P*(min_j (d_j + lam_j) <= min_j t_j), p_sum likewise with sum_j min(.,0)^2; reject if min(p_min, p_sum) <= a/2."""
    B = d.shape[0]; dmax = d.max(1); out = []
    for a in levels:
        beta = a / 5; K = np.quantile(dmax, 1 - beta); lam = np.maximum(t - K, 0.0)
        if np.all(lam > 0): out.append(False); continue
        act = lam < 8; ta = t[act]; la = lam[act].astype(d.dtype); Tmin = ta.min(); Tsum = float((np.minimum(ta, 0) ** 2).sum()); cmin = csum = 0
        for s in range(0, B, chunk):
            dl = d[s:s + chunk][:, act] + la; cmin += int((dl.min(1) <= Tmin).sum()); np.minimum(dl, 0, out=dl); csum += int(((dl * dl).sum(1, dtype=np.float64) >= Tsum).sum())
        out.append(bool(min(beta + cmin / B, beta + csum / B) <= a / 2))
    return out

# =====================================================================================================================
# 4. tests on the eigenvectors (S_k, C_k)
# =====================================================================================================================
def cheb_consistency(g, Gb, N):
    """2a. H0: all normalized minors >= 0. Returns the minP p-value of (T_min, T_sum)."""
    se = Gb.std(0, ddof=1); se[se == 0] = np.inf; t = g / se; tb = (Gb - g) / se; m = len(g); kap = max(np.sqrt(2 * np.log(m)), np.sqrt(np.log(N)))
    bind = t <= kap
    if not bind.any(): return 1.0
    Tmin = t.min(); Tsum = np.sum(np.minimum(t, 0) ** 2); Tb_min = tb[:, bind].min(1); Tb_sum = np.sum(np.minimum(tb[:, bind], 0) ** 2, 1); n = len(Tb_min)
    p_min = (1 + np.sum(Tb_min <= Tmin)) / (1 + n); p_sum = (1 + np.sum(Tb_sum >= Tsum)) / (1 + n)
    rmin = (1 + (Tb_min[None, :] <= Tb_min[:, None]).sum(1)) / (1 + n); rsum = (1 + (Tb_sum[None, :] >= Tb_sum[:, None]).sum(1)) / (1 + n)
    return float((1 + np.sum(np.minimum(rmin, rsum) <= min(p_min, p_sum))) / (1 + n))

def s_certify(V, Vb, gap_t, alpha):
    """1a. Every vector in the simultaneous band (entries and first differences) has exactly j-1 sign changes, and gaps certified."""
    k = V.shape[1]; D, Db = np.diff(V, axis=0), np.diff(Vb, axis=1)
    seV = Vb.std(0, ddof=1); seD = Db.std(0, ddof=1); seV[seV == 0] = 1e-12; seD[seD == 0] = 1e-12
    M = np.maximum(np.max(np.abs(Vb - V) / seV, axis=(1, 2)), np.max(np.abs(Db - D) / seD, axis=(1, 2))); q = np.quantile(M, 1 - alpha)
    sV = np.where(V - q * seV > 0, 1, np.where(V + q * seV < 0, -1, 0)); sD = np.where(D - q * seD > 0, 1, np.where(D + q * seD < 0, -1, 0))
    for j in range(k):
        sg = sV[:, j]
        if sg[0] == 0 or sg[-1] == 0: return False
        ci = np.where(sg != 0)[0]
        if int(np.sum(np.diff(sg[ci]) != 0)) != j: return False
        for a_, b_ in zip(ci[:-1], ci[1:]):
            if b_ - a_ == 1: continue
            if sg[a_] == sg[b_]: return False
            if b_ - a_ == 2: continue
            d = sD[a_:b_, j]
            if not (np.all(d == 1) or np.all(d == -1)): return False
    return bool(gap_t > norm.ppf(1 - alpha))

def s_reject(V, Vb, alpha):
    """1b. For some j every vector in the band (entries) has more, or fewer, than j-1 sign changes."""
    k = V.shape[1]; seV = Vb.std(0, ddof=1); seV[seV == 0] = 1e-12; q = np.quantile(np.max(np.abs(Vb - V) / seV, axis=(1, 2)), 1 - alpha)
    sV = np.where(V - q * seV > 0, 1, np.where(V + q * seV < 0, -1, 0))
    for j in range(k):
        sg = sV[:, j]; c = sg[sg != 0]; lower = int(np.sum(np.diff(c) != 0)) if len(c) > 1 else 0
        if lower > j or s_plus(sg.astype(float)) < j: return True
    return False

def _cert_one(sg, sd, j):
    """Certify exactly j sign changes for one vector on one (sub)grid, given band signs of entries sg and of differences sd."""
    if sg[0] == 0 or sg[-1] == 0: return False
    ci = np.where(sg != 0)[0]
    if int(np.sum(np.diff(sg[ci]) != 0)) != j: return False
    for a_, b_ in zip(ci[:-1], ci[1:]):
        if b_ - a_ == 1: continue
        if sg[a_] == sg[b_]: return False
        if b_ - a_ == 2: continue
        d = sd[a_:b_]
        if not (np.all(d == 1) or np.all(d == -1)): return False
    return True

def _viol_one(sg, j):
    """Band signs of one vector on one (sub)grid show certainly more, or certainly fewer, than j sign changes."""
    c = sg[sg != 0]; lower = int(np.sum(np.diff(c) != 0)) if len(c) > 1 else 0
    return lower > j or s_plus(sg.astype(float)) < j

def _pval(reject, M, tol=1e-4):
    """Bootstrap p-value of a band test: smallest alpha with reject(quantile(M, 1 - alpha)), by bisection (reject is
    monotone in the band half-width q: a wider band certifies less and shows fewer certain violations)."""
    qa = lambda a: np.quantile(M, 1 - a)
    if not reject(qa(1.0)): return 1.0
    lo, hi = 0.0, 1.0                                                   # reject(qa(hi)) is True
    if reject(qa(tol)): return tol
    lo = tol
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if reject(qa(mid)): hi = mid
        else: lo = mid
    return hi

def _max_changes(sg, sd):
    """Upper bound on the number of sign changes of any vector in the band, on one (sub)grid. sg: band signs of the entries
    (0 = interval contains 0), sd: band signs of the differences between consecutive points of the same (sub)grid.
    A zero run whose differences (including the two bounding steps) have one certain sign is a monotone stretch: at most one
    crossing, none between two entries of the same sign. Any other zero run is free (s+ of the run with its ends)."""
    n = len(sg); nz = np.where(sg != 0)[0]
    if len(nz) == 0: return 1 if (len(sd) and (np.all(sd == 1) or np.all(sd == -1))) else max(n - 1, 0)
    mono = lambda a, b: b > a and (np.all(sd[a:b] == 1) or np.all(sd[a:b] == -1))      # differences a..b-1 span entries a..b
    tot = 0; f_, l_ = nz[0], nz[-1]
    if f_ > 0: tot += 1 if mono(0, f_) else f_                                         # leading zero run
    if l_ < n - 1: tot += 1 if mono(l_, n - 1) else (n - 1 - l_)                       # trailing zero run
    for a, b in zip(nz[:-1], nz[1:]):
        if b - a == 1 or mono(a, b): tot += int(sg[a] != sg[b])
        else: tot += s_plus(sg[a:b + 1].astype(float))
    return tot

def _out(cert, viol, Mc, Me, gap_t, levels):
    if levels is not None:
        return [bool(cert(np.quantile(Mc, 1 - a)) and gap_t > norm.ppf(1 - a)) for a in levels], [bool(viol(np.quantile(Me, 1 - a))) for a in levels]
    return max(_pval(cert, Mc), float(norm.sf(gap_t))), _pval(viol, Me)

def s_pvalues(V, Vb, gap_t, g=1, levels=None):
    """Sign-change class at lag g. Returns (p_confirm, p_rule_out).
    g = 1 (native grid): exactly j-1 sign changes for every v_j, j <= k; the v2 tests (identical to s_certify, s_reject).
    g >= 2: S(g) = every v_j has at most j-1 sign changes on every offset subgrid c, c+g, c+2g, ... (s+ <= j-1) and at least
    j-1 on the native grid (s- >= j-1). For g = 1 this is the native class. C(g) is contained in S(g) whenever the eigenvectors
    satisfy the native lower bound, which holds for k = 2 by orthogonality to v_1 > 0.
    Confirm: one simultaneous band on the entries, the lag-g differences (subgrid steps) and the lag-1 differences, plus the
    eigengap condition (p-value max with 1 - Phi(gap_t)). Rule out: band on the entries; a certain excess of sign changes on
    some subgrid, or a certain shortfall on the native grid.
    levels (checks only): return the decisions at these levels instead of p-values."""
    k = V.shape[1]; seV = Vb.std(0, ddof=1); seV[seV == 0] = 1e-12; Me = np.max(np.abs(Vb - V) / seV, axis=(1, 2))
    sgn = lambda X, se, q: np.where(X - q * se > 0, 1, np.where(X + q * se < 0, -1, 0))
    if g == 1:
        D, Db = np.diff(V, axis=0), np.diff(Vb, axis=1); seD = Db.std(0, ddof=1); seD[seD == 0] = 1e-12
        Mc = np.maximum(Me, np.max(np.abs(Db - D) / seD, axis=(1, 2)))
        cert = lambda q: (lambda sV, sD: all(_cert_one(sV[:, j], sD[:, j], j) for j in range(k)))(sgn(V, seV, q), sgn(D, seD, q))
        viol = lambda q: (lambda sV: any(_viol_one(sV[:, j], j) for j in range(k)))(sgn(V, seV, q))
        return _out(cert, viol, Mc, Me, gap_t, levels)
    Dg, Dgb = V[g:] - V[:-g], Vb[:, g:] - Vb[:, :-g]; seG = Dgb.std(0, ddof=1); seG[seG == 0] = 1e-12
    Mc = np.maximum(Me, np.max(np.abs(Dgb - Dg) / seG, axis=(1, 2)))
    offs = [c for c in range(g) if len(range(c, len(V), g)) >= 2]
    def cert(q):
        sV, sG = sgn(V, seV, q), sgn(Dg, seG, q)
        for j in range(k):
            c_ = sV[:, j][sV[:, j] != 0]
            if len(c_) < 1 or int(np.sum(np.diff(c_) != 0)) < j: return False             # native lower bound s- >= j-1
            if any(_max_changes(sV[c::g, j], sG[c::g, j]) > j for c in offs): return False  # subgrid upper bound s+ <= j-1
        return True
    def viol(q):
        sV = sgn(V, seV, q)
        for j in range(k):
            if s_plus(sV[:, j].astype(float)) < j: return True                            # certainly fewer on the native grid
            for c in offs:
                c_ = sV[c::g, j][sV[c::g, j] != 0]
                if len(c_) > 1 and int(np.sum(np.diff(c_) != 0)) > j: return True        # certainly more on a subgrid
        return False
    return _out(cert, viol, Mc, Me, gap_t, levels)

def s_true_lag(V, k, g):
    """True S(g): s+(v_j) <= j-1 on every offset subgrid at lag g, and s-(v_j) >= j-1 on the native grid, j <= k."""
    for j in range(k):
        v = np.where(np.abs(V[:, j]) < 1e-10, 0.0, V[:, j])
        if s_minus(v) < j: return False
        for c in range(g):
            if len(v[c::g]) >= 2 and s_plus(v[c::g]) > j: return False
    return True

# =====================================================================================================================
# 5. truth
# =====================================================================================================================
def truth(Sigma, w=None, sets=None, tol=1e-9):
    """True classes for k = 2, 3 and the population values of the oscillation statistics on each constraint set."""
    p = len(Sigma); A = Sigma if w is None else np.sqrt(w)[:, None] * Sigma * np.sqrt(w)[None, :]; lam, V = eig_desc(A); R = to_corr(Sigma); out = {}
    sets = sets or Sets(p, full3=p <= 48)
    for k in (2, 3):
        gaps = bool(np.all(-np.diff(lam[:k + 1]) > tol * lam[0])); cnt = []
        for j in range(k):
            v = np.where(np.abs(V[:, j]) < 1e-10, 0.0, V[:, j]); cnt.append((s_minus(v), s_plus(v)))
        S = gaps and all(c == (j, j) for j, c in enumerate(cnt)); g = cheb_minors(V, k, 1)
        C = gaps and all((np.sign(x.sum()) * x).min() > tol for x in g); cm = chon_min(R, k); O = cm >= -tol
        out[f'k{k}'] = dict(S=bool(S), C=bool(C), O=bool(O), L=3 if O else 2 if C else 1 if S else 0, sign_counts=[c[0] for c in cnt],
                            cheb_min=[float((np.sign(x.sum()) * x).min()) for x in g], chon_min=cm,
                            cheb_min_lag={str(lg): float(min((np.sign(x.sum()) * x).min() for x in cheb_minors(V, k, lg) if x.size)) for lg in LAGS if (k - 1) * lg < p - 2},
                            cheb_min_h={str(h): float(min((np.sign(x.sum()) * x).min() for x in cheb_minors(V, k, lag_for(p, h)) if x.size)) for h in SPACINGS if (k - 1) * lag_for(p, h) < p - 2},
                            rel_gaps=[float((lam[j] - lam[j + 1]) / lam[0]) for j in range(k)],
                            S_h={str(h): bool(gaps and s_true_lag(V, k, lag_for(p, h))) for h in SPACINGS if (k - 1) * lag_for(p, h) < p - 2},
                            C_h={str(h): bool(gaps and min((np.sign(x.sum()) * x).min() for x in cheb_minors(V, k, lag_for(p, h)) if x.size) > tol) for h in SPACINGS if (k - 1) * lag_for(p, h) < p - 2})
        T = out[f'k{k}']; T['L_h'] = {h: (3 if O else (2 if (T['C_h'][h] and T['S_h'][h]) else (-1 if T['C_h'][h] else (1 if T['S_h'][h] else 0)))) for h in T['C_h']}
        T['nest_violations'] = [f'C({h}) not in S({h})' for h in T['C_h'] if T['C_h'][h] and not T['S_h'][h]] + [f'O not in C({h})' for h in T['C_h'] if O and not T['C_h'][h]] + (['O not in C(native)'] if O and not C else [])
    t12 = pivots12(R, sets); t3d = pivots3(R, sets.dy3)
    out['pop'] = dict(O2_full=float(t12.min()), O2_dyadic=float(t12[sets.dy12].min()), O3_dyadic=float(min(t12[sets.dy12].min(), t3d.min())),
                      O3_full=(float(min(t12.min(), pivots3(R, sets.full3).min())) if sets.full3 is not None else None))
    out['m'] = dict(O2_full=int(sets.n12), O2_dyadic=int(sets.dy12.sum()), O3_dyadic=int(sets.dy12.sum() + sum(len(x) for x in sets.dy3)),
                    O3_full=(int(sets.n12 + sum(len(x) for x in sets.full3)) if sets.full3 is not None else None))
    out['min_eig_corr'] = float(np.linalg.eigvalsh(R)[0]); out['lag1_corr_min'] = float(np.diag(R, 1).min())
    return out

# =====================================================================================================================
# 6. data, observation schemes, covariance estimation
# =====================================================================================================================
def gen_curves(L, N, dist, rng):
    Z = rng.standard_normal((N, L.shape[0]))
    if dist.startswith('t'): df = int(dist[1:]); Z = Z * np.sqrt((df - 2) / rng.chisquare(df, size=(N, 1)))     # elliptical t, unit variance
    return Z @ L.T

def gen_mask(scheme, N, p, rng):
    """True = observed. 'mcarXX': each value missing independently with probability XX%.
    'gap': with probability 1/2 a curve loses one contiguous window of length p/4 at a uniformly random position."""
    if scheme.startswith('mcar'): return rng.random((N, p)) >= int(scheme[4:]) / 100
    if scheme == 'gap':
        M = np.ones((N, p), bool); L_ = max(2, p // 4); hit = rng.random(N) < 0.5; st = rng.integers(0, p - L_ + 1, size=N)
        for n in np.where(hit)[0]: M[n, st[n]:st[n] + L_] = False
        return M
    return None

def cov_stack(X, M=None):
    """Covariance and correlation matrices of a stack X (b, N, p).
    With a mask M (b, N, p): pairwise-complete covariance (for the eigenvector tests), and a correlation matrix in which
    entry (j, l) uses the variances of j and l over the SAME curves as the cross product, so that |R_jl| <= 1."""
    if M is None:
        Xc = X - X.mean(1, keepdims=True); S = np.einsum('bni,bnj->bij', Xc, Xc) / (X.shape[1] - 1); return S, to_corr(S)
    Mf = M.astype(np.float64); mu = (X * Mf).sum(1, keepdims=True) / np.maximum(Mf.sum(1, keepdims=True), 1); Z = np.where(M, X - mu, 0.0)
    cross = np.einsum('bni,bnj->bij', Z, Z); Q = np.einsum('bni,bnj->bij', Z ** 2, Mf)          # Q[i, j] = sum of z_i^2 over curves with j observed
    S = cross / np.maximum(np.einsum('bni,bnj->bij', Mf, Mf) - 1, 1); R = cross / np.sqrt(np.maximum(Q * np.swapaxes(Q, -1, -2), 1e-300))
    return S, R

def clean(th, thb):
    """Blocks whose statistic is undefined (a pairwise-complete 3x3 block that is not positive definite, or |r| = 1) are
    made uninformative: dropped when undefined in the sample, set to the sample value in a bootstrap draw. Returns counts."""
    bs = ~np.isfinite(th); nb = int(bs.sum())
    if nb: th[bs] = 1.0; thb[:, bs] = 1.0
    bb = ~np.isfinite(thb); fb = float(bb.mean()) if bb.any() else 0.0
    if fb: thb[bb] = np.broadcast_to(th.astype(thb.dtype), thb.shape)[bb]
    return nb, fb

def block_counts(Cnt, vars_):
    """Smallest pairwise count among the variables of each block."""
    q = vars_.shape[1]; m = np.full(len(vars_), np.inf)
    for a in range(q):
        for b in range(a + 1, q): m = np.minimum(m, Cnt[vars_[:, a], vars_[:, b]])
    return m

# =====================================================================================================================
# 7. one replicate
# =====================================================================================================================
def analyze(X, B, rng, sets, M=None, w=None, o3_full=True, chunk=50, osc=True):
    """All tests for k = 2 and 3 on one data set. Rejections are recorded at LEVELS."""
    N, p = X.shape; t0 = time.time(); out = {}
    S, R = cov_stack(X[None], None if M is None else M[None]); S, R = S[0], R[0]; Sb = np.empty((B, p, p)); Rb = np.empty((B, p, p)); idx = rng.integers(0, N, size=(B, N))
    for s in range(0, B, chunk): Sb[s:s + chunk], Rb[s:s + chunk] = cov_stack(X[idx[s:s + chunk]], None if M is None else M[idx[s:s + chunk]])
    # ---------------- eigenvector tests
    sw = None if w is None else np.sqrt(w); A = S if sw is None else sw[:, None] * S * sw[None, :]; Ab = Sb if sw is None else sw[None, :, None] * Sb * sw[None, None, :]
    lam, V = eig_desc(A); lamb, Vb = eig_desc(Ab); V = V[:, :4]; Vb = Vb[:, :, :4]
    sg = np.sign(np.einsum('bij,ij->bj', Vb, V)); sg[sg == 0] = 1; Vb = Vb * sg[:, None, :]
    for k in (2, 3):
        gap = -np.diff(lam[:k + 1]); gapb = -np.diff(lamb[:, :k + 1], axis=1); gt = float((gap / gapb.std(0, ddof=1)).min()); r = {'gap_t': round(gt, 3)}
        for lag in sorted(set(LAGS) | {lag_for(p, h) for h in SPACINGS}):
            if (k - 1) * lag >= p - 2: continue
            g = cheb_minors(V, k, lag); gb = cheb_minors(Vb, k, lag); ori = [np.sign(x.sum()) or 1.0 for x in g]
            gg = np.concatenate([o * x for o, x in zip(ori, g)]); ggb = np.concatenate([o * x for o, x in zip(ori, gb)], axis=1)
            se = ggb.std(0, ddof=1); se[se == 0] = np.inf; r[f'C_t{lag}'] = round(float((gg / se).min()), 3)
            r[f'C_ro{lag}'] = round(cheb_consistency(gg, ggb, N), 4)
            if lag == 1: r['C_rule_out_p'] = r['C_ro1']
        for h in SPACINGS:
            if f'C_t{lag_for(p, h)}' in r: r[f'C_h{h}'] = r[f'C_t{lag_for(p, h)}']; r[f'Cro_h{h}'] = r[f'C_ro{lag_for(p, h)}']
        pc, pr = s_pvalues(V[:, :k], Vb[:, :, :k], gt, 1); r['S_conf_p'] = round(pc, 5); r['S_ro_p'] = round(pr, 5)
        for h in SPACINGS:
            g_ = lag_for(p, h)
            if (k - 1) * g_ >= p - 2: continue
            pc, pr = s_pvalues(V[:, :k], Vb[:, :, :k], gt, g_); r[f'S_conf_p_h{h}'] = round(pc, 5); r[f'S_ro_p_h{h}'] = round(pr, 5)
        out[f'k{k}'] = r
    t1 = time.time()
    if not osc:
        out['sec'] = [round(t1 - t0, 2), 0.0, 0.0, 0.0]; out['bad'] = 0; out['bad_boot'] = 0.0; return out
    # ---------------- oscillation tests
    del Sb; bad = [0, 0.0]
    if M is None: n12 = n3f = n3d = float(N)
    else:
        Cnt = M.astype(np.float64).T @ M.astype(np.float64)
        if sets.var12 is None: sets.var12 = sets.block_vars(12); sets.var3d = sets.block_vars(3, 'dyadic'); sets.var3f = sets.block_vars(3, 'full') if sets.full3 is not None else None
        n12 = block_counts(Cnt, sets.var12); n3d = block_counts(Cnt, sets.var3d); n3f = block_counts(Cnt, sets.var3f) if (o3_full and sets.var3f is not None) else None
    def std(th, thb, n):                                                # t = theta_hat sqrt(n), d = (theta* - theta_hat) sqrt(n), in place
        nb, fb = clean(th, thb); bad[0] += nb; bad[1] = max(bad[1], fb); sc = np.sqrt(n); thb -= th.astype(F32); thb *= (F32(sc) if np.isscalar(sc) else sc.astype(F32)); return th * sc, thb
    th12 = pivots12(R, sets); thb12 = pivots12(Rb, sets).astype(F32); t12, d12 = std(th12, thb12, n12); del thb12
    out['O2_full'] = two_step(t12, d12); out['O2_dyadic'] = two_step(t12[sets.dy12], d12[:, sets.dy12]); t2 = time.time()
    th3 = pivots3(R, sets.dy3); thb3 = pivots3(Rb, sets.dy3, dtype=F32); t3, d3 = std(th3, thb3, n3d)
    out['O3_dyadic'] = two_step(np.concatenate([t12[sets.dy12], t3]), np.concatenate([d12[:, sets.dy12], d3], 1)); t3_ = time.time()
    if o3_full and sets.full3 is not None:
        th3 = pivots3(R, sets.full3); thb3 = pivots3(Rb, sets.full3, dtype=F32); t3, d3 = std(th3, thb3, n3f); del thb3
        out['O3_full'] = two_step(np.concatenate([t12, t3]), np.concatenate([d12, d3], 1))
    out['bad'] = bad[0]; out['bad_boot'] = round(bad[1], 6)
    out['sec'] = [round(t1 - t0, 2), round(t2 - t1, 2), round(t3_ - t2, 2), round(time.time() - t3_, 2)]     # eigen tests, order 2, order-3 dyadic, order-3 full
    return out

def machine():
    return dict(host=socket.gethostname(), cpu=platform.processor() or platform.machine(), python=platform.python_version(), numpy=np.__version__)
