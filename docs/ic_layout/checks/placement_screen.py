# 1단계 참고 계산 (PINN 아님): 선형 사인 모드 모형으로 본 센서 배치별 c 식별 가능성.
# 실행: python placement_screen.py  (CPU 약 6분) -> placement_screen.json, 표준 출력은 placement_screen_out.txt 로 저장해 둠
# Does sensor position matter at a fixed sensor count? Linear sine-mode model of the pond problem
# (same model, data and profile as docs/review/checks/profile_seeds.py), but many sensor layouts:
#   grid   : notebook layout, n_side x n_side points on linspace(0.1, 0.9)
#   rand r : uniform random points in [0.1, 0.9]^2 on the 0.01 lattice, NESTED (layout with n sensors
#            = first n points of the same random sequence), r = 0..R-1
# For each layout and case (B1: v0 = 0 known, B2: u0 and v0 unknown) the profile P(c) is computed for the
# noise-free data and NSEED noisy draws (noise 1% of max amplitude), for two ridge strengths.
import math, sys, json, time, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "review", "checks"))
from pond import fdm

C_TRUE, T, NOBS, M = 0.8, 1.0, 101, 20
NOISE, AMP = 0.01, 1.0
R, NSEED, ALPHAS = 10, 3, (1e-4, 1e-2)
COUNTS = (9, 16, 25, 36)
ts = np.linspace(0.0, T, NOBS)
t0 = time.time()
U201, _ = fdm(201, C_TRUE)
print(f"truth ready {time.time()-t0:.0f}s", flush=True)
m = np.arange(1, M + 1)
MM, NN = np.meshgrid(m, m, indexing="ij"); MM, NN = MM.ravel(), NN.ravel()
W = math.pi * np.sqrt(MM ** 2 + NN ** 2)
K = W.size

def phi(x, y):
    return 2.0 * np.sin(np.pi * np.outer(x, MM)) * np.sin(np.pi * np.outer(y, NN))

def grid_layout(n):
    k = int(round(math.sqrt(n)))
    s1 = np.round(np.linspace(0.1, 0.9, k) * 100) / 100
    SX, SY = np.meshgrid(s1, s1, indexing="xy")
    return SX.ravel(), SY.ravel()

def random_sequence(r, nmax=max(COUNTS)):
    rng = np.random.default_rng(1000 + r)
    seen, pts = set(), []
    while len(pts) < nmax:
        p = tuple(rng.integers(10, 91, size=2))
        if p not in seen:
            seen.add(p); pts.append(p)
    pts = np.array(pts) / 100.0
    return pts[:, 0], pts[:, 1]

cs = np.round(np.arange(0.30, 2.0001, 0.01), 4)
cs = np.unique(np.concatenate([cs, np.round(np.arange(0.70, 0.9001, 0.0025), 4)]))
Ct_all = [np.cos(c * np.outer(ts, W)) for c in cs]
St_all = [np.sin(c * np.outer(ts, W)) for c in cs]
sig2 = (NOISE * AMP) ** 2

def profiles(Ds, P, case, alpha):
    """Ds: (nd, NOBS, ns). Returns (nd, len(cs)) profile values."""
    G = P.T @ P
    DP = Ds @ P                                   # (nd, NOBS, K)
    dd = np.sum(Ds * Ds, axis=(1, 2))
    out = np.empty((Ds.shape[0], len(cs)))
    for i in range(len(cs)):
        Ct = Ct_all[i]
        if case == "B1":
            H = (Ct.T @ Ct) * G
            b = np.einsum("tk,dtk->kd", Ct, DP)
        else:
            St = St_all[i]
            H = np.block([[(Ct.T @ Ct) * G, (Ct.T @ St) * G], [(St.T @ Ct) * G, (St.T @ St) * G]])
            b = np.concatenate([np.einsum("tk,dtk->kd", Ct, DP), np.einsum("tk,dtk->kd", St, DP)])
        H[np.diag_indices_from(H)] += alpha
        a = np.linalg.solve(H, b)
        out[:, i] = (dd - np.sum(b * a, axis=0)) / sig2
    return out

layouts = []
for n in COUNTS:
    layouts.append(("grid", n) + grid_layout(n))
    for r in range(R):
        sx, sy = random_sequence(r)
        layouts.append((f"rand{r}", n, sx[:n], sy[:n]))

rows, saved = [], []
for name, n, sx, sy in layouts:
    ix, iy = np.round(sx * 200).astype(int), np.round(sy * 200).astype(int)
    Dc = U201[:, iy, ix]
    rng = np.random.default_rng(7)
    Ds = np.stack([Dc] + [Dc + NOISE * AMP * rng.standard_normal(Dc.shape) for _ in range(NSEED)])
    P = phi(sx, sy)
    for case in ("B1", "B2"):
        for alpha in ALPHAS:
            prof = profiles(Ds, P, case, alpha)
            res = []
            for d in range(Ds.shape[0]):
                k = int(np.argmin(prof[d])); inside = cs[prof[d] - prof[d, k] <= 3.84]
                res.append(dict(c_hat=float(cs[k]), lo=float(inside.min()), hi=float(inside.max())))
            row = dict(layout=name, n=n, case=case, alpha=alpha, clean=res[0], noisy=res[1:])
            rows.append(row)
            if d >= 0 and alpha == ALPHAS[0]:
                saved.append(dict(layout=name, n=n, case=case, alpha=alpha, prof=prof[0].round(3).tolist()))
            nc = [r_["c_hat"] for r_ in res[1:]]
            print(f"{name:6s} n={n:2d} {case} a={alpha:g}: clean c={res[0]['c_hat']:.4f} "
                  f"[{res[0]['lo']:.3f},{res[0]['hi']:.3f}]  noisy {np.mean(nc):.4f}+-{np.std(nc):.4f}  "
                  f"{time.time()-t0:.0f}s", flush=True)
out = dict(cs=cs.tolist(), counts=COUNTS, R=R, nseed=NSEED, alphas=ALPHAS,
           layouts={f"{nm}_{n}": dict(sx=np.asarray(sx).tolist(), sy=np.asarray(sy).tolist())
                    for nm, n, sx, sy in layouts},
           rows=rows, clean_profiles=saved)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "placement_screen.json"), "w"))
print("done", time.time() - t0)
