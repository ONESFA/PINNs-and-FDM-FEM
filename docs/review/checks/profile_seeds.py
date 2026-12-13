# Identifiability pilot for the pond problem (report appendix C.4): profile of the data misfit over c,
# with the initial condition eliminated by ridge least squares in a sine-mode model, repeated over noise draws.
# Rows of the design are a (time x sensor) tensor product, so A^T A = (C^T C) o (P^T P) (Hadamard product)
# and A^T d = colsum(C o (D P)). The penalized minimum is then  d^T d - b^T a  with (A^T A + alpha I) a = b.
import math, sys, json, time, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pond import fdm

C_TRUE, T, NOBS, M = 0.8, 1.0, 101, 20
NOISE, AMP = 0.01, 1.0
ts = np.linspace(0.0, T, NOBS)
U201, _ = fdm(201, C_TRUE)
m = np.arange(1, M + 1)
MM, NN = np.meshgrid(m, m, indexing="ij"); MM, NN = MM.ravel(), NN.ravel()
W = math.pi * np.sqrt(MM ** 2 + NN ** 2)
K = W.size

def phi(x, y):
    return 2.0 * np.sin(np.pi * np.outer(x, MM)) * np.sin(np.pi * np.outer(y, NN))

def layout(n_side):
    s1 = np.round(np.linspace(0.1, 0.9, n_side) * 100) / 100
    SX, SY = np.meshgrid(s1, s1, indexing="xy")
    return SX.ravel(), SY.ravel()

def profile(D, P, case, cs, alpha):
    sig2 = (NOISE * AMP) ** 2
    G, DP, dd = P.T @ P, D @ P, float(np.sum(D * D))
    out = np.empty(len(cs))
    for i, c in enumerate(cs):
        Ct = np.cos(c * np.outer(ts, W))
        if case == "B1":
            H = (Ct.T @ Ct) * G
            b = np.sum(Ct * DP, axis=0)
        else:
            St = np.sin(c * np.outer(ts, W))
            H = np.block([[(Ct.T @ Ct) * G, (Ct.T @ St) * G], [(St.T @ Ct) * G, (St.T @ St) * G]])
            b = np.concatenate([np.sum(Ct * DP, axis=0), np.sum(St * DP, axis=0)])
        H[np.diag_indices_from(H)] += alpha
        a = np.linalg.solve(H, b)
        out[i] = (dd - b @ a) / sig2
    return out

cs = np.round(np.arange(0.30, 2.0001, 0.01), 4)
cs = np.unique(np.concatenate([cs, np.round(np.arange(0.70, 0.9001, 0.0025), 4)]))
i_true = int(np.argmin(abs(cs - C_TRUE)))
layouts = {}
for n_side in (2, 3, 4, 6):
    sx, sy = layout(n_side)
    ix, iy = np.round(sx * 200).astype(int), np.round(sy * 200).astype(int)
    layouts[n_side] = (U201[:, iy, ix], phi(sx, sy))

rows, t0 = [], time.time()
for seed in [None] + list(range(10)):          # None = noise-free data (model-mismatch floor only)
    rng = np.random.default_rng(seed if seed is not None else 0)
    for n_side in (2, 3, 4, 6):
        Dc, P = layouts[n_side]
        D = Dc + (NOISE * AMP * rng.standard_normal(Dc.size).reshape(Dc.shape) if seed is not None else 0.0)
        for case in ("B1", "B2"):
            for alpha in (1e-4, 1e-2):
                prof = profile(D, P, case, cs, alpha)
                k = int(np.argmin(prof)); inside = cs[prof - prof[k] <= 3.84]
                rows.append(dict(seed=seed, sensors=n_side ** 2, case=case, alpha=alpha, c_hat=float(cs[k]),
                                 lo=float(inside.min()), hi=float(inside.max()), Pmin=float(prof[k]),
                                 dP_true=float(prof[i_true] - prof[k]), N=int(D.size)))
                r = rows[-1]
                print(f"seed {str(seed):>4} sensors {r['sensors']:2d} {case} alpha={alpha:g}: c_hat={r['c_hat']:.4f} "
                      f"set [{r['lo']:.4f},{r['hi']:.4f}] Pmin={r['Pmin']:.1f} dP(c_true)={r['dP_true']:.2f} {time.time()-t0:.0f}s", flush=True)
json.dump(dict(cs=cs.tolist(), rows=rows), open(os.path.join(HERE, "profile_seeds.json"), "w"))
print("done", time.time() - t0)
