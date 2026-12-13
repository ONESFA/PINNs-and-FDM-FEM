# Grid-convergence check of the narrow-pulse FDM reference (PINNS_v5_pulse.ipynb settings).
# Same leapfrog scheme and first step as fdm_wave_general in the notebook; only the storage is
# subsampled (stride) so that fine grids fit in memory.
import math, time, json, sys, os
import numpy as np

T, C, SIGMA, CFL, NSAVE = 0.6, 1.0, 0.05, 0.5, 61
STONES = [(0.30, 0.35, 1.00), (0.68, 0.30, 0.70), (0.55, 0.72, 0.85)]

def u0_stones(x, y):
    u = 0.0 * x
    for xs, ys, a in STONES:
        u = u + a * np.exp(-((x - xs) ** 2 + (y - ys) ** 2) / (2 * SIGMA ** 2))
    return u

def fdm(nx, stride, T_end=T, c=C, cfl=CFL, n_save=NSAVE, u0_fn=u0_stones):
    h = 1.0 / (nx - 1)
    m = n_save - 1
    nt = math.ceil(T_end / (cfl * h / c))
    nt = m * math.ceil(nt / m)
    dt = T_end / nt
    lam2 = (c * dt / h) ** 2
    assert 2 * lam2 <= 1.0 + 1e-12
    every = nt // m
    xs = np.linspace(0.0, 1.0, nx)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    def lap(u):
        return u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4.0 * u[1:-1, 1:-1]
    t0 = time.time()
    ns = (nx - 1) // stride + 1
    U = np.zeros((n_save, ns, ns))
    u_prev = u0_fn(X, Y)
    u_prev[0, :] = u_prev[-1, :] = u_prev[:, 0] = u_prev[:, -1] = 0.0
    u_curr = np.zeros_like(u_prev)
    u_curr[1:-1, 1:-1] = u_prev[1:-1, 1:-1] + 0.5 * lam2 * lap(u_prev)
    U[0] = u_prev[::stride, ::stride]
    if every == 1:
        U[1] = u_curr[::stride, ::stride]
    u_next = np.zeros_like(u_prev)
    for n in range(1, nt):
        u_next[1:-1, 1:-1] = 2.0 * u_curr[1:-1, 1:-1] - u_prev[1:-1, 1:-1] + lam2 * lap(u_curr)
        u_prev, u_curr, u_next = u_curr, u_next, u_prev
        if (n + 1) % every == 0:
            U[(n + 1) // every] = u_curr[::stride, ::stride]
    return U, dict(nx=nx, nt=nt, dt=dt, cfl=math.sqrt(lam2), time=time.time() - t0)

grids = [101, 201, 401, 801, 1601]
res = {}
for nx in grids:
    stride = (nx - 1) // 100          # store on the common 101 x 101 grid
    U, info = fdm(nx, stride)
    res[nx] = U
    print(f"nx={nx:5d} nt={info['nt']:5d} cfl={info['cfl']:.3f} time={info['time']:.2f}s", flush=True)

def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)

out = {"grids": grids, "succ": [], "vs_finest": {}, "per_time": {}}
print("\nSuccessive differences on the common 101x101 points, all 61 stored times (stacked):")
prev = None
for a, b in zip(grids[:-1], grids[1:]):
    d = rel(res[a], res[b])
    ratio = None if prev is None else prev / d
    out["succ"].append(dict(coarse=a, fine=b, d=d, ratio=ratio))
    print(f"  d({a},{b}) = {d:.3e}" + ("" if ratio is None else f"   ratio = {ratio:.2f}  (order {math.log2(ratio):.2f})"))
    prev = d

# Richardson-extrapolated solution from the two finest grids (second order): U_R = (4 U_1601 - U_801) / 3
UR = (4 * res[1601] - res[801]) / 3
print("\nEstimated error of each grid against the Richardson extrapolation (4 U_1601 - U_801)/3:")
for nx in grids:
    e = rel(res[nx], UR)
    out["vs_finest"][nx] = e
    print(f"  nx={nx:5d}: {e:.3e}")
print("\nThe notebook's quantities, recomputed here:")
e101_vs401 = rel(res[101], res[401]); d201_401 = rel(res[201], res[401])
print(f"  ||U_201 - U_401|| / ||U_401|| = {d201_401:.3e}   (notebook: 2.84e-03, compared on 201-grid points)")
print(f"  ||U_101 - U_401|| / ||U_401|| = {e101_vs401:.3e}   (notebook: 1.42e-02)")
out["e101_vs401"] = e101_vs401; out["d201_401_on101"] = d201_401

# per-time relative difference of the 401 reference against the extrapolated solution
pt = [rel(res[401][k], UR[k]) for k in range(NSAVE)]
out["per_time_401"] = pt
print(f"\nPer-time error of U_401 vs extrapolation: min {min(pt):.2e}, median {np.median(pt):.2e}, max {max(pt):.2e} (at t = {np.argmax(pt) * T / (NSAVE - 1):.2f})")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "conv_pulse.json")
json.dump(out, open(OUT, "w"), indent=1, default=float)
