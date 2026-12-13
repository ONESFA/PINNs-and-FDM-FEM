# Checks for the pond inverse problem (PINNS_inverse_pond.ipynb settings), deterministic FDM only.
# (a) accuracy of the 201-grid "truth" (successive differences 201/401/801 on the 101-grid points, 101 obs times)
# (b) FDM-A c-search on noise-free 36-sensor data generated on different grids (101 = inverse crime, 201 = notebook)
import math, time
import numpy as np

T, C_TRUE, SIGMA, CFL, NOBS = 1.0, 0.8, 0.06, 0.5, 101
STONES = [(0.30, 0.35, 1.00), (0.68, 0.30, 0.70), (0.55, 0.72, 0.85)]
FDM_INV_NX, C_SEARCH, N_SCAN, GOLDEN_TOL = 101, (0.3, 2.0), 12, 1e-3

def u0_stones(x, y):
    u = 0.0 * x
    for xs, ys, a in STONES:
        u = u + a * np.exp(-((x - xs) ** 2 + (y - ys) ** 2) / (2 * SIGMA ** 2))
    return u

def fdm(nx, c, stride=1, T_end=T, cfl=CFL, n_obs=NOBS, u0_fn=u0_stones):
    h = 1.0 / (nx - 1)
    m = n_obs - 1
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
    ns = (nx - 1) // stride + 1
    U = np.zeros((n_obs, ns, ns))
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
    return U, nt

def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)

def main():
    # (a) truth accuracy, stored on the common 101 x 101 grid
    t0 = time.time()
    U = {nx: fdm(nx, C_TRUE, stride=(nx - 1) // 100)[0] for nx in (101, 201, 401, 801)}
    print(f"(a) pond forward solves done in {time.time() - t0:.1f}s")
    for a, b in ((101, 201), (201, 401), (401, 801)):
        print(f"  d({a},{b}) = {rel(U[a], U[b]):.3e}")
    UR = (4 * U[801] - U[401]) / 3
    for nx in (101, 201, 401, 801):
        print(f"  nx={nx}: error vs Richardson (4U_801 - U_401)/3 = {rel(U[nx], UR):.3e}")

    # (b) FDM-A search with noise-free data from different grids (36 sensors on 0.1..0.9, aligned to 0.01)
    s1 = np.round(np.linspace(0.1, 0.9, 6) * (FDM_INV_NX - 1)) / (FDM_INV_NX - 1)
    SX, SY = np.meshgrid(s1, s1, indexing="xy")
    iy = np.round(SY.ravel() * 100).astype(int); ix = np.round(SX.ravel() * 100).astype(int)

    def search(d_obs):
        evals = []
        def misfit(cv):
            Uc, _ = fdm(FDM_INV_NX, cv)
            J = float(np.mean((Uc[:, iy, ix] - d_obs) ** 2)); evals.append((cv, J)); return J
        scan = np.linspace(*C_SEARCH, N_SCAN); Js = [misfit(cv) for cv in scan]; k = int(np.argmin(Js))
        lo, hi = scan[max(k - 1, 0)], scan[min(k + 1, N_SCAN - 1)]
        g = (math.sqrt(5) - 1) / 2
        a, b = lo + (1 - g) * (hi - lo), lo + g * (hi - lo); Ja, Jb = misfit(a), misfit(b)
        while hi - lo > GOLDEN_TOL:
            if Ja < Jb:
                hi, b, Jb = b, a, Ja; a = lo + (1 - g) * (hi - lo); Ja = misfit(a)
            else:
                lo, a, Ja = a, b, Jb; b = lo + g * (hi - lo); Jb = misfit(b)
        return 0.5 * (lo + hi), len(evals)

    print("(b) FDM-A c search (101 grid) on noise-free 36-sensor data generated on grid:")
    out = {}
    for nx in (101, 201, 401, 801):
        d = U[nx][:, iy, ix]
        c_hat, n = search(d)
        out[nx] = c_hat
        print(f"  data nx={nx}: c = {c_hat:.4f}  error {abs(c_hat - C_TRUE) / C_TRUE:.3%}  ({n} solves)")


if __name__ == "__main__":
    main()
