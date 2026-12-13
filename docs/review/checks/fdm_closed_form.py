# Closed-form error of the leapfrog FDM for the single-mode problem P1 (report section 5.4, appendix C.1).
# For u0 = sin(pi x) sin(pi y), v0 = 0 and the notebook's first step u^1 = u^0 + (lam^2/2) Lap_h u^0,
# the grid function stays a multiple of the discrete eigenvector: u^n = cos(n*theta) u^0 with
#   cos(theta) = 1 - 4 lam^2 sin^2(pi h / 2),   lam = c dt / h.
# The relative L2 error at t = n dt is therefore |cos(n theta) - cos(omega t)| / |cos(omega t)|, omega = sqrt(2) pi c.
# Settings follow PINNS_v4_adaptive.ipynb (FDM cells): c = 1, T = 3, lam = 0.5, even number of steps.
import math

C, T, LAM = 1.0, 3.0, 0.5
OMEGA = math.sqrt(2.0) * math.pi * C


def steps(nx):
    h = 1.0 / (nx - 1)
    nt = math.ceil(T / (LAM * h / C))
    nt += nt % 2
    dt = T / nt
    return h, nt, dt, C * dt / h


def rel_error(nx, t):
    h, nt, dt, lam = steps(nx)
    theta = math.acos(1.0 - 4.0 * lam ** 2 * math.sin(math.pi * h / 2.0) ** 2)
    n = round(t / dt)
    exact = math.cos(OMEGA * n * dt)
    err = abs(math.cos(n * theta) - exact) / abs(exact)
    # leading-order phase error: |tan(omega t)| * omega t * pi^2 h^2 (1 - 2 lam^2) / 24
    approx = abs(math.tan(OMEGA * n * dt)) * OMEGA * n * dt * math.pi ** 2 * h ** 2 * (1.0 - 2.0 * lam ** 2) / 24.0
    return h, nt, lam, err, approx


if __name__ == "__main__":
    print("t = T = 3, lambda = 0.5 (notebook table: 6.525e-03, 1.634e-03, 4.088e-04, 1.022e-04)")
    for nx in (21, 41, 81, 161):
        h, nt, lam, err, approx = rel_error(nx, T)
        print(f"  nx={nx:4d} h={h:.5f} nt={nt:4d} lam={lam:.4f}: closed form {err:.4e}, "
              f"leading order {approx:.4e} (ratio {approx / err:.4f})")
    print("nx = 101 (notebook table: 5.5e-05 at t = 1.5, 2.6e-04 at t = 3)")
    for t in (1.5, 3.0):
        h, nt, lam, err, approx = rel_error(101, t)
        print(f"  t={t:3.1f}: closed form {err:.4e}, leading order {approx:.4e} (ratio {approx / err:.4f})")
