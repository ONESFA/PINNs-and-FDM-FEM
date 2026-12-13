# 1단계 제안용: 센서 배치 4가지 유형(Uniform, Random, Clustered, Boundary-focused)의 예시와 배치 지표.
# PINN 학습이나 역문제 계산은 하지 않는다. 배치 정의가 의도대로 나오는지 눈으로 확인하기 위한 그림이다.
#
# 공통 규칙 (제안)
#   - 센서 좌표는 0.01 간격 격자점 (기존 노트북 make_observations 와 같다: 201 격자와 101 격자 모두의 격자점)
#   - 허용 영역은 [0.1, 0.9]^2 (기존 격자 배치의 범위). 네 유형 모두 같은 허용 영역 안에서 분포만 다르다
#   - 같은 배치 안에서 좌표는 서로 다르다 (중복 없음)
# 실행: python layout_preview.py  ->  ../figures/layout_types_preview.png, layout_preview_metrics.txt
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
LO, HI = 10, 90                       # 허용 영역 [0.10, 0.90] 을 0.01 단위 정수 격자로
STONES = [(0.30, 0.35, 1.00), (0.68, 0.30, 0.70), (0.55, 0.72, 0.85)]   # 기존 노트북 STONES_FIXED
GRID_SHAPE = {4: (2, 2), 8: (4, 2), 12: (4, 3), 16: (4, 4), 24: (6, 4), 36: (6, 6)}
CLUSTER_R = 15                        # Clustered: 반지름 0.15 원판
BAND = 5                              # Boundary-focused: 허용 영역 가장자리에서 0.05 폭 띠 (벽까지 거리 0.10 ~ 0.15)


def lattice_points():
    i = np.arange(LO, HI + 1)
    IX, IY = np.meshgrid(i, i, indexing="xy")
    return IX.ravel(), IY.ravel()


def layout_random(n, rng):
    ix, iy = lattice_points()
    k = rng.choice(ix.size, n, replace=False)
    return ix[k], iy[k]


def layout_uniform(n, rng):
    """흔든 격자 (jittered grid): 허용 영역을 kx x ky 칸으로 나누고 칸마다 1개.
    칸 중심에서 칸 폭의 +-1/4 안에서 무작위로 흔든다. 직사각형 격자(8, 12, 24개)는 방향을 무작위로 고른다."""
    kx, ky = GRID_SHAPE[n]
    if kx != ky and rng.random() < 0.5:
        kx, ky = ky, kx
    wx, wy = (HI - LO) / kx, (HI - LO) / ky
    cx = LO + (np.arange(kx) + 0.5) * wx
    cy = LO + (np.arange(ky) + 0.5) * wy
    CX, CY = np.meshgrid(cx, cy, indexing="xy")
    x = CX.ravel() + rng.uniform(-wx / 4, wx / 4, n)
    y = CY.ravel() + rng.uniform(-wy / 4, wy / 4, n)
    return np.round(x).astype(int), np.round(y).astype(int)


def layout_clustered(n, rng):
    """중심이 무작위인 반지름 0.15 원판 안에 n개 (원판이 허용 영역 안에 들어가도록 중심을 [0.25, 0.75]^2 에서 뽑음)."""
    c = rng.integers(LO + CLUSTER_R, HI - CLUSTER_R + 1, size=2)
    ix, iy = lattice_points()
    inside = (ix - c[0]) ** 2 + (iy - c[1]) ** 2 <= CLUSTER_R ** 2
    k = rng.choice(np.flatnonzero(inside), n, replace=False)
    return ix[k], iy[k]


def layout_boundary(n, rng):
    """허용 영역의 바깥 띠 (벽까지 거리 0.10 ~ 0.15) 를 따라 고르게 n개.
    띠의 가운데 선(벽까지 0.125 인 정사각형 둘레)을 n 등분하고, 시작점을 무작위로 돌린 뒤
    둘레 방향으로 간격의 +-1/4, 띠를 가로지르는 방향으로 +-0.025 흔든다.
    (띠 안에서 완전 무작위로 뽑으면 한쪽 변에 몰리는 배치가 섞여, '경계 근처' 효과와 '몰림' 효과가 구분되지 않는다)"""
    a, b = LO + BAND / 2, HI - BAND / 2              # 가운데 선 정사각형의 두 꼭짓점 좌표
    side = b - a
    s = 4 * side / n
    u = (rng.uniform(0, s) + s * np.arange(n) + rng.uniform(-s / 4, s / 4, n)) % (4 * side)
    w = rng.uniform(-BAND / 2, BAND / 2, n)           # 띠를 가로지르는 방향 (+: 안쪽)
    k, t = (u // side).astype(int), u % side
    x = np.select([k == 0, k == 1, k == 2, k == 3], [a + t, b - w, b - t, a + w])
    y = np.select([k == 0, k == 1, k == 2, k == 3], [a + w, a + t, b - w, b - t])
    return np.clip(np.round(x).astype(int), LO, HI), np.clip(np.round(y).astype(int), LO, HI)


MAKERS = {"Uniform": layout_uniform, "Random": layout_random, "Clustered": layout_clustered, "Boundary": layout_boundary}

# --- 배치 지표 (영역 [0,1]^2 기준) ---
G = np.linspace(0.0, 1.0, 201)
GX, GY = np.meshgrid(G, G, indexing="xy")
GP = np.stack([GX.ravel(), GY.ravel()], 1)


def metrics(sx, sy):
    P = np.stack([sx, sy], 1)
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    iu = np.triu_indices(len(sx), 1)
    np.fill_diagonal(D, np.inf)
    nn = D.min(1)
    dg = np.sqrt(((GP[:, None, :] - P[None, :, :]) ** 2).sum(-1))       # 격자점 -> 센서 거리
    owner = dg.argmin(1)
    area = np.bincount(owner, minlength=len(sx)) / GP.shape[0]          # 보로노이 영역 넓이 (격자 근사)
    return dict(nn_mean=nn.mean(), pair_mean=D[iu].mean(), pos_var=sx.var() + sy.var(),
                fill_dist=dg.min(1).max(), voronoi_cv=area.std() / area.mean())


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    counts = (12, 36)
    n_examples = 2
    fig, axes = plt.subplots(4, len(counts) * n_examples, figsize=(4.0 * len(counts) * n_examples, 16.5))
    lines = ["type       n  ex | nn_mean pair_mean pos_var fill_dist voronoi_cv"]
    for r, (name, mk) in enumerate(MAKERS.items()):
        for j, n in enumerate(counts):
            for e in range(n_examples):
                ix, iy = mk(n, rng)
                assert len(set(zip(ix.tolist(), iy.tolist()))) == n, "duplicate sensor"
                assert ix.min() >= LO and ix.max() <= HI and iy.min() >= LO and iy.max() <= HI
                sx, sy = ix / 100.0, iy / 100.0
                m = metrics(sx, sy)
                lines.append(f"{name:9s} {n:3d} {e:2d} | {m['nn_mean']:.3f}   {m['pair_mean']:.3f}     "
                             f"{m['pos_var']:.3f}   {m['fill_dist']:.3f}     {m['voronoi_cv']:.2f}")
                ax = axes[r, j * n_examples + e]
                ax.add_patch(plt.Rectangle((0.1, 0.1), 0.8, 0.8, fill=False, ls="--", lw=0.8, color="gray"))
                ax.scatter([s[0] for s in STONES], [s[1] for s in STONES], s=[300 * s[2] for s in STONES],
                           facecolors="none", edgecolors="tab:green", lw=1.5)
                ax.scatter(sx, sy, s=22, c="k", marker="^")
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_aspect("equal")
                ax.set_xticks([0, 0.5, 1])
                ax.set_yticks([0, 0.5, 1])
                ax.set_title(f"{name}, N={n} (ex {e + 1})\nfill {m['fill_dist']:.2f}, Voronoi CV {m['voronoi_cv']:.2f}",
                             fontsize=10)
    fig.suptitle("Proposed sensor layout types (examples only, no PINN run). "
                 "Dashed: allowed region [0.1, 0.9]^2, green circles: stones", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    out = os.path.join(HERE, "..", "figures", "layout_types_preview.png")
    fig.savefig(out, dpi=110)
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(HERE, "layout_preview_metrics.txt"), "w") as f:
        f.write(txt + "\n")
    print("saved", os.path.normpath(out))
