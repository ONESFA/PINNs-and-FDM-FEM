# 보고서 3.6절과 6.7절의 점검: 학습하기 전의 신경망에서 식 (4.18)의 파속을 계산한다. PINN 을 학습하지 않는다.
#   식 (4.18): 그 순간의 파동장에 가장 잘 맞는 c^2 = sum(u_tt * lap u) / sum((lap u)^2)
#   새 노트북의 Cell 1 ~ 7 코드를 그대로 실행해 학습 seed 0 ~ 4 의 초기 신경망을 만든다. 저장 폴더는 임시 폴더이다.
#   점은 [0,1]^2 x [0,T] 에서 균등하게 100,000개를 뽑는다. 난수를 바꾸어 두 번 계산해 값이 안정적인지도 본다.
#   6.7절: 참 해(고유모드 전개)에 학습 전 신경망의 함수를 상대 크기 0.13, 0.18 로 섞었을 때 (4.18)의 파속이 얼마나 작아지는가.
#   이 오차는 일부러 만든 것이다. 학습이 끝난 신경망의 오차가 아니다.
# 실행: python3 checks/check_initial_c.py   (CPU 로 약 40초, torch 필요)
import contextlib
import io
import json
import math
import os
import re
import tempfile
import time

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.dirname(HERE)
NB = os.path.normpath(os.path.join(REPORT, "..", "..", "..", "notebooks", "PINNS_inverse_ic_layout.ipynb"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import numpy as np  # noqa: E402
import torch  # noqa: E402

cells = {}
for c in json.load(open(NB, encoding="utf-8"))["cells"]:
    if c["cell_type"] == "code":
        s = "".join(c["source"])
        m = re.search(r"# Cell (\d+)\.", s)
        if m:
            cells[int(m.group(1))] = s

ns = {"__name__": "notebook"}
with tempfile.TemporaryDirectory() as tmp:
    c1 = cells[1]
    for a, b in (("USE_DRIVE = True", "USE_DRIVE = False"),
                 ('LOCAL_DIR = "pinn_ic_layout"', f"LOCAL_DIR = {os.path.join(tmp, 'out')!r}")):
        assert c1.count(a) == 1, a
        c1 = c1.replace(a, b)
    c1, n = re.subn(r"(?m)^STAGE = \d\b", "STAGE = 3", c1)      # 3단계의 설정으로 읽는다 (신경망은 단계와 관계없이 같다)
    assert n == 1
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(c1, "<Cell 1>", "exec"), ns)
        for k in range(2, 8):
            exec(compile(cells[k], f"<Cell {k}>", "exec"), ns)
    import matplotlib.pyplot as plt
    plt.close("all")


def best_c(model, gen_seed, n=100_000, chunk=20_000):
    """식 (4.18)의 c. pde_residual 은 u_tt - c^2 lap u 이므로 c = 0 과 c = 1 의 차이가 lap u 이다."""
    g = torch.Generator().manual_seed(gen_seed)
    num = den = 0.0
    for _ in range(n // chunk):
        p = torch.rand(chunk, 3, generator=g)
        x, y, t = p[:, :1], p[:, 1:2], p[:, 2:] * ns["T"]
        utt = ns["pde_residual"](model, x, y, t, 0.0).detach().double()
        lap = utt - ns["pde_residual"](model, x, y, t, 1.0).detach().double()
        num += (utt * lap).sum().item()
        den += (lap ** 2).sum().item()
    return (num / den) ** 0.5


vals, gap = [], 0.0
for seed in range(5):
    model, _ = ns["init_model"](seed, "exp")
    a, b = best_c(model, 1), best_c(model, 2)
    vals.append(a)
    gap = max(gap, abs(a - b))
    print(f"학습 seed {seed}: 학습 전 신경망에 가장 잘 맞는 c = {a:.3f} (다른 점으로 {b:.3f})")
lo, hi = min(vals), max(vals)
print(f"범위 {lo:.3f} ~ {hi:.3f}, 점을 바꾼 차이 최대 {gap:.3f}, 참값 {ns['C_TRUE']}, 시작값 {ns['C_INIT']}")

src = open(os.path.join(REPORT, "src", "03_method.md"), encoding="utf-8").read()
sent = f"학습 seed 0 \\~ 4에서 {lo:.1f} \\~ {hi:.1f}로"
ok = sent in src and gap < 0.01 and hi < ns["C_TRUE"]
print(f"[{'통과' if ok else '실패'}] 본문의 '{sent}' 과 같음, 점을 바꾼 차이 0.01 미만, 모두 참값보다 작음")

M = 30                                              # 참 해의 모드 전개. 가우시안 봉우리의 계수 (check_formulas.py 와 같은 식)
mm, nn = (a.ravel() for a in np.meshgrid(np.arange(1, M + 1), np.arange(1, M + 1), indexing="ij"))
coef = sum(d * 4 * math.pi * ns["SIGMA"] ** 2 * np.exp(-ns["SIGMA"] ** 2 * math.pi ** 2 * (mm ** 2 + nn ** 2) / 2)
           * np.sin(mm * math.pi * xs) * np.sin(nn * math.pi * ys) for xs, ys, d in ns["STONES"])
lam, C = math.pi ** 2 * (mm ** 2 + nn ** 2), ns["C_TRUE"]
g = torch.Generator().manual_seed(3)
P = torch.rand(40_000, 3, generator=g)
q = P.numpy().astype(float)
S = [2 * np.sin(math.pi * np.outer(b[:, 0], mm)) * np.sin(math.pi * np.outer(b[:, 1], nn)) * np.cos(np.outer(b[:, 2], C * np.sqrt(lam))) for b in np.split(q, 4)]
u = np.concatenate([b @ coef for b in S])
Lu = np.concatenate([-(b * lam) @ coef for b in S])
drop = {0.13: [], 0.18: []}
print("\n참 해에 학습 전 신경망의 함수를 섞었을 때 파속의 치우침 [%] (괄호 안은 상관이 없다고 본 식 (6.1))")
for seed in range(5):
    model, _ = ns["init_model"](seed, "exp")
    e, ett, le = [], [], []
    for b in torch.split(P, 10_000):
        x, y, t = b[:, :1], b[:, 1:2], b[:, 2:] * ns["T"]
        e.append(model(x, y, t).detach().double().numpy().ravel())
        ett.append(ns["pde_residual"](model, x, y, t, 0.0).detach().double().numpy().ravel())
        le.append(ett[-1] - ns["pde_residual"](model, x, y, t, 1.0).detach().double().numpy().ravel())
    e, ett, le = map(np.concatenate, (e, ett, le))
    line = f"학습 seed {seed}:"
    for rel in drop:
        k = rel * np.linalg.norm(u) / np.linalg.norm(e)
        c2 = np.dot(C ** 2 * Lu + k * ett, Lu + k * le) / np.sum((Lu + k * le) ** 2)
        psi = np.sum((k * le) ** 2) / (np.sum(Lu ** 2) + np.sum((k * le) ** 2))
        approx = (1 - psi) * C ** 2 + psi * np.dot(ett, le) / np.dot(le, le)
        drop[rel].append(100 * (1 - math.sqrt(c2) / C))
        line += f"  상대 크기 {rel}: {-drop[rel][-1]:+.2f} ({100 * (math.sqrt(approx) / C - 1):+.2f})"
    print(line)
src6 = open(os.path.join(REPORT, "src", "06_stages.md"), encoding="utf-8").read()
a, b = drop[0.13], drop[0.18]
sent6 = f"{max(min(a), 0):.1f} \\~ {max(a):.1f}%와 {max(min(b), 0):.1f} \\~ {max(b):.1f}% 작아진다"
ok6 = sent6 in src6 and min(a + b) > -0.05
print(f"[{'통과' if ok6 else '실패'}] 본문의 '{sent6}' 과 같음, 커지는 경우 없음")
print(f"\n실패 {2 - ok - ok6}건, {time.time() - T0:.0f}초 (torch {torch.__version__})")
raise SystemExit(0 if ok and ok6 else 1)
