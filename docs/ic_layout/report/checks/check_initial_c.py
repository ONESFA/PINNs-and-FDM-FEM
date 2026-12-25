# 보고서 3.6절의 점검: 학습하기 전의 신경망에서 식 (4.18)의 파속을 계산한다. PINN 을 학습하지 않는다.
#   식 (4.18): 그 순간의 파동장에 가장 잘 맞는 c^2 = sum(u_tt * lap u) / sum((lap u)^2)
#   새 노트북의 Cell 1 ~ 7 코드를 그대로 실행해 학습 seed 0 ~ 4 의 초기 신경망을 만든다. 저장 폴더는 임시 폴더이다.
#   점은 [0,1]^2 x [0,T] 에서 균등하게 100,000개를 뽑는다. 난수를 바꾸어 두 번 계산해 값이 안정적인지도 본다.
# 실행: python3 checks/check_initial_c.py   (CPU 로 약 20초, torch 필요)
import contextlib
import io
import json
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
print(f"\n실패 {0 if ok else 1}건, {time.time() - T0:.0f}초 (torch {torch.__version__})")
raise SystemExit(0 if ok else 1)
