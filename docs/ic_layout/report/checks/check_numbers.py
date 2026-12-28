"""연구보고서의 표와 본문에 적힌 수치를 원자료와 대조한다. PINN 은 학습하지 않는다.

원자료: 2, 3단계 결과 CSV, 두 단계의 Colab 노트북(git 커밋 3291be2, 1b5a06a)의 출력, 기존 노트북의 저장된 출력,
        4단계 결과 CSV, 4단계 전 점검 CSV, 4단계 배치 수학 지표 CSV. 표는 src/*.md 에서 읽어 칸마다 비교한다.
허용 오차: 본문에 적힌 자릿수로 반올림했을 때 같아야 한다 (끝자리의 절반 + 부동소수점 여유).
실행: python3 check_numbers.py  (저장소 안에서, 1분 이내). 표준 출력을 check_numbers_out.txt 로 저장해 두었다.
"""
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
IC = os.path.normpath(os.path.join(HERE, "..", ".."))
ROOT = os.path.normpath(os.path.join(IC, "..", ".."))
SRC = "\n".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob(os.path.join(HERE, "..", "src", "0*.md"))))
FLAT = re.sub(r"\s+", " ", SRC)
n_ok = n_bad = 0


def report(name, bad, total):
    global n_ok, n_bad
    n_ok += total - len(bad)
    n_bad += len(bad)
    print(f"[{'통과' if not bad else '실패'}] {name}: {total - len(bad)}/{total}" + ("" if not bad else " | " + "; ".join(bad)))


def same(text, value):
    """본문 숫자 text 가 value 를 그 자릿수로 반올림한 값인가."""
    t = text.replace("−", "-").replace(",", "").replace("+", "").strip()
    m = re.fullmatch(r"\$?(-?[\d.]+)(?:\\times10\^\{(-?\d+)\})?\$?", t)
    if not m:
        return False
    mant, ex = m.group(1), int(m.group(2) or 0)
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return abs(float(mant) * 10.0 ** ex - value) <= 0.5 * 10.0 ** (ex - dec) * (1 + 1e-6) + 1e-12


def table(label):
    """': 표 n.m' 제목 바로 위의 표를 칸의 목록으로."""
    head = SRC[:SRC.index(f": 표 {label} ")].rstrip().split("\n")
    rows = []
    for line in reversed(head):
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    rows.reverse()
    return rows[0], rows[2:]


def compare(name, pairs):
    report(name, [f"{k}: 본문 {t}, 원자료 {v:.6g}" for k, t, v in pairs if not same(t, v)], len(pairs))


def said(name, items):
    """본문에 그 문장이 있고(items 의 첫째), 그 안의 숫자가 원자료와 같은가. (문장, [(숫자, 값), ...])"""
    bad, total = [], 0
    for sent, vals in items:
        total += 1 + len(vals)
        if sent not in FLAT:
            bad.append(f"본문에 없음: {sent[:50]}")
        bad += [f"{t} != {v:.6g}" for t, v in vals if not same(t, v)]
        bad += [f"{t} 가 문장에 없음" for t, _ in vals if t not in sent]
    report(name, bad, total)


def nb_out(ref, path):
    raw = subprocess.run(["git", "-C", ROOT, "show", f"{ref}:{path}"], capture_output=True, text=True, check=True).stdout if ref else open(os.path.join(ROOT, path), encoding="utf-8").read()
    return ["".join("".join(o.get("text", [])) for o in c.get("outputs", []) if o.get("output_type") == "stream") for c in json.loads(raw)["cells"] if c["cell_type"] == "code"], raw


s2 = pd.read_csv(os.path.join(IC, "results", "stage2_runs_8d941f680f.csv")).set_index("run_label")
s3 = pd.read_csv(os.path.join(IC, "results", "stage3_runs_8d941f680f.csv"))
s2.index = [i.split()[0] for i in s2.index]
exp = {m: s3[(s3.c_param == "exp") & (s3.model == m)].sort_values("training_seed").reset_index(drop=True) for m in "AB"}

print("--- 실행 수와 상태")
said("실행 횟수와 시간", [
    ("Tesla T4에서 9회를 실행했다. 모두 30.8분이 걸렸다", [("9", len(s2)), ("30.8", s2.wall_time.sum() / 60)]),
    ("학습 길이(짧은 학습 7회, 전체 학습 2회)", [("7", (s2.budget == "short").sum()), ("2", (s2.budget == "full").sum())]),
    ("30회를 실행했다. Tesla T4에서 세 세션에 나누어 모두 4.74시간, 한 번에 평균 9.5분이 걸렸다",
     [("30", len(s3)), ("4.74", s3.wall_time.sum() / 3600), ("9.5", s3.wall_time.mean() / 60)]),
])
bad = []
for d, nm in ((s2, "2단계"), (s3, "3단계")):
    if set(d.convergence_status) != {"ok"} or (d.c_raw <= 0).any() or (d.sign_flips != 0).any() or (d.BC_loss != 0).any():
        bad.append(nm)
if s3["flags"].notna().any() or sorted(s2.index[s2["flags"].notna()]) != [f"S2-0{i}" for i in range(1, 8)]:
    bad.append("표시")
if set(s2["flags"].dropna()) != {"c_not_settled"} or not np.isfinite(s2[["train_total_last", "train_pde_last", "train_data_last"]].to_numpy()).all():
    bad.append("2단계 표시의 종류 또는 손실")
report("상태(모두 ok), 부호, 경계 오차 0, 표시 (2단계 짧은 학습 7회에만)", bad, 4)
drop = [c for c in s2.columns if "time" in c or c in ("experiment_id", "stage")]
a, b = s2.loc["S2-04"].drop(drop), s2.loc["S2-05"].drop(drop)
diff = [c for c in a.index if not (a[c] == b[c] or (pd.isna(a[c]) and pd.isna(b[c])))]
report("S2-04 와 S2-05 는 시간을 뺀 모든 열이 같다", diff, len(a))

print("--- 표 6.2 (2단계)")
_, rows = table("6.2")
pairs = []
for r in rows:
    q = s2.loc[r[0]]
    pairs += [(r[0] + " c", r[2], q.c_raw), (r[0] + " E_c", r[3], q.E_c), (r[0] + " E_u", r[4], q.relative_L2_error),
              (r[0] + " E_u0", r[5], q.initial_displacement_error), (r[0] + " E_v", r[6], q.initial_velocity_error),
              (r[0] + " 시간", r[8], q.wall_time)]
    if r[7]:
        pairs.append((r[0] + " 손실비", r[7], q.data_misfit_ratio))
    elif not pd.isna(q.data_misfit_ratio):
        pairs.append((r[0] + " 손실비(빈칸)", "0", q.data_misfit_ratio))
compare("표 6.2의 칸", pairs)
bud = {"짧은": "short", "전체": "full"}
par = {"지수": "exp", "raw": "raw", "softplus": "softplus"}
mod = {"기존 경우 B": "B", "기존 경우 A": "A_u0", "Model A": "A", "Model B": "B"}
bad = []
for r in rows:
    m_, b_, c_ = re.sub(r" \(S2.*", "", r[1]).split(", ")
    if (mod[m_], bud[b_], par[c_]) != (s2.loc[r[0]].model, s2.loc[r[0]].budget, s2.loc[r[0]].c_param):
        bad.append(r[0])
report("표 6.2의 모델, 학습 길이, 매개변수화", bad, len(rows))
said("6.2절의 문장", [
    ("짧은 학습에서는 $E_{c}$의 차이가 0.15%p였고, 전체 학습에서는 2.46%p였다",
     [("0.15", s2.E_c["S2-04"] - s2.E_c["S2-03"]), ("2.46", s2.E_c["S2-09"] - s2.E_c["S2-08"])]),
    ("전체 학습의 오차는 0.27%와 2.74%로 줄었다", [("0.27", s2.E_c["S2-08"]), ("2.74", s2.E_c["S2-09"])]),
    ("기존 값 20.73%와 4.19%가 그대로 나왔다", [("20.73", s2.E_c["S2-01"]), ("4.19", s2.E_c["S2-02"])]),
])

print("--- 표 6.3, 6.4 (3단계)")
_, rows = table("6.3")
pairs = []
for r in rows:
    i = int(r[0])
    for col, cell in zip(("c_raw", "E_c", "relative_L2_error", "initial_displacement_error", "initial_velocity_error"), r[1:]):
        for m, t in zip("AB", cell.split(" / ")):
            pairs.append((f"seed {i} {m} {col}", t, exp[m][col][i]))
compare("표 6.3의 칸", pairs)
_, rows = table("6.4")
tq = stats.t.ppf(0.975, 4) / math.sqrt(5)
pairs, wins = [], []
for r, col in zip(rows, ("E_c", "relative_L2_error", "initial_displacement_error", "initial_velocity_error")):
    A, B = exp["A"][col], exp["B"][col]
    D = A - B
    ma, sa = re.fullmatch(r"([\d.]+) \(([\d.]+)\)", r[1]).groups()
    mb, sb = re.fullmatch(r"([\d.]+) \(([\d.]+)\)", r[2]).groups()
    d, lo, hi = re.fullmatch(r"(−[\d.]+) \[(−[\d.]+), (−[\d.]+)\]", r[3]).groups()
    pairs += [(col + " A 평균", ma, A.mean()), (col + " A 표준편차", sa, A.std()), (col + " B 평균", mb, B.mean()), (col + " B 표준편차", sb, B.std()),
              (col + " 차이", d, D.mean()), (col + " 하한", lo, D.mean() - tq * D.std()), (col + " 상한", hi, D.mean() + tq * D.std())]
    if r[4] != f"{int((D < 0).sum())} / 5":
        wins.append(col)
compare("표 6.4의 칸", pairs)
report("표 6.4의 A가 작은 seed 수", wins, len(rows))
D = exp["A"].E_c - exp["B"].E_c
LD = np.log10(exp["B"].E_c) - np.log10(exp["A"].E_c)
by = {(p, m): s3[(s3.c_param == p) & (s3.model == m)].sort_values("training_seed").E_c.to_numpy() for p in ("exp", "raw", "softplus") for m in "AB"}
full = s3.copy()
said("6.3절의 문장", [
    ("평균 차이는 2.70%p이고, 이는 짝 차이의 표준편차 0.253%p의 10.7배이다", [("2.70", -D.mean()), ("0.253", D.std()), ("10.7", -D.mean() / D.std())]),
    ("Model B의 $E_{c}$가 Model A의 8.4배이다(기하평균, 95% 신뢰구간 6.2 \\~ 11.3배)",
     [("8.4", 10 ** LD.mean()), ("6.2", 10 ** (LD.mean() - tq * LD.std())), ("11.3", 10 ** (LD.mean() + tq * LD.std()))]),
    ("윌콕슨 검정의 $p$값은 0.0625이다", [("0.0625", stats.wilcoxon(D).pvalue)]),
    ("두 모델의 $L_{d}/\\sigma^{2}$은 0.90 \\~ 0.97로 모두 잡음 수준이었다",
     [("0.90", min(e.data_misfit_ratio.min() for e in exp.values())), ("0.97", max(e.data_misfit_ratio.max() for e in exp.values()))]),
    ("softplus에서 Model A 0.008%p, Model B 0.049%p였다",
     [("0.008", np.mean(by["softplus", "A"] - by["exp", "A"])), ("0.049", np.mean(by["softplus", "B"] - by["exp", "B"]))]),
    ("$c$의 변화폭은 0.0004 \\~ 0.0010으로 기준 0.005보다 작다", [("0.0004", full.c_drift_last10.min()), ("0.0010", full.c_drift_last10.max())]),
])
print(f"       raw - exp 의 평균 차이: A {np.mean(by['raw', 'A'] - by['exp', 'A']):+.4f}%p, B {np.mean(by['raw', 'B'] - by['exp', 'B']):+.4f}%p (본문 '0.001%p 안팎')")
print(f"       모든 실행에서 c > 0.8: {bool((s3.c_raw > 0.8).all())}, 학습 중 최솟값 {s3.c_min_during.min():.4f}")
report("다섯 seed 모두에서 두 모델이 c 를 크게 추정", [] if all((e.c_raw > 0.8).all() for e in exp.values()) else ["c <= 0.8 있음"], 1)

print("--- 표 6.6 (학습 길이)")
z0 = math.log(1.3)
_, rows = table("6.6")
runs = ["S2-03", "S2-08", "S2-04", "S2-09"]
out2, _ = nb_out("3291be2", "notebooks/PINNS_inverse_ic_layout.ipynb")
out3, raw3 = nb_out("1b5a06a", "notebooks/PINNS_inverse_ic_layout.ipynb")
LOG = {}
for text in out2 + out3:
    for part in re.split(r"\n===== ", "\n" + text)[1:]:
        key = re.search(r"\| (grid16_\S+) =====", part)
        if not key:
            continue
        name = part.split()[0] + ":" + key.group(1)
        LOG[name] = {int(m[0]): (float(m[1]), float(m[2]), float(m[3])) for m in
                     re.findall(r"Adam\s+(\d+)/\d+ \| Total ([\d.e+-]+) \| PDE [\d.e+-]+ \| Data ([\d.e+-]+) \| v0 [\d.e+-]+ \| c ([+-][\d.]+)", part)}
log2 = {k.split(":")[0]: v for k, v in LOG.items() if k.startswith("S2")}
want = {"$\\hat{c}$": [s2.c_raw[r] for r in runs], "$E_{c}$ (%)": [s2.E_c[r] for r in runs],
        "$\\zeta$가 움직인 거리 (필요한 거리 0.49)": [z0 - math.log(s2.c_raw[r]) for r in runs],
        "Adam이 끝날 때 $L_{d}/\\sigma^{2}$": [log2[r][max(log2[r])][1] / 1e-4 for r in runs],
        "L-BFGS가 끝날 때 $L_{d}/\\sigma^{2}$": [s2.data_misfit_ratio[r] for r in runs], "시간 (초)": [s2.wall_time[r] for r in runs]}
pairs = [(f"{r[0][:20]} {n}", t, v) for r in rows for n, t, v in zip(runs, r[1:], want[r[0]])]
compare("표 6.6의 칸", pairs)
said("6.4절 (6) ~ (8)의 문장", [
    ("짧은 학습의 $c$는 0.9663(Model A)과 0.9675(Model B)였고 전체 학습의 $c$는 0.8074와 0.8487이었다",
     [("0.9663", log2["S2-03"][2999][2]), ("0.9675", log2["S2-04"][2999][2]), ("0.8074", log2["S2-08"][4000][2]), ("0.8487", log2["S2-09"][4000][2])]),
    ("Adam이 끝나는 순간의 센서 손실은 잡음 분산의 약 20배였다", []),
    ("한 번에 걸리는 시간이 약 5.3배로 늘더라도", [("5.3", (s2.wall_time["S2-08"] + s2.wall_time["S2-09"]) / (s2.wall_time["S2-03"] + s2.wall_time["S2-04"]))]),
])
GAM = {n: (1e-5 / 1e-3) ** (1 / n) for n in (3000, 15000)}                   # 학습률이 한 걸음에 줄어드는 비율
said("3.6절: 파속을 고정하는 구간과 푼 뒤의 움직임", [
    ("고정한 동안 센서 자료 손실은 $1.7\\times10^{-2}$에서 Model A는 $3.3\\times10^{-3}$, Model B는 $3.1\\times10^{-3}$으로 줄었다",
     [("1.7\\times10^{-2}", log2["S2-08"][0][1]), ("1.7\\times10^{-2}", log2["S2-09"][0][1]), ("3.3\\times10^{-3}", log2["S2-08"][2000][1]), ("3.1\\times10^{-3}", log2["S2-09"][2000][1])]),
    ("고정을 푼 첫 걸음에 $c$는 1.3에서 1.2965로 바뀌었는데", [("1.3", log2["S2-08"][1500][2]), ("1.2965", log2["S2-08"][2000][2]), ("1.2965", log2["S2-09"][2000][2]), ("1.2965", 1.3 * math.exp(-5e-3 * GAM[15000] ** 2000))]),
    ("처음에 약 0.27%이고, 학습률과 함께 작아져 끝에는 약 0.005%이다", [("0.27", 100 * 5e-3 * GAM[15000] ** 2000), ("0.005", 100 * 5e-3 * GAM[15000] ** 14999)]),
])
report("  고정한 구간의 끝에서 센서 손실이 잡음 분산의 30배를 넘음", [r_ for r_ in ("S2-08", "S2-09") if not log2[r_][2000][1] / 1e-4 > 30], 2)
late = {k: v[max(v)][2] - v[10000][2] for k, v in LOG.items() if max(v) == 14999}
la = [-d for k, d in late.items() if "_A_" in k]
lb = [-d for k, d in late.items() if "_B_" in k]
print(f"       마지막 5,000걸음의 감소: {', '.join(f'{k.split(chr(58))[1]} {-d:.4f}' for k, d in late.items())}")
said("마지막 5,000걸음의 변화 (로그의 네 자리 값으로)", [("Model B는 0.0020 \\~ 0.0029, Model A는 0.0004 \\~ 0.0005만큼 줄었다",
     [("0.0020", min(lb)), ("0.0029", max(lb)), ("0.0004", min(la)), ("0.0005", max(la))])])
bad = [k for k in log2 if (s2.budget[k] == "short") and not 15 < log2[k][2999][1] / 1e-4 < 25 and s2.noise[k] > 0 and s2.c_param[k] == "exp"]
report("  짧은 학습(지수, 잡음 1%)의 Adam 끝 센서 손실이 잡음 분산의 15 ~ 25배", bad, 3)

print("--- 기존 노트북 (표 1.1, 3.3, 6.5, 6.4절)")
OLD = "notebooks/PINNS_inverse_pond.ipynb"


def full_logs(text):
    """기존 노트북의 Epoch 줄을 실행마다 {걸음: (자료 손실, c)} 로 나눈다."""
    blocks = []
    for m in re.finditer(r"Epoch\s+(\d+)/15000 \| Total [\d.e+-]+ \| PDE [\d.e+-]+ \| Data ([\d.e+-]+) \| IC [\d.e+-]+ \| c ([\d.]+)", text):
        if int(m[1]) == 0 or not blocks:
            blocks.append({})
        blocks[-1][int(m[1])] = (float(m[2]), float(m[3]))
    return [b_ for b_ in blocks if 14999 in b_]


out, raw = nb_out(None, OLD)
told = "\n".join(out)
LA, LB = full_logs(told)
hdr, rows = table("6.5")
steps = [int(re.match(r"[\d,]+", h).group().replace(",", "")) for h in hdr[1:]]
compare("표 6.5의 칸", [(f"{r[0][:10]} {st}", t, b_[st][1]) for r, b_ in zip(rows, (LA, LB)) for st, t in zip(steps, r[1:])])
sec = [float(x) for x in re.findall(r"PINN-[AB]: c = [\d.]+ \(참값 0\.8, 오차 [\d.]+%\), 학습 ([\d.]+)s", told)]
ec = [float(x) for x in re.findall(r"PINN-[AB]: c = [\d.]+ \(참값 0\.8, 오차 ([\d.]+)%\)", told)]
fld = {m[0]: float(m[1]) for m in re.findall(r"^PINN-([AB]) .*?([\d.]+e[+-]\d+)\s*$", told, flags=re.M)}
cpu = "\n".join(nb_out("f05209a", OLD)[0])
CA, CB = full_logs(cpu)
csec = [float(x) for x in re.findall(r"PINN-[AB]: c = [\d.]+ \(참값 0\.8, 오차 [\d.]+%\), 학습 ([\d.]+)s", cpu)]
sw = [(int(a_), float(n_), float(x), float(fx), float(y), float(fy), int(t_)) for a_, n_, x, fx, y, fy, t_ in re.findall(
    r"센서\s+(\d+)개, 잡음\s*([\d.]+) \| FDM-A .*?PINN-A\s+([\d.]+)% \(파동장 ([\d.]+)\) \| PINN-B\s+([\d.]+)% \(파동장 ([\d.]+)\) \| 누적 (\d+)분", told)]
report("센서 개수 실험의 조건 수 16", [] if len(sw) == 16 else [str(len(sw))], 1)
_, rows = table("1.1")
zero = {q[0]: q for q in sw if q[1] == 0}
compare("표 1.1의 칸", [(f"센서 {r[0]}", t, zero[int(r[0].split()[0])][k]) for r in rows for t, k in ((r[1], 2), (r[2], 4))])
w36 = [q for q in sw if q[0] == 36]
said("6.4절 (1) ~ (4)의 문장", [
    ("각각 3.8시간과 3.6시간이 걸렸다", [("3.8", csec[0] / 3600), ("3.6", csec[1] / 3600)]),
    ("T4에서 59분이 걸렸다", [("59", sw[-1][6])]),
    ("(두 경우를 합쳐 1,144초)으로 계산하여 약 5.1시간이 필요하다", [("1,144", sum(sec)), ("5.1", 16 * sum(sec) / 3600)]),
    ("기존 경우 A에서 0.0064, 기존 경우 B에서 0.0004였다", [("0.0064", LA[14999][1] - LA[4000][1]), ("0.0004", LB[14999][1] - LB[4000][1])]),
    ("4,000걸음의 $c$는 0.7870과 0.7949, 끝의 $c$는 0.7931과 0.7943이다",
     [("0.7870", CA[4000][1]), ("0.7949", CB[4000][1]), ("0.7931", CA[14999][1]), ("0.7943", CB[14999][1])]),
    ("센서 손실은 $1.6\\times10^{-2}$에서 기존 경우 A는 $8.5\\times10^{-3}$, 기존 경우 B는 $7.7\\times10^{-3}$까지만 줄었다. 고정을 풀고 400걸음이 지나자 $2.0\\times10^{-3}$과 $7.3\\times10^{-4}$이 되었다",
     [("1.6\\times10^{-2}", LA[0][0]), ("1.6\\times10^{-2}", LB[0][0]), ("8.5\\times10^{-3}", LA[2000][0]), ("7.7\\times10^{-3}", LB[2000][0]),
      ("2.0\\times10^{-3}", LA[2400][0]), ("7.3\\times10^{-4}", LB[2400][0])]),
    ("5,000걸음에 $3.0\\times10^{-4}$, Adam이 끝날 때 $1.8\\times10^{-4}$이었다", [("3.0\\times10^{-4}", LA[5000][0]), ("1.8\\times10^{-4}", LA[14999][0])]),
    ("0.25 \\~ 0.84%(기존 경우 A)와 0.08 \\~ 0.41%(기존 경우 B)였고, 전체 학습은 잡음 1%에서 0.83%와 0.50%였다",
     [("0.25", min(q[2] for q in w36)), ("0.84", max(q[2] for q in w36)), ("0.08", min(q[4] for q in w36)), ("0.41", max(q[4] for q in w36)), ("0.83", ec[0]), ("0.50", ec[1])]),
    ("짧은 학습에서 0.32 \\~ 0.41, 전체 학습에서 0.11과 0.17이었다",
     [("0.32", min(min(q[3], q[5]) for q in w36)), ("0.41", max(max(q[3], q[5]) for q in w36)), ("0.11", fld["A"]), ("0.17", fld["B"])]),
    ("전체 학습은 경우마다 30 \\~ 40분, 짧은 학습은 3 \\~ 4분이 걸린다고 적혀 있다", []),
])
near4 = [abs(b_[2400][1] / 0.8 - 1) for b_ in (LA, LB)]
report("고정을 풀고 400걸음 뒤 참값과의 차이가 4% 안", [f"{x:.3f}" for x in near4 if x >= 0.04], 2)
quotes = ["짧게 돌려도 c 가 참값 근처로 수렴하는 것을 확인한 설정", "빠른 확인용", "CPU 에서도 경우당 3~4분", "경우(A, B)마다 30~40분"]
report("노트북에서 옮긴 문구", [q for q in quotes if q not in raw] + ([] if "같은 설정 안에서 센서 수·잡음에 따른 **변화**를 보는 실험" in raw else ["같은 설정 안에서"]), 5)
wt = {m[0]: (m[1], m[2]) for m in re.findall(r"\| (?:\*\*)?(\d+)(?:\*\*)? \| (?:\*\*)?([\d.]+)%(?:\*\*)? \| (?:\*\*)?([\d.]+)%(?:\*\*)? \|", raw)}
_, rows = table("3.3")
compare("표 3.3의 칸 (기존 노트북 3번 설명의 표)", [(f"가중치 {r[0]}", t, float(wt[r[0]][k])) for r in rows for k, t in enumerate(r[1:3])])
dates = subprocess.run(["git", "-C", ROOT, "log", "--format=%h %ad", "--date=short", "--", OLD], capture_output=True, text=True).stdout
report("짧은 학습, 센서 개수 실험, T4 전체 학습의 날짜", [k for k in ("1bdc043 2026-11-09", "ead8333 2026-11-30", "6bb33d7 2026-12-01") if k not in dates], 3)

print("--- 배치와 관측 행렬 (표 3.6, 4.1, 4.3)")
q3 = s3.iloc[0]
_, rows = table("3.6")
cols = ("nn_mean", "pair_mean", "pos_var", "fill_dist", "voronoi_cv")
compare("표 3.6의 고정 격자 (3단계 CSV의 값)", [(k, t, q3[k]) for k, t in zip(cols, rows[0][1:])])
# 그림 3.1 의 배치: 3단계 노트북 Cell 3 의 배치 생성 함수를 그대로 실행해 다시 만든다. 민감도(DUDC)는 여기서 쓰지 않아 0으로 둔다
cell3 = next(t for t in ("".join(c["source"]) for c in json.loads(raw3)["cells"] if c["cell_type"] == "code") if "def layout_boundary" in t)
ns = dict(np=np, math=math, json=json, hashlib=hashlib, SENSOR_COUNTS=[4, 8, 12, 16, 24, 36], FDM_INV_NX=101, LAYOUT_SEED=2026, N_LAYOUTS=10, DUDC=np.zeros((1, 101, 101)))
exec(cell3.split("t0 = time.time()")[0], ns)
compare("표 3.6의 다섯 배치 (노트북의 배치 생성 함수로 다시 만든 값)",
        [(f"{r[0]} {k}", t, ns["make_layout"](kind, 16)[k]) for r, kind in zip(rows, ("grid", "uniform", "random", "clustered", "boundary")) for k, t in zip(cols, r[1:])])
report("표 3.6의 행 이름", [r[0] for r, w in zip(rows, ("고정 격자", "균등", "무작위", "군집", "경계 집중")) if r[0] != w], 5)
L = pd.read_csv(os.path.join(IC, "results", "math", "stage4_layout_math.csv")).set_index("layout_key")
g = {4: L.loc["grid16"], 6: L.loc["grid36"], 3: L.loc["grid9"]}
_, rows = table("4.1")
pairs, bad = [], []
for r, n in zip(rows, (4, 6)):
    pairs += [(f"{n}x{n} 관측값", r[1], n * n * 101), (f"{n}x{n} 랭크 A", r[2], g[n].rank_A), (f"{n}x{n} 랭크 B", r[3], g[n].rank_B)]
    if n == 6:
        pairs += [("조건수 A", r[4], g[n].kappa_A), ("조건수 B", r[5], g[n].kappa_B)]
    elif (r[4], r[5]) != ("랭크 부족", "랭크 부족") or g[n].rank_A >= 400 or g[n].rank_B >= 800:
        bad.append(str(r))
compare("표 4.1의 칸", pairs)
report("표 4.1의 랭크 부족", bad, 2)
_, rows = table("4.3")
pairs = []
for r, k in zip(rows, ("0", "0.0001", "0.01")):
    pairs += [(k + " rho A", r[1], g[4]["rho_A_" + k]), (k + " 표준오차 A", r[2], g[4][f"SE_A_{k}_pct"])]
    if k != "0":
        pairs += [(k + " rho B", r[3], g[4]["rho_B_" + k]), (k + " 표준오차 B", r[4], g[4][f"SE_B_{k}_pct"])]
compare("표 4.3의 칸", pairs)
report("표 4.3 사전 정보가 없을 때 Model B 의 정보는 반올림 오차 수준", [] if g[4]["rho_B_0"] < 1e-12 else ["rho_B"], 1)
said("4장의 다른 계산값", [("4 × 4 격자의 참 해에서는 $\\Lambda=6.08$이다", [("6.08", g[4].Lambda)]), ("76개", [("76", g[3].invisible_modes)])])
print("--- 6.4절 (10), (11): 학습 길이의 점검")
s4 = pd.read_csv(os.path.join(IC, "results", "stage4", "stage4_runs_1daae0a005.csv"))
prep = pd.read_csv(os.path.join(IC, "results", "prep", "prep_long30k_c_checkpoints.csv")).set_index(["run", "adam"])
err = lambda c: 100 * abs(c / 0.8 - 1)
_, rows = table("6.7")
pairs = []
for r, k in zip(rows, ("B s0", "B s1", "A s0")):
    pairs += [(f"{r[0]} 15k", r[1], err(prep.c_15000[k, "15k"])), (f"{r[0]} S2", r[2], err(prep.c_15000[k, "30k"])), (f"{r[0]} 30k", r[3], err(prep.c_30000[k, "30k"]))]
compare("표 6.7의 칸", pairs)
dc = {k: prep.c_30000[k, "30k"] - prep.c_15000[k, "15k"] for k in ("B s0", "B s1", "A s0")}
got = [(prep.c_15000[k, "30k"] - prep.c_15000[k, "15k"]) / dc[k] for k in dc]
sdB = exp["B"].c_raw.std()
first = s4[(s4.layout_id == 0) & (s4.training_seed == 0) & (s4.design.isin(["independent", "convergence"]))]
lag1 = {(n, m): (first[(first.sensor_count == n) & (first.model == m) & (first.budget == "full_lr1e-4")].c_raw.iloc[0] - first[(first.sensor_count == n) & (first.model == m) & (first.budget == "long30k")].c_raw.iloc[0]) for n in (4, 8, 12, 16, 24, 36) for m in "AB"}
conv = pd.read_csv(os.path.join(IC, "results", "stage4", "stage4_conv_s0_table_1daae0a005.csv"))
less = (conv.E_c15 - conv.E_c30).groupby([conv.sensor_count, conv.model]).median()
a8 = conv[(conv.sensor_count == 8) & (conv.model == "A")].E_c15
said("6.4절 (10), (11)의 문장", [
    ("결과는 −0.0103과 −0.0118로, 기준의 3.5배와 4.0배였다", [("−0.0103", dc["B s0"]), ("−0.0118", dc["B s1"]), ("3.5", -dc["B s0"] / sdB), ("4.0", -dc["B s1"] / sdB)]),
    ("30,000걸음으로 얻는 변화의 70 \\~ 79%를 얻었다", [("70", 100 * min(got)), ("79", 100 * max(got))]),
    ("Model B의 4개(0.0119)와 8개(0.0161)뿐이었다. 12개 이상에서는 두 모델 모두 0.0021 이하였다",
     [("0.0119", lag1[4, "B"]), ("0.0161", lag1[8, "B"]), ("0.0021", max(abs(v) for (n, m), v in lag1.items() if n >= 12))]),
    ("40가지 비교 가운데 15가지가 기준을 넘었다. 오차가 줄어든 양은 중앙값으로 0.3 \\~ 1.6%p였다",
     [("40", len(conv)), ("15", (conv.lag.abs() > 0.0058).sum()), ("0.3", less.min()), ("1.6", less.max())]),
    ("센서 8개의 Model A는 배치에 따라 0.34%에서 33.2%까지 달랐다", [("0.34", a8.min()), ("33.2", a8.max())]),
    ("남은 실행 시간이 약 164시간에서 304시간으로 늘어난다", []),
])
cdoc = open(os.path.join(IC, "4단계_conv_s0.md"), encoding="utf-8").read()
bad = [] if sum(abs(v) > 0.0058 for v in lag1.values()) == 2 else ["첫 점검에서 넘은 수"]
bad += [] if "163.5시간" in cdoc and "304.0시간" in cdoc and "학습 길이: (다)를 권장한다" in cdoc else ["시간 또는 권장안"]
bad += [] if 0.0029 == round(sdB, 4) and abs(2 * sdB - 0.0058) < 1e-4 else ["기준값"]
report("  기준을 넘은 첫 점검의 수 2, 남은 시간과 권장안의 기록, 기준값 0.0029 와 0.0058", bad, 3)

print("--- 6.5절 (4단계 본 실험)")
S2 = s4[s4.budget == "full_lr1e-4"]
ind = S2[S2.design == "independent"]
nes = pd.concat([S2[S2.design == "nested"], ind[ind.sensor_count == 36]])
ns = [4, 8, 12, 16, 24, 36]
bad = [] if len(ind) == 600 and (S2.design == "nested").sum() == 500 and (s4.budget == "long30k").sum() == 48 and len(s4) == 1148 else ["실행 수"]
bad += [] if set(s4.convergence_status) == {"ok"} and (s4.BC_loss == 0).all() and (s4.c_raw > 0).all() else ["상태, 경계, 부호"]
bad += [] if all((D.groupby(["sensor_count", "model", "layout_key"]).size() == 5).all() and (D.groupby(["sensor_count", "model"]).layout_key.nunique() == 10).all() for D in (ind, nes)) else ["배치 10 x seed 5"]
bad += [] if set(s4.gpu_name) == {"NVIDIA GeForce RTX 2080"} and set(S2.lr_end) == {1e-4} and set(S2.epochs_adam) == {15000} and set(s4.c_warmup) == {2000} and set(s4.n_f) == {10000} else ["장치 또는 설정"]
bad += [] if set(s4.data_seed) == {0} and set(s4.noise) == {0.01} and set(s3.data_seed) == {0} else ["잡음"]
t4 = pd.read_csv(os.path.join(IC, "results", "stage4", "stage4_first_runs_1daae0a005.csv")).set_index("experiment_id").c_raw
loc = s4.set_index("experiment_id").c_raw
bad += [] if len(t4) == 24 and (t4 - loc[t4.index]).abs().max() <= 3e-5 else ["T4 와의 차이"]
report("실행 수, 상태, 배치와 seed, 설정과 장치, 잡음, T4 와의 비교 24회", bad, 6)
KEY = ["model", "sensor_count", "layout_key"]
COLS = ["E_c", "relative_L2_error", "initial_displacement_error", "initial_velocity_error", "c_raw"]
LI, LN = (D.groupby(KEY)[COLS].mean() for D in (ind, nes))
_, rows = table("6.8")
pairs = []
for r in rows:
    n = int(r[0])
    for k, (L, m) in enumerate(((LI, "A"), (LI, "B"), (LN, "A"), (LN, "B")), 1):
        if n == 36 and k > 2:
            continue
        v = L.loc[m, n].E_c
        pairs += [(f"{n}개 {k}열 {nm}", t, x) for t, x, nm in zip(re.findall(r"[\d.]+", r[k]), (v.median(), v.min(), v.max()), ("중앙값", "최소", "최대"))]
compare("표 6.8의 칸", pairs)
_, rows = table("6.9")
pairs = [(f"{r[0]}개 {c} {m}", r[k], LI.loc[m, int(r[0])][c].median()) for r in rows
         for k, (c, m) in enumerate((("relative_L2_error", "A"), ("relative_L2_error", "B"), ("initial_displacement_error", "A"), ("initial_displacement_error", "B"), ("initial_velocity_error", "B")), 1)]
compare("표 6.9의 칸", pairs)
MED = {(d_, m, n): L.loc[m, n].E_c.median() for d_, L in (("i", LI), ("n", LN)) for m in "AB" for n in ns}
low = {(d_, m, n): (L.loc[m, n].E_c < 5).sum() for d_, L in (("i", LI), ("n", LN)) for m in "AB" for n in ns}
top3, top2 = LI.loc["A", 8].E_c.nlargest(3), LI.loc["B", 12].E_c.nlargest(2)
gm = lambda m, n: 10 ** np.log10(LI.loc[m, n].E_c).mean()
ratio = {n: (LI.loc["A", n].E_c / LI.loc["B", n].E_c).median() for n in ns}
said("6.5절의 문장", [
    ("(독립 배치 약 1/16, 포함 배치 약 1/23)", [("16", MED["i", "A", 4] / MED["i", "A", 8]), ("23", MED["n", "A", 4] / MED["n", "A", 8])]),
    ("가장 크게 줄었다(약 1/22, 약 1/8)", [("22", MED["i", "B", 8] / MED["i", "B", 12]), ("8", MED["n", "B", 8] / MED["n", "B", 12])]),
    ("Model A의 8개는 10개 가운데 7개만 5% 미만이고, 나머지 3개는 30 \\~ 36% 틀렸다", [("7", low["i", "A", 8]), ("30", top3.min()), ("36", top3.max())]),
    ("Model B의 12개도 2개는 12%와 16% 틀렸다", [("12", top2.min()), ("16", top2.max())]),
    ("4개에서 8개로 갈 때(약 1/9)와 8개에서 12개로 갈 때(약 1/8) 비슷하게 줄었다", [("9", gm("A", 4) / gm("A", 8)), ("8", gm("A", 8) / gm("A", 12))]),
    ("(독립 배치에서 배치마다 구한 비의 중앙값 0.38 \\~ 0.49)", [("0.38", min(ratio[n] for n in ns[2:])), ("0.49", max(ratio[n] for n in ns[2:]))]),
    ("Model A의 12개(0.55%)가 16개(0.97%)보다 작은 것은", [("0.55", MED["i", "A", 12]), ("0.97", MED["i", "A", 16])]),
    ("두 값이 거의 같았다(0.92%와 0.93%)", [("0.92", MED["n", "A", 12]), ("0.93", MED["n", "A", 16])]),
])
bad = [] if max(v for (d_, m, n), v in MED.items() if n >= 12) < 2 else ["12개부터 2% 미만"]
bad += [] if all(MED[d_, "A", n] < MED[d_, "B", n] for d_ in "in" for n in ns) else ["A 의 중앙값이 항상 작음"]
for nm, D in (("독립", ind), ("포함", nes)):
    g = D.groupby(["training_seed", "model", "sensor_count"]).E_c.median()
    for sd in range(5):
        for m, want_n in (("A", 8), ("B", 12)):
            v = [g[sd, m, n] for n in ns]
            bad += [] if ns[1 + int(np.argmax([v[i] / v[i + 1] for i in range(5)]))] == want_n else [f"{nm} seed {sd} {m}"]
bad += [] if low["i", "B", 12] == 8 and all(0.005 < LI.loc["A", n].initial_velocity_error.median() < 0.015 for n in ns) else ["B 12개 또는 A 의 E_v"]
bad += [] if all(MED_u > 1 for MED_u in (LI.loc["A", 4].relative_L2_error.median(), LI.loc["B", 4].relative_L2_error.median(), LI.loc["B", 8].relative_L2_error.median())) else ["파동장 1 초과"]
report("  12개부터 중앙값 2% 미만, A 의 중앙값이 항상 작음, seed 마다 가장 크게 줄어드는 자리(두 설계 20가지), E_v, 파동장 오차", bad, 24)

print("--- 6.6절")
lay = LI.E_c
MD = {m: {n: MED["i", m, n] for n in ns} for m in "AB"}
mv = ind.assign(mv=ind.c_change_last_third.abs() > 0.0029).groupby(["model", "sensor_count"]).mv.sum()
l30 = s4[(s4.budget == "long30k") & (s4.sensor_count == 8) & (s4.model == "B")]
b8 = ind[(ind.training_seed == 0) & (ind.sensor_count == 8) & (ind.model == "B")]
mis = ind[ind.sensor_count == 4].data_misfit_ratio
LM = pd.read_csv(os.path.join(IC, "results", "math", "stage4_layout_math.csv"))
rnd = LM[LM.design == "independent"].groupby("sensor_count").median(numeric_only=True)


def knee(L, m):
    """log10 E_c 에 꺾인 직선을 맞춘 자리 (8 ~ 24, 0.01 간격, 제곱합 최소)."""
    n_ = np.concatenate([[n] * 10 for n in ns]).astype(float)
    y_ = np.concatenate([np.log10(L.loc[m, n].E_c.to_numpy()) for n in ns])
    best = (np.inf, None)
    for t_ in np.round(np.arange(8, 24.001, 0.01), 2):
        X = np.column_stack([np.ones_like(n_), n_, np.maximum(n_ - t_, 0)])
        r_ = y_ - X @ np.linalg.lstsq(X, y_, rcond=None)[0]
        best = min(best, (r_ @ r_, t_))
    return best[1]


KN = {(d_, m): knee(L, m) for d_, L in (("i", LI), ("n", LN)) for m in "AB"}
said("6.6절의 문장", [
    ("Model B가 50회 모두, Model A가 50회 중 33회였다", [("50", mv["B", 8]), ("33", mv["A", 8])]),
    ("Model B의 8개 중앙값은 9.3%에서 8.3%로 줄었을 뿐이다", [("9.3", b8.E_c.median()), ("8.3", l30.E_c.median())]),
    ("두 모델의 $L_{d}/\\sigma^{2}$은 0.70 \\~ 0.91이었다", [("0.70", mis.min()), ("0.91", mis.max())]),
    ("그런데 파속은 중앙값으로 42% 틀렸다", [("42", MD["B"][4])]),
    ("Model A의 8개(400개 중 255개, 64%)와 Model B의 12개(800개 중 484개, 61%)", [("255", rnd.rank_A[8]), ("64", rnd.rank_A[8] / 4), ("484", rnd.rank_B[12]), ("61", rnd.rank_B[12] / 8)]),
    ("모형의 표준오차는 1.8%이지만 PINN의 오차는 38.7%이다", [("1.8", rnd["SE_A_0.01_pct"][4]), ("38.7", MD["A"][4])]),
    ("Model B가 Model A의 1.17배(독립 배치)와 1.47배(포함 배치)였다", [("1.17", KN["i", "B"] / KN["i", "A"]), ("1.47", KN["n", "B"] / KN["n", "A"])]),
])
pde = ind[ind.model == "B"].groupby("sensor_count").PDE_loss.median()
bad = [] if mv["A", 36] + mv["B", 36] == 0 else ["36개"]
bad += [] if pde[4] < 0.5 * pde[36] else ["PDE 손실"]
bad += [] if len(l30) == len(b8) == 10 and set(l30.layout_key) == set(b8.layout_key) and set(l30.training_seed) == {0} else ["30,000걸음의 짝"]
report("  36개에서 표시가 붙은 실행 0, 4개 B 의 PDE 손실이 36개의 절반보다 작음, 30,000걸음 짝 10개", bad, 3)
_, rows = table("6.10")
pairs = []
for r in rows:
    n = int(r[0])
    pairs += [(f"A {n}개 자료/미지수", r[1], 35 * n / 400), (f"B {n}개 자료/미지수", r[2], 44 * n / 800),
              (f"A {n}개 표준오차", r[3], rnd["SE_A_0.01_pct"][n]), (f"B {n}개 표준오차", r[4], rnd["SE_B_0.01_pct"][n])]
compare("표 6.10의 칸", pairs)

print("--- 6.7절 (치우침)")
ref = open(os.path.join(IC, "checks", "reference_wave_speed_out.txt"), encoding="utf-8").read()
model_bias = {}
for n, m, body in re.findall(r"(?m)^  (?:nested (\d+)개|36개 \([^)]*\)) ([AB]): PINN(.*(?:\n      .*)+)", ref):
    model_bias[int(n or 36), m] = float(re.search(r"모드 모형, alpha 0\.01: ([+-][\d.]+)", body)[1])
_, rows = table("6.11")
pairs = []
for r in rows:
    n = int(r[0])
    for k, m in ((1, "A"), (3, "B")):
        pairs.append((f"{n}개 {m} PINN", r[k], 100 * (LN.loc[m, n].c_raw / 0.8 - 1).median()))
        if r[k + 1]:
            pairs.append((f"{n}개 {m} 모드 모형", r[k + 1], model_bias[n, m]))
compare("표 6.11의 칸", pairs)
many = S2[S2.sensor_count >= 16]
long12 = s4[(s4.budget == "long30k") & (s4.sensor_count >= 12)]
logs = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(IC, "results", "stage4", "stage4_*_s[0-4]_c_log500_*.csv"))) if "conv" not in f])
cc = [c for c in logs.columns if re.fullmatch(r"c\d+", c) and int(c[1:]) >= 2500]
lg = logs[logs.sensor_count >= 16]
back = ((lg[cc].min(axis=1) < 0.8) & (lg.c15000 > lg[cc].min(axis=1)) & (lg.c15000 < 0.8)).mean()
G = nes.assign(s=nes.layout_key.str.extract(r"_[SL](\d+)$")[0].astype(int)).groupby(["model", "s", "sensor_count"])
mu, sd = G[COLS].mean(), G[COLS].std()
cnt = {}
for col in COLS[:3]:
    up = over = down_c = 0
    for m in "AB":
        for k in range(10):
            for a_, b_ in zip(ns, ns[1:]):
                d_ = mu[col][m, k, b_] - mu[col][m, k, a_]
                hit = d_ > math.sqrt((sd[col][m, k, a_] ** 2 + sd[col][m, k, b_] ** 2) / 2)
                up += d_ > 0
                over += hit
                down_c += hit and mu.c_raw[m, k, b_] < min(0.8, mu.c_raw[m, k, a_])
    cnt[col] = (up, over, down_c)
said("6.7절의 문장", [
    ("센서 16개 이상의 500회 가운데 466회에서 $\\hat{c}<0.8$이었다", [("500", len(many)), ("466", (many.c_raw < 0.8).sum())]),
    ("가장 잘 맞는 파속도 0.7997이다", [("0.7997", float(re.search(r"가장 잘 맞는 c = ([\d.]+)", ref)[1]))]),
    ("그 가운데 20곳에서 파속의 평균 오차가 커졌고, 13곳은 seed에 따른 흔들림보다 크게 커졌다", [("20", cnt["E_c"][0]), ("13", cnt["E_c"][1])]),
    ("실제 치우침(Model A −0.44%, Model B −1.00%)", [("−0.44", 100 * (LN.loc["A", 36].c_raw / 0.8 - 1).median()), ("−1.00", 100 * (LN.loc["B", 36].c_raw / 0.8 - 1).median())]),
])
bad = [] if len(long12) == 8 and (long12.c_raw < 0.8).all() else ["30,000걸음 여덟 실행"]
bad += [] if back > 0.75 else [f"지나쳤다가 올라오는 실행 {back:.2f}"]
bad += [] if cnt["E_c"][2] == 13 else ["13곳 모두 0.8 아래로"]
bad += [] if cnt["relative_L2_error"][1] == cnt["initial_displacement_error"][1] == 0 else ["파동장, 초기 변위"]
bad += [] if all(abs(model_bias[n, "A"]) < 0.1 for n in ns[2:]) and abs(model_bias[36, "B"]) < 0.1 else ["모드 모형 0.1% 미만"]
bad += [] if (np.diff([LN.loc[m, n].relative_L2_error.median() for m in "AB" for n in ns]).reshape(-1)[[0, 1, 2, 3, 4, 6, 7, 8, 9, 10]] < 0).all() else ["파동장 중앙값"]
report(f"  30,000걸음 8회 모두 0.8 아래, 0.8 을 지나쳤다가 올라오는 중에 끝난 실행 {100 * back:.0f}%, 13곳의 파속, 파동장과 초기 변위 0곳, 모드 모형, 파동장 중앙값", bad, 6)

print("--- 6.8절 (예측 P1 ~ P6. 원자료에서 다시 계산하고, 구간은 checks/stage4_predictions_out.txt 와 비교)")
pout = open(os.path.join(IC, "checks", "stage4_predictions_out.txt"), encoding="utf-8").read()
AB = {n: (LI.loc["A", n].E_c - LI.loc["B", n].E_c).median() for n in ns}
iqr = {(m, n): np.subtract(*np.percentile(LI.loc[m, n].E_c, [75, 25])) for m in "AB" for n in ns}
info_ = {(m, r.layout_key): r[f"I_{m}_0.01"] for _, r in LM.iterrows() for m in "AB"}


def pooled(value, models):
    """개수(와 모델) 안의 순위로 바꾸어 합친 상관."""
    xs, ys = [], []
    for m in models:
        for n in ns:
            v = value.loc[m, n]
            xs += list(stats.rankdata([info_[m, k] for k in v.index]))
            ys += list(stats.rankdata(v.to_numpy()))
    return np.corrcoef(xs, ys)[0, 1]


move = ind.assign(mv=ind.c_change_last_third.abs()).groupby(KEY).mv.mean()
P5 = {m: pooled(lay, m) for m in "AB"}
P6 = {k: pooled(move, k) for k in ("AB", "A", "B")}
ci = lambda head: tuple(map(float, re.search(head + r"[^\n]*?95% 구간 \[([+-][\d.]+), ([+-][\d.]+)\]", pout).groups()))
c2 = ci(re.escape("D = tau_B - tau_A (n): +1.97,"))
cA, cB = ci(r"A, alpha 0\.01: 개수마다"), ci(r"B, alpha 0\.01: 개수마다")
c6 = ci(r"12칸 합친 상관")
nestedB = pooled(LN.E_c.rename(index=lambda x: x), "B") if all(("B", k) in info_ for k in LN.loc["B"].index.get_level_values(1)) else float("nan")
said("표 6.12와 6.8절의 문장", [
    ("100곳 가운데 13곳에서 seed의 흔들림보다 크게 커졌다", [("13", cnt["E_c"][1])]),
    ("꺾이는 곳이 A 11.28개, B 13.25개. 차이 1.97 (0.00 \\~ 8.14)", [("11.28", KN["i", "A"]), ("13.25", KN["i", "B"]), ("1.97", KN["i", "B"] - KN["i", "A"]), ("0.00", c2[0]), ("8.14", c2[1])]),
    ("차이의 중앙값이 8개에서 −8.68%p, 36개에서 −0.57%p", [("−8.68", AB[8]), ("−0.57", AB[36])]),
    ("8개에서 A 22.35, B 21.98%p, 36개에서 0.14, 0.43%p", [("22.35", iqr["A", 8]), ("21.98", iqr["B", 8]), ("0.14", iqr["A", 36]), ("0.43", iqr["B", 36])]),
    ("순위 상관 A −0.13 (−0.38 \\~ 0.15), B −0.22 (−0.47 \\~ 0.07)", [("−0.13", P5["A"]), ("−0.38", cA[0]), ("0.15", cA[1]), ("−0.22", P5["B"]), ("−0.47", cB[0]), ("0.07", cB[1])]),
    ("순위 상관 −0.24 (−0.40 \\~ −0.05)", [("−0.24", P6["AB"]), ("−0.40", c6[0]), ("−0.05", c6[1])]),
    ("12개와 24개(모두 −0.58%p)", [("−0.58", AB[12]), ("−0.58", AB[24])]),
    ("36개에서도 Model A의 오차는 Model B의 0.38배이므로", [("0.38", ratio[36])]),
    ("P4의 네 조건이 모두 맞는 것은 35%였다", [("35", float(re.search(r"넷 다 ([\d.]+)%", pout)[1]))]),
    ("(Model A만 −0.39, Model B만 −0.10)", [("−0.39", P6["A"]), ("−0.10", P6["B"])]),
    ("포함 배치의 Model B에서는 −0.39로 더 뚜렷했으나", [("−0.39", nestedB)]),
])
bad = [] if max(ns, key=lambda n: abs(AB[n])) == 8 and min(ns, key=lambda n: abs(AB[n])) == 36 else ["P3"]
bad += [] if all(max(ns, key=lambda n: iqr[m, n]) == 8 and min(ns, key=lambda n: iqr[m, n]) == 36 for m in "AB") else ["P4"]
bad += [] if 8 < KN["i", "A"] < 12 < KN["i", "B"] < 16 else ["P2 의 자리"]
one = [(knee(D[D.training_seed == sd].groupby(KEY)[COLS].mean(), "B") > knee(D[D.training_seed == sd].groupby(KEY)[COLS].mean(), "A")) for D in (ind, nes) for sd in range(5)]
bad += [] if all(one) else ["seed 마다의 P2"]
bad += [] if re.search(r"P6: 98\.75% 구간 \[-0\.445, \+0\.010\]", pout) else ["넓힌 구간"]
report("  P3, P4 의 가장 큰 개수와 작은 개수, P2 의 자리, seed 마다의 P2 (10가지), 넓힌 P6 구간", bad, 14)
pre = open(os.path.join(IC, "4단계_배치수학지표.md"), encoding="utf-8").read()
norm = lambda t: re.sub(r"\s+", " ", t.replace("\\~", "~").replace("$", "").replace("`", ""))
_, rows = table("6.12")
bad = []
for r in rows:
    num, txt = r[0].split(". ", 1)
    if f"| {num} | {norm(txt)}" not in norm(pre):
        bad.append(num)
report("  예측의 문구가 사전 기록과 같음 (P1 의 괄호와 P6 의 둘째 문장만 줄임)", bad, len(rows))
syn = open(os.path.join(IC, "4단계_종합.md"), encoding="utf-8").read()
verdict = {f"P{k}": v for k, v in re.findall(r"\| P(\d)\. [^|]*\| \*\*([^*]+)\*\*", syn)}
report("  판정이 종합 문서와 같음", [r[0][:2] for r in rows if verdict[r[0][:2]] not in r[1].replace(" (약함)", "")], len(rows))
print("--- 6.9절")
said("6.9절의 문장", [("(평균 0.38%와 3.09%)", [("0.38", exp["A"].E_c.mean()), ("3.09", exp["B"].E_c.mean())])])

print(f"\n통과 {n_ok}건, 실패 {n_bad}건")
sys.exit(n_bad > 0)
