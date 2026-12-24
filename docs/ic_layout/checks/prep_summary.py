# 4단계 준비 시험 결과 요약 계산. 보고서(4단계_준비시험.md)에 쓴 수치를 저장소의 파일에서 다시 계산한다.
# 실행: python prep_summary.py > prep_summary_out.txt   (CPU, 몇 초. 학습은 하지 않는다. pandas 는 [4] 에서만 쓴다)
# 입력
#   ../../../notebooks/PINNS_inverse_ic_layout_prep.ipynb : Colab 에서 실행하고 저장한 준비 시험 노트북 (출력 포함)
#   ../results/prep/*.csv : 위 노트북 P10 셀이 출력한 CSV 10개, P9 셀 출력의 500걸음 기록. [2] 에서 노트북 출력과 같은지 본다
#   ../results/stage2_runs_8d941f680f.csv, ../results/stage3_runs_8d941f680f.csv : 2, 3단계 결과
# 학습률 일정([7])은 노트북 공통 코드와 같은 식으로 다시 계산한다. torch 의 ExponentialLR 은 걸음마다 lr 에 gamma 를 곱한다.
import csv, hashlib, io, json, math, os, re
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(HERE, "..", "results")
PREP = os.path.join(RES, "prep")
NB = os.path.join(ROOT, "notebooks", "PINNS_inverse_ic_layout_prep.ipynb")
C_TRUE = 0.8


def load_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def out_text(cell):
    return "".join("".join(o.get("text", "")) for o in cell.get("outputs", []) if o.get("output_type") == "stream")


nb = json.load(open(NB, encoding="utf-8"))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
src = ["".join(c["source"]) for c in code]
txt = [out_text(c) for c in code]
title = [s.splitlines()[2 if s.startswith("%%") else 1].strip("# ").split(".")[0] for s in src]

print("=" * 100)
print("[1] 노트북 실행 상태")
print("  코드 셀", len(code), "| 실행 번호", [c.get("execution_count") for c in code])
print("  출력 종류", [sorted(Counter(o["output_type"] for o in c.get("outputs", [])).items()) for c in code])
print("  오류 출력 (output_type error) 수:", sum(o["output_type"] == "error" for c in code for o in c.get("outputs", [])))
print("  '[경고]' 또는 'Traceback' 이 있는 출력 줄:",
      [(title[i], l) for i, t in enumerate(txt) for l in t.splitlines() if "[경고]" in l or "Traceback" in l])
print("  P1 출력:", " / ".join(txt[0].strip().splitlines()))
# P5 는 %%writefile 로 쓴 파일의 sha1 앞 10자리를 출력한다. 셀 본문(첫 줄 뒤) + 줄바꿈이 파일 내용이다
printed = re.search(r"ic_prep_core\.py \((\w+)\), ic_prep_worker\.py \((\w+)\)", txt[4]).groups()
mine = tuple(hashlib.sha1((s.split("\n", 1)[1] + "\n").encode("utf-8")).hexdigest()[:10] for s in (src[1], src[2]))
print(f"  실행된 코드의 sha1 (P5 출력) {printed} | 노트북 셀 본문에서 다시 계산 {mine} | 같음 {printed == mine}")
for k in ("gpu", "torch", "cuda", "python", "cpu_count", "torch_threads"):
    m = re.search(rf"'{k}': '?([^',}}]+)", txt[5])
    print(f"  환경 {k}: {m.group(1) if m else '?'}")

print("=" * 100)
print("[2] 저장소에 옮긴 파일이 노트북 출력과 같은지")
p10 = txt[9]
blocks = re.split(r"^----- (\S+\.csv) -----\n", p10, flags=re.M)
for name, body in zip(blocks[1::2], blocks[2::2]):
    want = "\n".join(l for l in body.split("\n") if l.strip()) + "\n"
    fn = name.replace("prep_long30k_runs.csv", "prep_long30k_runs_7be2cfa7c5.csv")
    have = open(os.path.join(PREP, fn), encoding="utf-8").read()
    print(f"  {fn}: 노트북 출력과 같음 {have == want} ({len(list(csv.reader(io.StringIO(have)))) - 1}행)")
# P9 출력의 Adam 500걸음 기록 (c 는 소수 넷째 자리까지 출력됨)
log_rows, cur = [], None
for line in txt[8].splitlines():
    h = re.search(r"===== P-long .*\| grid16_nz0\.01_ds0_s(\d)_([AB])_exp_long30k", line)
    if h:
        cur = f"{h.group(2)} s{h.group(1)}"
        continue
    m = re.search(r"Adam\s+(\d+)/30000 \| Total (\S+) \| PDE (\S+) \| Data (\S+) \| v0 (\S+) \| c (\S+) \| (\d+)s", line)
    if m and cur:
        log_rows.append([cur, str(int(m.group(1)) + 1)] + [repr(float(m.group(i))) for i in range(2, 7)] + [m.group(7)])
saved = load_csv(os.path.join(PREP, "prep_long30k_log500.csv"))
same_log = len(saved) == len(log_rows) and all(
    [r["run"], r["adam_steps_done"]] == x[:2] and all(float(r[k]) == float(v) for k, v in
                                                       zip(("total", "pde", "data", "v0", "c_4dp"), x[2:7]))
    and r["elapsed_s"] == x[7] for r, x in zip(saved, log_rows))
print(f"  prep_long30k_log500.csv: P9 출력에서 다시 꺼낸 것과 같음 {same_log} ({len(saved)}행, 실행별 {dict(Counter(r['run'] for r in saved))})")
print("  adam_steps_done = 출력된 epoch + 1 (그 줄의 c 는 epoch + 1 번 갱신한 뒤의 값)")

print("=" * 100)
print("[3] 속도 시험 1 (짧은 학습 S2-03, S2-04)")
s2 = {r["run_label"]: r for r in load_csv(os.path.join(RES, "stage2_runs_8d941f680f.csv"))}
ident = load_csv(os.path.join(PREP, "prep_speed1_identity.csv"))
for r in ident:
    print(f"  {r['run']}: 동시 vs 차례 '{r['par_vs_seq']}' | 차례 vs 2단계 '{r['seq_vs_stage2']}' | c_raw 2단계 {r['c_raw_stage2']}, "
          f"차례 {r['c_raw_seq']}, 동시 {r['c_raw_par']} | 2단계 c_raw 와 같음 {r['c_raw_seq'] == r['c_raw_par'] == s2[r['run']]['c_raw']}")
tim = load_csv(os.path.join(PREP, "prep_speed1_times.csv"))
seq = [r for r in tim if r["run"].startswith("P-seq")]
par = [r for r in tim if r["run"].startswith("P-par")]
for r in tim:
    print(f"  {r['run']}: Adam {float(r['adam_ms_step']):.2f} ms/걸음, 실행 {float(r['run_s']):.1f}s")
s_sum, p_max = sum(float(r["run_s"]) for r in seq), max(float(r["run_s"]) for r in par)
proj = load_csv(os.path.join(PREP, "prep_projection.csv"))
sp1 = float(next(r["speedup"] for r in proj if "속도 시험 1" in r["mode"]))
print(f"  실행 시간으로 본 배수: 차례 합 {s_sum:.1f}s / 동시 중 긴 것 {p_max:.1f}s = {s_sum / p_max:.3f} "
      f"(노트북은 시작 신호부터 마지막 실행 끝까지의 시간으로 계산: {sp1:.4f}, prep_projection.csv)")
for a, b in (("P-seq-S2-03", "P-par-S2-03"), ("P-seq-S2-04", "P-par-S2-04")):
    ra, rb = next(r for r in tim if r["run"] == a), next(r for r in tim if r["run"] == b)
    print(f"  {a[6:]}: 동시에 돌릴 때 Adam 한 걸음이 {float(rb['adam_ms_step']) / float(ra['adam_ms_step']):.2f}배")

print("=" * 100)
print("[4] 속도 시험 1의 '다름: train_pde_last' 설명: pandas 기본 읽기의 반올림 오차")
import pandas as pd

print(f"  pandas {pd.__version__}")


def misread(path):
    """pandas 기본 읽기가 float(문자열) 과 다르게 읽는 칸: [(행 번호, 열, 문자열, float, pandas 값)]"""
    raw = load_csv(path)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    num = pd.read_csv(path)
    out, n = [], 0
    for col in df.columns:
        if num[col].dtype.kind != "f":
            continue
        for i, s in enumerate(df[col]):
            if s == "":
                continue
            n += 1
            if float(s) != num[col].iloc[i]:
                out.append((i, col, s, float(s), float(num[col].iloc[i])))
    rt = pd.read_csv(path, float_precision="round_trip")
    n_rt = sum(1 for col in df.columns if rt[col].dtype.kind == "f" for i, s in enumerate(df[col])
               if s != "" and float(s) != rt[col].iloc[i])
    return out, n, n_rt, raw


for name in ("stage2_runs_8d941f680f.csv", "stage3_runs_8d941f680f.csv"):
    bad, n, n_rt, raw = misread(os.path.join(RES, name))
    print(f"  {name}: 숫자 칸 {n}개 중 기본 읽기가 다르게 읽은 칸 {len(bad)}개, round_trip 으로 읽으면 {n_rt}개")
    for i, col, s, f, p in bad:
        print(f"    {raw[i]['run_label']} {raw[i]['experiment_id']} {col}: 문자열 {s} -> float {f!r}, pandas {p!r} "
              f"(차이 {abs(f - p) / abs(f):.1e} 상대, {round(abs(f - p) / math.ulp(f))} ulp)")
print("  속도 시험 1의 비교 경로 [확인한 코드]")
print("   - 2단계 CSV: 본 노트북이 Drive 의 results.csv 를 pd.read_csv(기본) 로 읽어 Cell 14 에서 to_csv 로 출력한 것을 옮겼다")
print("     -> 저장소 문자열 s 는 repr(p(T)), T 는 학습이 낸 값, p 는 pandas 기본 읽기. 그래서 float(s) == p(T)")
print("   - P4 는 이 문자열 s 를 다시 pd.read_csv(기본) 로 읽는다 -> p(s)")
print("   - P6 은 새로 돌린 차례 실행의 results.csv 를 pd.read_csv(기본) 로 읽는다 -> 새 값이 T 와 같으면 p(T) = float(s)")
print("   - 그래서 새 실행이 2단계와 비트 단위로 같아도, p(s) != float(s) 인 칸은 '다름' 으로 나온다. 다른 칸은 '같음'")
SKIP = {"training_time", "adam_time", "lbfgs_time", "wall_time", "timestamp", "stage", "run_label", "design",
        "device", "gpu_name", "torch_version"}
STR = {"experiment_id", "config_hash", "layout_hash", "flags", "convergence_status", "error_message", "run_label", "stage"}
ref = pd.read_csv(os.path.join(RES, "stage2_runs_8d941f680f.csv"), dtype={c: str for c in STR})
raw2 = load_csv(os.path.join(RES, "stage2_runs_8d941f680f.csv"))
for lab in ("S2-03", "S2-04"):
    i = next(k for k, r in enumerate(raw2) if r["run_label"] == lab)
    pred = []
    for col in ref.columns:
        if col in SKIP or col in STR or raw2[i][col] == "":
            continue
        try:
            if float(raw2[i][col]) != float(ref[col].iloc[i]):
                pred.append(col)
        except ValueError:
            pass
    obs = next(r["seq_vs_stage2"] for r in ident if r["run"] == lab)
    print(f"  {lab}: 비트 단위로 같다고 가정할 때 예상되는 '다름' 열 {pred} | 실제 출력 '{obs}'")
s = raw2[next(k for k, r in enumerate(raw2) if r["run_label"] == "S2-03")]["train_pde_last"]
cands, lo, hi = [float(s)], float(s), float(s)
for _ in range(8):
    lo, hi = math.nextafter(lo, 0.0), math.nextafter(hi, 1.0)
    cands += [lo, hi]
hits = [repr(t) for t in sorted(cands) if float(pd.read_csv(io.StringIO("v\n" + repr(t) + "\n"))["v"].iloc[0]) == float(s)]
print(f"  S2-03 train_pde_last: 문자열 {s}. float(s) 앞뒤 8 ulp 안에서 기본 읽기가 float(s) 로 읽는 값 T: {hits}")
print("    -> 학습이 낸 값 T 는 이 중 하나로 보인다 [추론]. Drive 의 speed_*/seq/results.csv 에서 이 칸의 문자열을 보면 확정된다")

print("=" * 100)
print("[5] 속도 시험 2, 3")
procs = load_csv(os.path.join(PREP, "prep_speed2_processes.csv"))
ms1 = float(next(r["ms_step_mean"] for r in procs if r["processes"] == "1"))
for r in procs:
    n = int(r["processes"])
    print(f"  프로세스 {n}: {float(r['ms_step_mean']):.2f} ms/걸음 (각 프로세스), 처리량 배수 {n * ms1 / float(r['ms_step_mean']):.3f} "
          f"(CSV {float(r['speedup']):.3f}), GPU 사용률 {float(r['gpu_util']):.1f}%, GPU 메모리 최대 {float(r['gpu_mem_max_mib']):.0f} MiB, "
          f"N_f {r['n_f']}, {r['n_steps']}걸음")
for r in load_csv(os.path.join(PREP, "prep_speed2_sensors.csv")):
    print(f"  {r['layout']:12s} Model {r['model']}: {float(r['ms_step']):.2f} ms/걸음, grid16 B 의 {float(r['vs_grid16_B']):.3f}배")
single = {r["model"]: float(r["ms_step"]) for r in load_csv(os.path.join(PREP, "prep_speed3_single.csv"))}
print(f"  따로 학습 (같은 프로세스): A {single['A']:.2f}, B {single['B']:.2f} ms/걸음, A/B = {single['A'] / single['B']:.3f}")
for r in load_csv(os.path.join(PREP, "prep_speed3_batched.csv")):
    k, na, nb_ = int(r["K"]), int(r["n_A"]), int(r["n_B"])
    sp = (na * single["A"] + nb_ * single["B"]) / float(r["ms_step"])
    print(f"  묶음 K = {k:2d} (A {na}, B {nb_}): {float(r['ms_step']):.2f} ms/걸음, 배수 {sp:.3f} (CSV {float(r['speedup']):.3f}), "
          f"메모리 {float(r['mem_peak_mib']):.0f} MiB")
m = re.findall(r"(A|B): \|c 차이\| 최대 (\S+), 손실 상대 차이 최대 (\S+)", txt[7])
print(f"  묶음과 따로의 값 비교 (P8 출력, 50걸음, 워밍업 없이 c 도 학습): {m}")
print("    c_end (따로 / 묶음):", re.findall(r"^\s+([AB])\s+0\s+\S+\s+\S+\s+\S+\s+(\S+)\s+(\S+)$", txt[7], flags=re.M))

print("=" * 100)
print("[6] 4단계 시간 다시 계산 (실행 4단계 1,100회, 4~5단계 1,700회, A/B 같은 수)")
s3 = load_csv(os.path.join(RES, "stage3_runs_8d941f680f.csv"))
mean = lambda k, rows: float(np.mean([float(r[k]) for r in rows]))
wall, adam, lbfgs = mean("wall_time", s3), mean("adam_time", s3), mean("lbfgs_time", s3)
other = wall - adam - lbfgs
print(f"  3단계 30회 평균: 실행 {wall:.1f}s = Adam {adam:.1f} + L-BFGS {lbfgs:.1f} + 그 밖 {other:.1f} ({wall / 60:.2f}분)")
for r in load_csv(os.path.join(PREP, "prep_projection.csv")):
    sp = float(r["speedup"])
    per = (adam / sp + lbfgs + other) / 60 if "Adam 만" in r["mode"] else wall / sp / 60
    print(f"  {r['mode']}: 배수 {sp:.3f}, 한 번 {per:.2f}분 (CSV {float(r['per_run_min']):.2f}), 4단계 {1100 * per / 60:.1f}시간, "
          f"4~5단계 {1700 * per / 60:.1f}시간")
runs30 = load_csv(os.path.join(PREP, "prep_long30k_runs_7be2cfa7c5.csv"))
w30 = {f"{r['model']} s{r['training_seed']}": float(r["wall_time"]) for r in runs30}
a30 = {f"{r['model']} s{r['training_seed']}": float(r["adam_time"]) for r in runs30}
l30 = {f"{r['model']} s{r['training_seed']}": float(r["lbfgs_time"]) for r in runs30}
for k in w30:
    print(f"  30,000회 실행 {k}: 실행 {w30[k]:.1f}s ({w30[k] / 60:.1f}분), Adam {a30[k]:.1f}s ({1000 * a30[k] / 30000:.2f} ms/걸음), "
          f"L-BFGS {l30[k]:.1f}s")
s3A = [r for r in s3 if r["model"] == "A"]
s3B = [r for r in s3 if r["model"] == "B"]
sens = {(r["layout"], r["model"]): float(r["ms_step"]) for r in load_csv(os.path.join(PREP, "prep_speed2_sensors.csv"))}
print(f"  같은 세션의 한 걸음 (P7, N_f 10,000): A {sens[('grid16', 'A')]:.2f}, B {sens[('grid16', 'B')]:.2f} ms | "
      f"3단계 평균: A {1000 * mean('adam_time', s3A) / 15000:.2f}, B {1000 * mean('adam_time', s3B) / 15000:.2f} ms")
per_s3_a = (2 * adam + lbfgs + other) / 60
per_s3_b = (np.mean([w30["B s0"], w30["B s1"]]) + w30["A s0"]) / 2 / 60
print(f"  30,000회 한 번 (A/B 같은 수): 3단계 시간에서 Adam 만 2배 {per_s3_a:.2f}분 | 이번에 잰 실행 시간 {per_s3_b:.2f}분")
for name, n in (("4단계 지시서 규모", 1100), ("4~5단계", 1700), ("(R1) seed 2개", 440), ("(R3) nested 빼기", 600),
                ("(R4) R1 + R3", 240), ("첫 묶음: 개수 6 x A/B, seed 0, 배치 L0", 12)):
    print(f"  {name} {n}회: 15,000회 {n * wall / 3600:.1f}시간 | 30,000회 {n * per_s3_a / 60:.1f}~{n * per_s3_b / 60:.1f}시간")

print("=" * 100)
print("[7] 학습률 일정: 30,000회 실행의 앞 15,000회 = '15,000회, 끝 학습률 1e-4' 실행 (S2)")
LR_START, LR_C = 1e-3, 5e-3
g = {"S1 (15,000회, 1e-3 -> 1e-5)": (1e-5 / LR_START) ** (1.0 / 15000),
     "S2 (15,000회, 1e-3 -> 1e-4)": (1e-4 / LR_START) ** (1.0 / 15000),
     "S3 (30,000회, 1e-3 -> 1e-5)": (1e-5 / LR_START) ** (1.0 / 30000)}
for k, v in g.items():
    print(f"  {k}: gamma = {v!r} ({v.hex()})")
gs2, gs3 = g["S2 (15,000회, 1e-3 -> 1e-4)"], g["S3 (30,000회, 1e-3 -> 1e-5)"]
print(f"  S2 와 S3 의 gamma 가 비트 단위로 같음: {gs2 == gs3}")


def lr_after(lr0, gamma, n):
    lr = lr0
    for _ in range(n):
        lr = lr * gamma
    return lr


for n in (5000, 10000, 15000):
    print(f"  {n}걸음 뒤 학습률 (신경망 / c): S2 {lr_after(LR_START, gs2, n)!r} / {lr_after(LR_C, gs2, n)!r} | "
          f"S3 {lr_after(LR_START, gs3, n)!r} / {lr_after(LR_C, gs3, n)!r}")
print(f"  S3 의 30,000걸음 뒤: {lr_after(LR_START, gs3, 30000)!r} | S1 의 15,000걸음 뒤: {lr_after(LR_START, g['S1 (15,000회, 1e-3 -> 1e-5)'], 15000)!r}")
core = src[1].splitlines()
print("  공통 코드에서 epochs_adam 을 쓰는 줄 (학습 길이에 따라 달라지는 것은 gamma, 반복 횟수, 출력, CSV 기록뿐인지):")
for n, line in enumerate(core, 1):
    if "epochs_adam" in line:
        print(f"    {n:4d}: {line.strip()[:150]}")
print("  나머지(초기화 seed, 콜로케이션 난수, 워밍업 2,000회, LR_C, 손실)는 학습 길이와 무관하다. L-BFGS 에서는 c 를 고정한다(LBFGS_FIX_C)")
print("  그래서 같은 GPU, 같은 torch 에서 S2 의 c_raw 는 30,000회 실행의 c(15,000) 과 같아야 한다 [추론, 코드에서]. GPU 결정론은 2, 3단계에서 확인")

print("=" * 100)
print("[8] 학습 길이 점검: 비교 표와 실행 전에 정한 판단")
comp = {r["run"]: r for r in load_csv(os.path.join(PREP, "prep_long30k_compare.csv"))}
SD_B = 0.002923596625451407
sdB3 = float(np.std([float(r["c_raw"]) for r in s3 if r["model"] == "B" and r["c_param"] == "exp"], ddof=1))
print(f"  3단계 B (exp) seed 5개 c_raw 표준편차 {sdB3:.10f} (노트북 P4 의 기준값 {SD_B:.10f}, 상대 차이 {abs(sdB3 - SD_B) / SD_B:.1e})")
for k, r in comp.items():
    dc = float(r["c_raw_30k"]) - float(r["c_raw_15k"])
    print(f"  {k}: c_raw {float(r['c_raw_15k']):.6f} -> {float(r['c_raw_30k']):.6f}, Δc {dc:+.6f} ({dc / SD_B:+.2f} SD) | "
          f"E_c {float(r['E_c_15k']):.3f}% -> {float(r['E_c_30k']):.3f}% | 파동장 {float(r['relL2_15k']):.4f} -> "
          f"{float(r['relL2_30k']):.4f} | 상태 {r['status']} 표시 '{r['flags']}' | 마지막 10% 변화 {float(r['drift_last10_30k']):.6f} "
          f"| Adam {float(r['adam_min']):.2f}분")
dB = [float(comp[k]["c_raw_30k"]) - float(comp[k]["c_raw_15k"]) for k in ("B s0", "B s1")]
if all(abs(d) <= SD_B for d in dB):
    verdict = "15,000회에서 거의 멈춤"
elif all(d < -SD_B for d in dB):
    verdict = "0.8 쪽으로 더 움직임 -> 4단계 학습 길이를 다시 정함"
else:
    verdict = "판단 보류"
print(f"  실행 전에 정한 기준으로 다시 판단: {verdict} (B 의 Δc {dB[0]:+.4f}, {dB[1]:+.4f}, 기준 {SD_B:.4f})")
for r in runs30:
    k = f"{r['model']} s{r['training_seed']}"
    print(f"  {k} 30,000회의 다른 값: 초기 변위 오차 {float(r['initial_displacement_error']):.4f}, E_v {float(r['initial_velocity_error']):.4f}, "
          f"센서 손실/잡음 분산 {float(r['data_misfit_ratio']):.3f}, c 최소 {float(r['c_min_during']):.6f}, 부호 바뀜 {r['sign_flips']}, "
          f"학습 마지막 PDE {float(r['train_pde_last']):.3e}, 센서 {float(r['train_data_last']):.3e}")
    q = next(x for x in s3 if x["model"] == r["model"] and x["training_seed"] == r["training_seed"] and x["c_param"] == "exp")
    print(f"     (15,000회: 초기 변위 오차 {float(q['initial_displacement_error']):.4f}, E_v {float(q['initial_velocity_error']):.4f}, "
          f"센서 손실/잡음 분산 {float(q['data_misfit_ratio']):.3f}, 학습 마지막 PDE {float(q['train_pde_last']):.3e})")

print("=" * 100)
print("[9] c 의 중간값: 30,000회에서도 c 가 계속 줄었는가")
ck = load_csv(os.path.join(PREP, "prep_long30k_c_checkpoints.csv"))
for r in ck:
    steps = [s for s in (2000, 5000, 10000, 15000, 20000, 25000, 30000) if r[f"c_{s}"] != ""]
    vals = [float(r[f"c_{s}"]) for s in steps]
    print(f"  {r['run']} {r['adam']}: " + ", ".join(f"{s}: {v:.5f}" for s, v in zip(steps, vals)))
    if r["adam"] == "30k":
        dif = [(steps[i], vals[i] - vals[i - 1]) for i in range(3, len(steps))]
        print("     5,000회마다 변화 (10k 부터): " + ", ".join(f"~{s}: {d:+.5f}" for s, d in dif)
              + " | 연속 변화의 비: " + ", ".join(f"{dif[i][1] / dif[i - 1][1]:.2f}" for i in range(1, len(dif))))
        print(f"     마지막 1/3 (20,000 -> 30,000) 변화 {vals[-1] - vals[steps.index(20000)]:+.5f}, "
              f"마지막 5,000회 {vals[-1] - vals[-2]:+.5f} (B seed SD 의 {abs(vals[-1] - vals[-2]) / SD_B:.2f}배)")
    else:
        print(f"     마지막 1/3 (10,000 -> 15,000) 변화 {vals[-1] - vals[steps.index(10000)]:+.5f}")
lg = load_csv(os.path.join(PREP, "prep_long30k_log500.csv"))
for run in ("B s0", "B s1", "A s0"):
    rr = {int(r["adam_steps_done"]): float(r["c_4dp"]) for r in lg if r["run"] == run}
    pick = [13501, 15001, 20001, 25001, 27001, 30000]
    print(f"  500걸음 기록 {run}: " + ", ".join(f"{s}: {rr[s]:.4f}" for s in pick)
          + f" | 13,501 -> 15,001 변화 {rr[15001] - rr[13501]:+.4f} (S2 의 마지막 10% 에 해당)")

print("=" * 100)
print("[10] 세 일정의 c 비교 (S1 = 3단계, S2 = 30,000회 실행의 15,000걸음, S3 = 30,000회)")
cS = {}
for r in ck:
    if r["adam"] == "30k":
        cS[r["run"]] = dict(S2=float(r["c_15000"]), S3=float(r["c_30000"]))
for k, r in comp.items():
    cS[k]["S1"] = float(r["c_raw_15k"])
    assert cS[k]["S3"] == float(r["c_raw_30k"]), k
for k in ("B s0", "B s1", "A s0"):
    v = cS[k]
    print(f"  {k}: " + " | ".join(f"{s} c {v[s]:.6f}, 부호 오차 {100 * (v[s] - C_TRUE) / C_TRUE:+.3f}%, E_c {100 * abs(v[s] - C_TRUE) / C_TRUE:.3f}%, "
                                  f"log10 E_c {math.log10(100 * abs(v[s] - C_TRUE) / C_TRUE):+.3f}" for s in ("S1", "S2", "S3")))
    gap13, gap23 = v["S1"] - v["S3"], v["S2"] - v["S3"]
    print(f"     S1 - S3 {gap13:+.5f} ({gap13 / SD_B:.2f} SD), S2 - S3 {gap23:+.5f} ({gap23 / SD_B:.2f} SD), "
          f"S1 -> S3 변화 중 S2 가 이룬 몫 {(v['S1'] - v['S2']) / gap13:.2f}")
logB = np.log10([float(r["E_c"]) for r in s3 if r["model"] == "B" and r["c_param"] == "exp"])
print(f"  3단계 B (exp) seed 간 log10 E_c 표준편차 {logB.std(ddof=1):.3f}")
for k in ("B s0", "B s1"):
    e = {s: math.log10(100 * abs(cS[k][s] - C_TRUE) / C_TRUE) for s in ("S1", "S2", "S3")}
    print(f"  {k}: log10 E_c 의 S3 대비 치우침: S1 {e['S1'] - e['S3']:+.3f} ({(e['S1'] - e['S3']) / logB.std(ddof=1):.1f} SD), "
          f"S2 {e['S2'] - e['S3']:+.3f} ({(e['S2'] - e['S3']) / logB.std(ddof=1):.1f} SD)")
print("  seed 0 의 A - B (같은 seed, 같은 배치):")
for s in ("S1", "S2", "S3"):
    eA = 100 * abs(cS["A s0"][s] - C_TRUE) / C_TRUE
    eB = 100 * abs(cS["B s0"][s] - C_TRUE) / C_TRUE
    print(f"    {s}: E_c A {eA:.3f}%, B {eB:.3f}% -> A - B {eA - eB:+.2f}%p, log10(A/B) {math.log10(eA / eB):+.2f}, "
          f"부호 오차 A {100 * (cS['A s0'][s] - C_TRUE) / C_TRUE:+.3f}%")
