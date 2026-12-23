# 4단계 첫 묶음: 로컬 PC(RTX 2080)에서 다시 돌린 결과와 T4(Colab) 결과를 비교한다.
# 실행: python stage4_first_local_compare.py [로컬 결과 폴더] > stage4_first_local_compare_out.txt   (CPU, 몇 초. 학습은 하지 않는다)
#   저장소의 파일만으로 돈다. 로컬 결과 폴더(기본 C:\PINNS\pinn_ic_layout)에 학습 기록(histories/*.npz)이 있으면
#   [2] 에서 S2 와 30k 실행의 Adam 앞 15,000걸음 c 경로 전체가 같은지도 본다. 없으면 500걸음 기록점으로만 본다.
# 입력 (저장소)
#   ../results/stage4/stage4_runs_1daae0a005.csv : 로컬 4단계 결과 (Cell 14 저장). 묶음이 끝날 때마다 행이 늘어난다 (ind_s0 뒤 168행).
#     여기서는 첫 묶음 24행과 conv_s0 36행, 모두 60행만 읽는다 (2026-12-23 에 고르는 줄을 더했다. 출력은 그 전과 같다)
#   ../results/stage4/stage4_first_c_log500_1daae0a005_rtx2080.csv : 로컬 첫 묶음 c 경로 (Adam 1걸음과 500걸음마다)
#   ../results/stage4/local_logs/run_*.log : Cell 4 가 출력한 묶음별 실행 수 (남은 시간 계산에 쓴다)
#   ../results/stage4/stage4_first_runs_1daae0a005.csv : T4 첫 묶음 24행 (Cell 14 출력)
#   ../results/stage4/stage4_first_c_log500_1daae0a005.csv : T4 첫 묶음 c 경로 (같은 간격)
#   ../results/stage3_runs_8d941f680f.csv : LAG_TOL 의 근거 (3단계 Model B 의 seed 간 표준편차)
# CSV 는 csv 모듈과 float() 로 읽는다 (README "CSV를 읽는 방식").
# 판정은 노트북 Cell 13 의 first_block_verdict 와 같은 규칙으로 다시 계산한다 (노트북은 실행하지 않는다).
# 로컬 timestamp 는 이 PC 의 시각(한국 시각)이고, T4 timestamp 는 UTC 다. 둘 다 실행이 끝난 때다.
import csv, datetime, glob, math, os, re, sys
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
S4 = os.path.join(RES, "stage4")
LOCAL = sys.argv[1] if len(sys.argv) > 1 else r"C:\PINNS\pinn_ic_layout"
HAVE_NPZ = os.path.isdir(os.path.join(LOCAL, "histories"))
HASH = "1daae0a005"
C_TRUE = 0.8
LAG_TOL = 0.0058                 # 노트북 Cell 1 의 값 (실행 전에 정함)
COUNTS = [4, 8, 12, 16, 24, 36]
S2, L30 = "full_lr1e-4", "long30k"
K15, K30 = 15000, 30000
OK_STATUS = ("ok", "lbfgs_restored")
EST_MIN = {S2: 9.62, L30: 18.47}  # 노트북 Cell 1 의 T4 예상 (실행 1회, 분)


def load_csv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f(x):
    return float(x) if x not in ("", None) else math.nan


def key(r):
    return int(r["sensor_count"]), r["model"], r["budget"]


def lab(k):
    return f"{k[0]:2d}{k[1]} {'S2 ' if k[2] == S2 else '30k'}"


def load_log(path):
    out = defaultdict(dict)
    for r in load_csv(path):
        out[key(r)][int(r["step"])] = float(r["c"])
    return out


T4 = load_csv(os.path.join(S4, f"stage4_first_runs_{HASH}.csv"))
t4 = {key(r): r for r in T4}
first_ids = {r["experiment_id"] for r in T4}
ALL = [r for r in load_csv(os.path.join(S4, f"stage4_runs_{HASH}.csv"))         # 첫 묶음과 conv_s0 의 60행만
       if r["budget"] == L30 or (r["design"] == "independent" and r["layout_key"].endswith("_L0") and r["training_seed"] == "0")]
LOC = [r for r in ALL if r["experiment_id"] in first_ids]
loc = {key(r): r for r in LOC}
T4L = load_log(os.path.join(S4, f"stage4_first_c_log500_{HASH}.csv"))
LL = load_log(os.path.join(S4, f"stage4_first_c_log500_{HASH}_rtx2080.csv"))
KEYS = [(n, m, b) for n in COUNTS for m in ("A", "B") for b in (S2, L30)]


def c_adam(eid):
    p = os.path.join(LOCAL, "histories", f"{eid}__{HASH}.npz")
    if not os.path.exists(p):
        return None
    h = np.load(p)
    return np.asarray(h["c"][: int(h["adam_steps"])], dtype=float)


H = {k: c_adam(r["experiment_id"]) for k, r in loc.items()} if HAVE_NPZ else {}

print("=" * 100)
print("[1] 로컬 첫 묶음 실행 사실")
n_id = len({r["experiment_id"] for r in LOC})
print(f"  로컬 stage4_runs 전체 {len(ALL)}행 중 첫 묶음 실행 id 의 행 {len(LOC)}개 "
      f"(T4 첫 묶음 id {len(T4)}개 중 {n_id}개, 같은 id 가 두 번 이상인 행 {len(LOC) - n_id}개)")
missing = [lab(k) for k in KEYS if k not in loc]
print("  빠진 실행:", missing if missing else "없음")
print("  설정 해시", dict(Counter(r["config_hash"] for r in LOC)), "| 단계", dict(Counter(r["stage"] for r in LOC)))
print("  환경", dict(Counter((r["device"], r["gpu_name"], r["torch_version"]) for r in LOC)))
print("  상태", dict(Counter(r["convergence_status"] for r in LOC)), "| 오류 문장이 있는 행",
      sum(bool(r["error_message"].strip()) for r in LOC))
print("  표시(flags)", [(lab(key(r)), r["flags"]) for r in LOC if r["flags"].strip()] or "없음",
      "| T4 의 표시", [(lab(key(r)), r["flags"]) for r in T4 if r["flags"].strip()] or "없음")
print("  c_raw == c_adam_end (L-BFGS 는 c 를 고정):", sum(f(r["c_raw"]) == f(r["c_adam_end"]) for r in LOC), "/", len(LOC),
      "| c_raw == c 경로 기록의 Adam 마지막 값:", sum(f(r["c_raw"]) == LL[key(r)][int(r["adam_steps"])] for r in LOC), "/", len(LOC))
print("  c_raw > 0:", sum(f(r["c_raw"]) > 0 for r in LOC), "| sign_flips", dict(Counter(r["sign_flips"] for r in LOC)))
print("  E_c = ||c_raw| - 0.8| / 0.8 x 100 과 같음 (차이 1e-12 이하):",
      sum(abs(abs(abs(f(r["c_raw"])) - C_TRUE) / C_TRUE * 100 - f(r["E_c"])) <= 1e-12 for r in LOC), "/", len(LOC))
print("  Adam 걸음 수", dict(Counter((r["budget"], r["adam_steps"]) for r in LOC)), "| c 고정", dict(Counter(r["c_warmup"] for r in LOC)))
print("  배치 해시가 T4 와 같음:", sum(loc[k]["layout_hash"] == t4[k]["layout_hash"] for k in KEYS if k in loc), "/", len(loc),
      "| 배치 지표 info_sens_c 의 |로컬 - T4| 최대",
      f"{max(abs(f(loc[k]['info_sens_c']) - f(t4[k]['info_sens_c'])) for k in KEYS if k in loc):.1e}")

print("=" * 100)
print("[2] 판정 다시 계산 (노트북 Cell 13 의 first_block_verdict 와 같은 규칙)")
s3 = [f(r["c_raw"]) for r in load_csv(os.path.join(RES, "stage3_runs_8d941f680f.csv"))
      if r["model"] == "B" and r["c_param"] == "exp" and r["budget"] == "full"]
SD3 = float(np.std(s3, ddof=1))
print(f"  3단계 exp Model B 의 c_raw seed {len(s3)}개 표준편차 {SD3:.6f} -> 2배 {2 * SD3:.6f} | LAG_TOL {LAG_TOL}")
rows = []
for n in COUNTS:
    for m in ("A", "B"):
        a, b = loc.get((n, m, S2)), loc.get((n, m, L30))
        l2, l3 = LL[(n, m, S2)], LL[(n, m, L30)]
        ta, tb = t4[(n, m, S2)], t4[(n, m, L30)]
        x = dict(n=n, m=m)
        x["ok"] = bool(a and b and a["convergence_status"] in OK_STATUS and b["convergence_status"] in OK_STATUS)
        x["ok_t4"] = ta["convergence_status"] in OK_STATUS and tb["convergence_status"] in OK_STATUS
        x["c2"] = f(a["c_raw"]) if a else math.nan
        x["c3"] = f(b["c_raw"]) if b else math.nan
        x["c3_15"] = l3.get(K15, math.nan)
        x["same15"] = x["c2"] == x["c3_15"]
        x["pts"] = len(l2) == len([s for s in l3 if s <= K15]) and all(l2[s] == l3[s] for s in l2)
        h2, h3 = H.get((n, m, S2)), H.get((n, m, L30))
        x["prefix"] = (bool(len(h2) == K15 and len(h3) >= K15 and np.array_equal(h2, h3[:K15]))
                       if h2 is not None and h3 is not None else None)
        x["lag"] = x["c2"] - x["c3"]
        x["lag_t4"] = f(ta["c_raw"]) - f(tb["c_raw"])
        rows.append(x)


def verdict(rows, lag_key, ok_key):
    bad = [x for x in rows if not x[ok_key] or not np.isfinite(x[lag_key])]
    if bad:
        return f"판정 보류: 끝나지 않았거나 실패한 짝 {len(bad)}/{len(rows)}개 [" + ", ".join(f"{x['n']}개 {x['m']}" for x in bad) + "]"
    over = [x for x in rows if abs(x[lag_key]) > LAG_TOL]
    if not over:
        mx = max(rows, key=lambda x: abs(x[lag_key]))
        return (f"기준 충족: 모든 개수에서 Model A, B 의 |c_S2 - c_30k| <= {LAG_TOL} (최대 {abs(mx[lag_key]):.4f}, "
                f"{mx['n']}개 Model {mx['m']}) -> S2 로 계속")
    return (f"기준 초과: {len(over)}개 칸이 {LAG_TOL} 보다 큼 [" + ", ".join(f"{x['n']}개 {x['m']} {x[lag_key]:+.4f}" for x in over)
            + "] -> 결과를 보고하고 학습 길이를 다시 정한다")


print("  개수 모델  c_S2(로컬)  c_30k(로컬)  c_30k(15000)  지연(로컬)  |지연|<=기준  S2=30k(15000)"
      "  |  지연(T4)  |지연|<=기준  지연 차이(로컬-T4)")
for x in rows:
    print(f"  {x['n']:4d}  {x['m']}    {x['c2']:.6f}    {x['c3']:.6f}    {x['c3_15']:.6f}     {x['lag']:+.6f}   "
          f"{str(abs(x['lag']) <= LAG_TOL):5s}        {str(x['same15']):5s}"
          f"          |  {x['lag_t4']:+.6f}   {str(abs(x['lag_t4']) <= LAG_TOL):5s}        {x['lag'] - x['lag_t4']:+.2e}")
print(f"  로컬 판정: {verdict(rows, 'lag', 'ok')}")
print(f"  T4 판정 (같은 규칙, T4 CSV 에서): {verdict(rows, 'lag_t4', 'ok_t4')}")
print(f"  [같은 계산 확인] 로컬: S2 의 c 와 30k 실행의 c({K15}) 이 비트 단위로 같은 짝 {sum(x['same15'] for x in rows)}/{len(rows)}"
      f" | 앞 {K15}걸음의 500걸음 기록점 31개가 모두 같은 짝 {sum(x['pts'] for x in rows)}/{len(rows)}")
if HAVE_NPZ:
    print(f"  학습 기록 전체(npz): Adam {K15}걸음의 c 경로 전체가 같은 짝 {sum(bool(x['prefix']) for x in rows)}/{len(rows)}")
else:
    print("  학습 기록(npz)이 없어 c 경로 전체는 보지 않음")
print(f"  기준 안팎이 T4 와 달라진 칸: {[(x['n'], x['m']) for x in rows if (abs(x['lag']) <= LAG_TOL) != (abs(x['lag_t4']) <= LAG_TOL)] or '없음'}"
      f" | |지연 차이| 최대 {max(abs(x['lag'] - x['lag_t4']) for x in rows):.2e}")

print("=" * 100)
print("[3] 실행별 로컬 - T4 (같은 실행 id, 같은 설정 해시. 값은 로컬에서 T4 를 뺀 것)")
cols = [("c_raw", "c_raw"), ("E_c", "E_c[%p]"), ("relative_L2_error", "파동장"), ("initial_displacement_error", "초기변위"),
        ("initial_velocity_error", "E_v"), ("c_change_last_third", "c끝3분의1"), ("data_misfit_ratio", "손실/잡음")]
print("  실행      c_raw(T4)  c_raw(로컬) " + " ".join(f"{h:>10s}" for _, h in cols) + "  L-BFGS 평가 T4/로컬  상태·표시 같음")
for k in KEYS:
    if k not in loc:
        continue
    a, b = t4[k], loc[k]
    print(f"  {lab(k)}  {f(a['c_raw']):.6f}   {f(b['c_raw']):.6f}  "
          + " ".join(f"{f(b[c]) - f(a[c]):+10.2e}" for c, _ in cols)
          + f"  {a['lbfgs_evals']:>5s}/{b['lbfgs_evals']:<5s}           "
          + f"{a['convergence_status'] == b['convergence_status'] and a['flags'] == b['flags']}")
for b in (S2, L30):
    d = [abs(f(loc[k]["c_raw"]) - f(t4[k]["c_raw"])) for k in KEYS if k in loc and k[2] == b]
    e = [abs(f(loc[k]["E_c"]) - f(t4[k]["E_c"])) for k in KEYS if k in loc and k[2] == b]
    print(f"  {b:12s}: |c_raw 차이| 최대 {max(d):.2e}, 중앙값 {np.median(d):.2e} ({len(d)}회) | 최대 / 3단계 seed 간 표준편차 "
          f"{max(d) / SD3:.4f} | |E_c 차이| 최대 {max(e):.4f}%p")

print("=" * 100)
print("[4] c 경로: 로컬 - T4 의 500걸음 기록점 (같은 걸음의 c 차이)")
show = [1, 2000, 2500, 3000, 5000, 10000, 15000, 20000, 25000, 30000]
print("  실행      처음 달라진 기록점 " + " ".join(f"{s:>9d}" for s in show))
for k in KEYS:
    ll, tl = LL[k], T4L[k]
    st = sorted(s for s in tl if s in ll)
    diff = {s: ll[s] - tl[s] for s in st}
    fd = next((s for s in st if diff[s] != 0.0), None)
    print(f"  {lab(k)}  {str(fd):>8s}          " + " ".join(f"{diff[s]:+9.1e}" if s in diff else " " * 9 for s in show))
print(f"  (c 는 처음 {2000}걸음 동안 1.3 으로 고정이다. 기록점이 500걸음 간격이라, 실제로 처음 달라진 걸음은 그보다 앞일 수 있다)")

print("=" * 100)
print("[5] A - B 의 E_c [%p] (같은 배치, 같은 seed). 배치 1개, seed 1개라 통계가 아니다")
print("  개수    S2 T4    S2 로컬    30k T4   30k 로컬")
for n in COUNTS:
    v = [f(src[(n, "A", b)]["E_c"]) - f(src[(n, "B", b)]["E_c"]) for b in (S2, L30) for src in (t4, loc)]
    print(f"  {n:4d}  " + "  ".join(f"{x:+8.3f}" for x in v))

print("=" * 100)
print("[6] 실행 시간 [분]: 로컬과 T4")
print("  학습 길이   모델 | 로컬 wall 평균 (최소 ~ 최대) | T4 wall 평균 | 로컬/T4 | 로컬 Adam, L-BFGS | T4 Adam, L-BFGS")
mloc, mt4 = {}, {}
for b in (S2, L30):
    for m in ("A", "B"):
        g = [loc[k] for k in KEYS if k in loc and k[1] == m and k[2] == b]
        h = [t4[k] for k in KEYS if k[1] == m and k[2] == b]
        w = [f(r["wall_time"]) / 60 for r in g]
        wt = [f(r["wall_time"]) / 60 for r in h]
        mloc[(b, m)], mt4[(b, m)] = float(np.mean(w)), float(np.mean(wt))
        print(f"  {b:12s} {m} | {np.mean(w):6.2f} ({min(w):.2f} ~ {max(w):.2f}), {len(g)}회      | {np.mean(wt):6.2f}       | "
              f"{np.mean(w) / np.mean(wt):.3f}   | {np.mean([f(r['adam_time']) for r in g]) / 60:5.2f}, "
              f"{np.mean([f(r['lbfgs_time']) for r in g]) / 60:4.2f}       | {np.mean([f(r['adam_time']) for r in h]) / 60:5.2f}, "
              f"{np.mean([f(r['lbfgs_time']) for r in h]) / 60:4.2f}")
tl_, tt_ = sum(f(r["wall_time"]) for r in LOC) / 3600, sum(f(r["wall_time"]) for r in T4) / 3600
print(f"  wall_time 합: 로컬 {tl_:.2f}시간, T4 {tt_:.2f}시간 (로컬/T4 {tl_ / tt_:.3f})")
ends = sorted(((datetime.datetime.fromisoformat(r["timestamp"]), f(r["wall_time"])) for r in LOC), key=lambda x: x[0])
gaps = [((e2 - datetime.timedelta(seconds=w2)) - e1).total_seconds() for (e1, _), (e2, w2) in zip(ends, ends[1:])]
inner = [g for g in gaps if g < 600]
print(f"  실행 사이 (앞 실행이 끝나고 다음 실행이 시작하기까지): {len(inner)}곳 {min(inner):+.1f} ~ {max(inner):+.1f}초, 평균 {np.mean(inner):+.1f}초"
      f" | 10분 넘게 빈 곳 {[(round(g / 60, 1)) for g in gaps if g >= 600]}분 (일시 정지)")
print(f"  첫 실행 시작 {(ends[0][0] - datetime.timedelta(seconds=ends[0][1])).isoformat(timespec='seconds')} ~ 마지막 실행 끝 "
      f"{ends[-1][0].isoformat(timespec='seconds')} (로컬 시각)")

print("=" * 100)
print("[7] 남은 실행과 시간 [계산] (위 로컬 평균. 모델 A, B 가 같은 수라 평균을 반씩 섞는다. 첫 묶음이 끝난 때 기준)")
blocks = {}
for p in sorted(glob.glob(os.path.join(S4, "local_logs", "run_*.log"))):
    txt = open(p, encoding="utf-8", errors="replace").read()
    for mm in re.finditer(r"^\s*(?:-> )?(\w+)\s+(\d+)회\s+T4 약\s+([\d.]+)시간", txt, flags=re.M):
        blocks[mm.group(1)] = int(mm.group(2))
gap_min = float(np.mean(inner)) / 60
t2 = (mloc[(S2, "A")] + mloc[(S2, "B")]) / 2 + gap_min
t3 = (mloc[(L30, "A")] + mloc[(L30, "B")]) / 2 + gap_min
main = sum(v for k, v in blocks.items() if k not in ("first", "conv_s0"))
print(f"  Cell 4 의 묶음 (로그에서 읽음): {blocks} | 합 {sum(blocks.values())}회")
print(f"  실행 1회 (실행 사이 {gap_min * 60:.0f}초 포함): S2 {t2:.2f}분, 30k {t3:.2f}분 | T4 예상 (Cell 1 EST_MIN) S2 {EST_MIN[S2]}분, "
      f"30k {EST_MIN[L30]}분 -> 로컬/T4 예상 S2 {t2 / EST_MIN[S2]:.3f}, 30k {t3 / EST_MIN[L30]:.3f}")
print(f"  conv_s0 {blocks.get('conv_s0', 0)}회 (모두 30k): {blocks.get('conv_s0', 0) * t3 / 60:.1f}시간")
print(f"  본 실험의 남은 묶음 {main}회 (ind_s0 ~ nested_s4): (가) S2 유지 {main * t2 / 60:.1f}시간 ({main * t2 / 60 / 24:.1f}일) | "
      f"(다) 모두 30k {main * t3 / 60:.1f}시간 ({main * t3 / 60 / 24:.1f}일)")
print("  (다) 는 이미 있는 30k 실행(첫 묶음 L0, conv_s0)을 본 실험에 다시 쓰므로 실제로는 그만큼 준다 (stage4_conv_s0_summary.py 의 [8])")
