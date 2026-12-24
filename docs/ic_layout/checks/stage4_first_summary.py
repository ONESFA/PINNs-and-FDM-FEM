# 4단계 첫 묶음 결과 요약 계산. 보고서(4단계_첫묶음.md)에 쓴 수치를 저장소의 파일에서 다시 계산한다.
# 실행: python stage4_first_summary.py > stage4_first_summary_out.txt   (CPU, 몇 초. 학습은 하지 않는다. numpy 만 쓴다)
# 입력
#   ../../../notebooks/PINNS_inverse_ic_layout.ipynb 의 커밋 8c4f0f8 판 : Colab 에서 실행하고 저장한 4단계 노트북 (출력 포함).
#       git show 로 읽는다. 작업 폴더의 노트북은 그 뒤 다음 묶음(conv_s0)용으로 바뀌었다 (출력 없음)
#   ../results/stage4/stage4_first_runs_1daae0a005.csv : Cell 14 가 출력한 첫 묶음 결과 24행. [2] 에서 노트북 출력과 같은지 본다
#   ../results/stage4/stage4_first_c_log500_1daae0a005.csv : Cell 14 가 출력한 c 경로 (Adam 1걸음과 500걸음마다)
#   ../figures/stage4/*.png : Cell 13 의 그림 3개 (노트북에 저장된 인라인 그림)
#   ../results/stage3_runs_8d941f680f.csv : 판정 기준 LAG_TOL 의 근거 (3단계 Model B 의 seed 간 표준편차)
#   ../results/prep/prep_long30k_c_checkpoints.csv : 준비 시험(격자 16개)의 S2 -> 30k 지연과 비교 ([9])
# CSV 는 csv 모듈과 float() 로 읽는다. float() 는 글자를 정확히 읽는다 (pandas 기본 읽기는 숫자 17개에서 자른다. README "CSV를 읽는 방식")
# timestamp 는 Colab 가상 머신의 시각(UTC)이고 실행이 끝난 때다. 시작 시각 = timestamp - wall_time 으로 계산한다.
import base64, csv, datetime, hashlib, io, json, math, os, re, subprocess
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(HERE, "..", "results")
S4 = os.path.join(RES, "stage4")
FIG = os.path.join(HERE, "..", "figures", "stage4")
NB_REL = "notebooks/PINNS_inverse_ic_layout.ipynb"
SAVED_COMMIT = "8c4f0f8"         # 사용자가 첫 묶음을 Colab 에서 실행하고 저장한 커밋
CODE_COMMIT = "656695e"          # 첫 묶음 노트북을 올린 커밋 (사용자는 이 노트북을 Colab 에서 실행하고 8c4f0f8 로 저장했다)
HASH = "1daae0a005"
C_TRUE = 0.8
LAG_TOL = 0.0058                 # 노트북 Cell 1 의 값 (실행 전에 정함)
COUNTS = [4, 8, 12, 16, 24, 36]
S2, L30 = "full_lr1e-4", "long30k"
K15, K30 = 15000, 30000


def load_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def out_text(cell):
    return "".join("".join(o.get("text", "")) for o in cell.get("outputs", []) if o.get("output_type") == "stream")


def f(x):
    return float(x) if x not in ("", None) else math.nan


nb = json.loads(subprocess.run(["git", "-C", ROOT, "show", f"{SAVED_COMMIT}:{NB_REL}"], capture_output=True,
                               check=True).stdout.decode("utf-8"))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
txt = [out_text(c) for c in code]

print("=" * 100)
print("[1] 노트북 실행 상태")
print("  코드 셀", len(code), "| 실행 번호", [c.get("execution_count") for c in code])
print("  출력 종류", [sorted(Counter(o["output_type"] for o in c.get("outputs", [])).items()) for c in code])
print("  오류 출력 (output_type error) 수:", sum(o["output_type"] == "error" for c in code for o in c.get("outputs", [])))
print("  '[경고]', '[주의]', 'Traceback' 이 있는 출력 줄:",
      [(i + 1, l) for i, t in enumerate(txt) for l in t.splitlines() if "[경고]" in l or "[주의]" in l or "Traceback" in l])
print("  Cell 1 출력 첫 줄:", txt[0].splitlines()[0])
try:
    old = json.loads(subprocess.run(["git", "-C", ROOT, "show", f"{CODE_COMMIT}:{NB_REL}"], capture_output=True,
                                    check=True).stdout.decode("utf-8"))
    same = (len(old["cells"]) == len(nb["cells"])
            and all(a["cell_type"] == b["cell_type"] and "".join(a["source"]) == "".join(b["source"])
                    for a, b in zip(old["cells"], nb["cells"])))
    print(f"  셀 {len(nb['cells'])}개의 종류와 본문이 커밋 {CODE_COMMIT} 의 노트북과 같음: {same} (실행한 코드 = 올린 코드)")
except Exception as e:                                   # git 이 없거나 커밋을 못 찾으면 확인하지 못했다고 적는다
    print(f"  커밋 {CODE_COMMIT} 과의 비교: 확인 못 함 ({type(e).__name__})")
print("  Cell 4:", [l.strip() for l in txt[3].splitlines() if l.startswith("4단계 실행 목록")][0])
print("  Cell 11:", " / ".join(l.strip() for l in txt[10].splitlines()[:4] if l.strip()))
blocks_t4 = {m.group(1): (int(m.group(2)), float(m.group(3)), float(m.group(4))) for m in
             re.finditer(r"^\s*(?:-> )?(\w+)\s+(\d+)회\s+T4 약\s+([\d.]+)시간 \(누적\s+([\d.]+)시간\)", txt[3], flags=re.M)}
print("  Cell 4 묶음별 (실행 수, T4 예상 [시간], 누적):", blocks_t4, "| 실행 수 합", sum(v[0] for v in blocks_t4.values()))

print("=" * 100)
print("[2] 저장소에 옮긴 파일이 노트북 출력과 같은지")
c14 = txt[13]
parts = re.split(r"^----- (.+?) \(CSV\) -----\n", c14, flags=re.M)
files = {"stage4 results (first block)": f"stage4_first_runs_{HASH}.csv",
         "stage4 first block: c every 500 Adam steps": f"stage4_first_c_log500_{HASH}.csv"}
for name, body in zip(parts[1::2], parts[2::2]):
    want = "\n".join(l for l in body.split("\n") if l.strip()) + "\n"
    have = open(os.path.join(S4, files[name]), encoding="utf-8").read()
    print(f"  {files[name]}: Cell 14 출력과 글자까지 같음 {have == want} ({len(list(csv.reader(io.StringIO(have)))) - 1}행)")
    nums = [x for row in list(csv.reader(io.StringIO(have)))[1:] for x in row if re.fullmatch(r"-?\d+\.\d+(e-?\d+)?", x)]
    dig = [len(re.sub(r"\D", "", x.split("e")[0])) for x in nums]
    print(f"    소수 숫자 칸 {len(nums)}개 중 숫자 글자가 17개를 넘는 칸 {sum(d > 17 for d in dig)}개 (최대 {max(dig)}개)."
          " pandas 기본 읽기(17개에서 자름)를 거쳐 다시 쓴 값이면 모두 17개 이하다")
imgs = [base64.b64decode(o["data"]["image/png"]) for o in code[12].get("outputs", [])
        if o.get("output_type") == "display_data" and "image/png" in o.get("data", {})]
for b, fn in zip(imgs, ["stage4_first_c_history.png", "stage4_first_lag.png", "stage4_first_Ec_vs_count.png"]):
    have = open(os.path.join(FIG, fn), "rb").read()
    w, h = int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")
    print(f"  {fn}: Cell 13 의 그림과 바이트까지 같음 {have == b} ({w}x{h}, sha1 {hashlib.sha1(b).hexdigest()[:10]})")
print(f"  Cell 13 의 그림 수 {len(imgs)}")

R = load_csv(os.path.join(S4, f"stage4_first_runs_{HASH}.csv"))
L = load_csv(os.path.join(S4, f"stage4_first_c_log500_{HASH}.csv"))
run = {(int(r["sensor_count"]), r["model"], r["budget"]): r for r in R}
log = defaultdict(dict)
for r in L:
    log[(int(r["sensor_count"]), r["model"], r["budget"])][int(r["step"])] = float(r["c"])

print("=" * 100)
print("[3] 실행 사실")
print("  행", len(R), "| 실행 id 서로 다름", len({r["experiment_id"] for r in R}), "| (개수, 모델, 학습 길이) 짝", len(run))
print("  설정 해시", dict(Counter(r["config_hash"] for r in R)), "| 단계", dict(Counter(r["stage"] for r in R)),
      "| 설계", dict(Counter(r["design"] for r in R)))
print("  학습 seed", dict(Counter(r["training_seed"] for r in R)), "| 데이터 seed", dict(Counter(r["data_seed"] for r in R)),
      "| 잡음", dict(Counter(r["noise"] for r in R)), "| c 매개변수화", dict(Counter(r["c_param"] for r in R)))
print("  배치", sorted({r["layout_key"] for r in R}, key=lambda k: int(re.search(r"\d+", k).group())))
print("  상태", dict(Counter(r["convergence_status"] for r in R)), "| 오류 문장이 있는 행",
      sum(bool(r["error_message"].strip()) for r in R))
print("  표시(flags)", [(r["sensor_count"], r["model"], r["budget"], r["flags"]) for r in R if r["flags"].strip()])
print("  환경", dict(Counter((r["device"], r["gpu_name"], r["torch_version"]) for r in R)))
print("  c_raw == c_adam_end (L-BFGS 는 c 를 고정):", sum(float(r["c_raw"]) == float(r["c_adam_end"]) for r in R), "/", len(R))
print("  c_raw > 0:", sum(float(r["c_raw"]) > 0 for r in R), "| sign_flips", dict(Counter(r["sign_flips"] for r in R)),
      "| c_positive == |c_raw|:", sum(float(r["c_positive"]) == abs(float(r["c_raw"])) for r in R))
print("  E_c = ||c_raw| - 0.8| / 0.8 x 100 과 같음 (차이 1e-12 이하):",
      sum(abs(abs(abs(float(r["c_raw"])) - C_TRUE) / C_TRUE * 100 - float(r["E_c"])) <= 1e-12 for r in R), "/", len(R))
print("  Adam 걸음 수", dict(Counter((r["budget"], r["adam_steps"]) for r in R)), "| c 고정", dict(Counter(r["c_warmup"] for r in R)),
      "| lr_end", dict(Counter((r["budget"], r["lr_end"]) for r in R)))
print("  L-BFGS 평가 수 범위", min(int(r["lbfgs_evals"]) for r in R), "~", max(int(r["lbfgs_evals"]) for r in R))
print("  실행 시간 [분] (wall_time 평균, 최소 ~ 최대) | Adam 평균 | L-BFGS 평균")
mean_min = {}
for b in (S2, L30):
    for m in ("A", "B"):
        g = [r for r in R if r["budget"] == b and r["model"] == m]
        w = [float(r["wall_time"]) / 60 for r in g]
        mean_min[(b, m)] = float(np.mean(w))
        print(f"    {b:12s} {m}: {np.mean(w):6.2f} ({min(w):.2f} ~ {max(w):.2f}), {len(g)}회 | "
              f"{np.mean([float(r['adam_time']) for r in g]) / 60:6.2f} | {np.mean([float(r['lbfgs_time']) for r in g]) / 60:5.2f}")
ends = [(datetime.datetime.fromisoformat(r["timestamp"]), float(r["wall_time"]), r) for r in R]
ends.sort(key=lambda x: x[0])
sessions, prev = [], None
for end, wall, r in ends:
    start = end - datetime.timedelta(seconds=wall)
    if prev is None or (start - prev).total_seconds() > 3600:
        sessions.append([])
    sessions[-1].append((start, end, r))
    prev = end
print("  세션 (실행 사이가 1시간 넘게 빈 곳에서 나눔, UTC. 한국 시각은 +9시간)")
for i, s in enumerate(sessions, 1):
    span = (s[-1][1] - s[0][0]).total_seconds() / 3600
    lab = ", ".join(f"{x[2]['sensor_count']}{x[2]['model']} {'S2' if x[2]['budget'] == S2 else '30k'}" for x in s)
    print(f"    {i}: {s[0][0].isoformat(timespec='seconds')} ~ {s[-1][1].isoformat(timespec='seconds')} "
          f"({span:.2f}시간, {len(s)}회): {lab}")
gaps = [(b[0] - a[1]).total_seconds() for s in sessions for a, b in zip(s, s[1:])]
print(f"  세션 안에서 앞 실행이 끝나고 다음 실행이 시작하기까지 {min(gaps):+.1f} ~ {max(gaps):+.1f}초")
tot = sum(float(r["wall_time"]) for r in R) / 3600
print(f"  wall_time 합 {tot:.2f}시간 | Cell 4 예상 {blocks_t4['first'][1]}시간")

print("=" * 100)
print("[4] 판정 다시 계산")
s3 = [float(r["c_raw"]) for r in load_csv(os.path.join(RES, "stage3_runs_8d941f680f.csv"))
      if r["model"] == "B" and r["c_param"] == "exp" and r["budget"] == "full"]
sd3 = float(np.std(s3, ddof=1))
print(f"  3단계 exp Model B 의 c_raw seed {len(s3)}개 표준편차 {sd3:.6f} -> 2배 {2 * sd3:.6f} | 노트북 LAG_TOL {LAG_TOL}")
rows = []
for n in COUNTS:
    for m in ("A", "B"):
        a, b = run[(n, m, S2)], run[(n, m, L30)]
        la, lb = log[(n, m, S2)], log[(n, m, L30)]
        c2, c3 = float(a["c_raw"]), float(b["c_raw"])
        steps = sorted(la)
        rows.append(dict(n=n, m=m, c2=c2, c3=c3, c3_15=lb[K15], lag=c2 - c3,
                         ok=a["convergence_status"] in ("ok", "lbfgs_restored") and b["convergence_status"] in ("ok", "lbfgs_restored"),
                         same15=c2 == lb[K15], prefix=steps == [s for s in sorted(lb) if s <= K15] and all(la[s] == lb[s] for s in steps),
                         nchk=len(steps), end2=c2 == la[K15], end3=c3 == lb[K30]))
print("  개수 모델   c_S2       c_30k      c_30k(15000)  지연 c_S2-c_30k  |지연|<=기준  S2=30k(15000)  "
      "앞 15000걸음 기록점 모두 같음  c_raw=기록 끝값")
for x in rows:
    print(f"  {x['n']:4d}  {x['m']}   {x['c2']:.6f}  {x['c3']:.6f}  {x['c3_15']:.6f}     {x['lag']:+.6f}        "
          f"{str(abs(x['lag']) <= LAG_TOL):5s}        {str(x['same15']):5s}          {x['prefix']} ({x['nchk']}점)"
          f"               {x['end2'] and x['end3']}")
over = [x for x in rows if abs(x["lag"]) > LAG_TOL]
if not all(x["ok"] for x in rows):
    mine = "판정 보류"
elif not over:
    mine = "기준 충족"
else:
    mine = (f"기준 초과: {len(over)}개 칸이 {LAG_TOL} 보다 큼 [" + ", ".join(f"{x['n']}개 {x['m']} {x['lag']:+.4f}" for x in over)
            + "] -> 결과를 보고하고 학습 길이를 다시 정한다")
nbv = [l.strip() for l in txt[12].splitlines() if l.strip().startswith(("기준 초과", "기준 충족", "판정 보류"))]
print(f"  다시 계산한 판정: {mine}")
print(f"  Cell 13 의 판정: {nbv[0] if nbv else '?'} | 같음 {bool(nbv) and nbv[0] == mine}")
print("  Cell 13 의 같은 계산 확인:", [l.strip() for l in txt[12].splitlines() if l.startswith("[같은 계산 확인]")][0])
print("  (학습 기록 전체는 저장소에 없다. 여기서는 500걸음마다의 기록점으로 다시 본다)")
print(f"  |지연| 최대 (A) {max(abs(x['lag']) for x in rows if x['m'] == 'A'):.6f}, "
      f"(B, 12개 이상) {max(abs(x['lag']) for x in rows if x['m'] == 'B' and x['n'] >= 12):.6f}")

print("=" * 100)
print("[5] 개수별 결과 (배치 1개, seed 1개. 통계가 아니다)")
cols = [("E_c", "E_c[%]", "{:8.3f}"), ("relative_L2_error", "파동장", "{:6.3f}"),
        ("initial_displacement_error", "초기변위", "{:6.3f}"), ("initial_velocity_error", "E_v", "{:6.3f}"),
        ("initial_velocity_rms", "v0 RMS", "{:7.3f}"), ("PDE_loss", "PDE", "{:9.2e}"), ("observation_loss", "관측", "{:9.2e}"),
        ("data_misfit_ratio", "손실/잡음", "{:5.2f}"), ("c_min_during", "c 최소", "{:7.4f}")]
print("  개수 모델 학습길이  c_raw     " + "  ".join(h for _, h, _ in cols))
for n in COUNTS:
    for m in ("A", "B"):
        for b in (S2, L30):
            r = run[(n, m, b)]
            print(f"  {n:4d}  {m}   {'S2 ' if b == S2 else '30k'}     {float(r['c_raw']):.5f}  "
                  + "  ".join(fm.format(f(r[c])) for c, _, fm in cols))
print("  A - B 의 E_c [%p] (같은 배치, 같은 seed)")
print("  개수   S2       30k      30k - S2")
for n in COUNTS:
    d2 = f(run[(n, "A", S2)]["E_c"]) - f(run[(n, "B", S2)]["E_c"])
    d3 = f(run[(n, "A", L30)]["E_c"]) - f(run[(n, "B", L30)]["E_c"])
    print(f"  {n:4d}  {d2:+.3f}   {d3:+.3f}   {d3 - d2:+.3f}")
print("  S2 -> 30k 의 E_c 변화 [%p]:",
      ", ".join(f"{n}{m} {f(run[(n, m, L30)]['E_c']) - f(run[(n, m, S2)]['E_c']):+.3f}" for n in COUNTS for m in ("A", "B")))

print("=" * 100)
print("[6] c 경로 (500걸음 기록)")
print("  c_change_last_third 가 기록에서 다시 계산한 값과 같음 (S2: c(15000)-c(10000), 30k: c(30000)-c(20000)):",
      sum(f(run[(n, m, S2)]["c_change_last_third"]) == log[(n, m, S2)][K15] - log[(n, m, S2)][10000]
          and f(run[(n, m, L30)]["c_change_last_third"]) == log[(n, m, L30)][K30] - log[(n, m, L30)][20000]
          for n in COUNTS for m in ("A", "B")), "/ 12")
print("  개수 모델  S2: c(15000)-c(10000)  drift_last10 | 30k: c(20000)-c(15000)  c(25000)-c(20000)  c(30000)-c(25000)  "
      "| 지연/(-S2 변화)")
cl3, lags = [], []
for x in rows:
    n, m = x["n"], x["m"]
    l3 = log[(n, m, L30)]
    c_l = f(run[(n, m, S2)]["c_change_last_third"])
    cl3.append(c_l)
    lags.append(x["lag"])
    print(f"  {n:4d}  {m}     {c_l:+.5f}            {f(run[(n, m, S2)]['c_drift_last10']):.5f}     |     {l3[20000] - l3[15000]:+.5f}"
          f"           {l3[25000] - l3[20000]:+.5f}           {l3[30000] - l3[25000]:+.5f}       | {x['lag'] / -c_l:5.2f}")
cl3, lags = np.array(cl3), np.array(lags)
print(f"  상관 (지연, -S2 변화) {np.corrcoef(lags, -cl3)[0, 1]:.3f} (12짝) | 지연/(-S2 변화) {np.min(lags / -cl3):.2f} ~ {np.max(lags / -cl3):.2f}")
big = np.abs(cl3) > 0.0029
print(f"  |S2 변화| > 0.0029 인 짝: {[(x['n'], x['m']) for x, k in zip(rows, big) if k]} | 나머지의 |지연| 최대 "
      f"{np.max(np.abs(lags[~big])):.5f}, |S2 변화| 최대 {np.max(np.abs(cl3[~big])):.5f}")
print("  c 가 0.8 의 어느 쪽에서 다가가는지 (30k, 15000 걸음 이후 기록점):")
for n in COUNTS:
    for m in ("A", "B"):
        l3 = log[(n, m, L30)]
        v = [l3[s] for s in sorted(l3) if s >= K15]
        print(f"    {n:2d}{m}: c(15000) {v[0]:.5f} -> c(30000) {v[-1]:.5f}, "
              f"{'아래' if max(v) < C_TRUE else ('위' if min(v) > C_TRUE else '양쪽')}에 있음, "
              f"500걸음 사이 증가 {sum(b > a for a, b in zip(v, v[1:]))}/{len(v) - 1}")

print("=" * 100)
print("[7] 배치 지표 (L0. 개수마다 배치 하나라 개수의 효과와 배치의 효과를 나눌 수 없다)")
mets = ["S_c", "info_sens_c", "fill_dist", "voronoi_cv", "pos_var", "nn_mean", "pair_mean", "layout_hash"]
print("  개수  " + "  ".join(f"{k:>11s}" for k in mets) + "  4행 같음")
for n in COUNTS:
    g = [run[(n, m, b)] for m in ("A", "B") for b in (S2, L30)]
    same = all(all(r[k] == g[0][k] for k in mets) for r in g)
    print(f"  {n:4d}  " + "  ".join(f"{g[0][k]:>11.11s}" for k in mets) + f"  {same}")

print("=" * 100)
print("[8] 남은 실행과 선택지별 시간 [계산] (첫 묶음에서 잰 평균 시간. 모델 A, B 가 같은 수라 평균을 반씩 섞는다)")
t2 = (mean_min[(S2, "A")] + mean_min[(S2, "B")]) / 2
t3 = (mean_min[(L30, "A")] + mean_min[(L30, "B")]) / 2
total = sum(v[0] for v in blocks_t4.values())
left = total - blocks_t4["first"][0]
print(f"  실행 1회 평균: S2 {t2:.2f}분, 30k {t3:.2f}분 | 4단계 전체 {total}회 중 남은 것 {left}회 (모두 본 실험)")
opts = [("(가) S2 유지, 추가 실행 없음", left, t2),
        ("(나) (가) + 30k: 개수 4, 8 x 배치 L1~L9 x A/B, seed 0", 36, t3),
        ("    같은 것에 개수 12 도 더함", 54, t3),
        ("    (나) 를 seed 5개, 배치 L0~L9 로 (이미 있는 4회 제외)", 2 * 10 * 5 * 2 - 4, t3),
        ("(다) 모두 30k (첫 묶음의 30k 12회를 L0 로 씀)", left, t3),
        ("(마) c 고정 측정: 배치 2개 x A/B x c 값 7개 (S2 와 같은 시간으로 가정)", 2 * 2 * 7, t2)]
for lab, k, t in opts:
    print(f"  {lab}: {k}회 x {t:.2f}분 = {k * t / 60:.1f}시간")
print(f"  참고: Cell 4 의 예상 (실행 전, 첫 묶음 포함 누적) {blocks_t4['nested_s4'][2]:.1f}시간"
      f" -> 첫 묶음 뒤 남은 예상 {sum(v[1] for k, v in blocks_t4.items() if k != 'first'):.1f}시간")
print(f"  (나) 의 36회는 (가) 의 남은 시간의 {36 * t3 / (left * t2) * 100:.1f}% | 첫 묶음 S2 12회 시간 합 "
      f"{sum(float(r['wall_time']) for r in R if r['budget'] == S2) / 3600:.2f}시간")

print("=" * 100)
print("[9] 보고서에 쓴 그 밖의 수치")
print("  30k 실행의 c (500걸음 기록점에서 고름)")
pick = [2000, 2500, 3000, 3500, 4000, 5000, 7500, 10000, 15000, 20000, 25000, 30000]
print("  개수 모델 " + " ".join(f"{s:>7d}" for s in pick) + "  1.3-c(30000)")
for n in COUNTS:
    for m in ("A", "B"):
        l3 = log[(n, m, L30)]
        print(f"  {n:4d}  {m}   " + " ".join(f"{l3[s]:7.4f}" for s in pick) + f"  {1.3 - l3[K30]:.4f}")
print("  12개 이상: c 가 처음 0.8 아래로 내려간 기록점, 그 뒤 기록점이 모두 0.8 아래인지, c_min_during (전체 학습 기록에서)")
for n in COUNTS[2:]:
    for m in ("A", "B"):
        l3 = log[(n, m, L30)]
        st = sorted(l3)
        first = next(s for s in st if l3[s] < C_TRUE)
        print(f"    {n:2d}{m}: {first}걸음, 모두 아래 {max(l3[s] for s in st if s >= first) < C_TRUE}, "
              f"c_min_during {f(run[(n, m, L30)]['c_min_during']):.4f}")
prep = {r["run"] + " " + r["adam"]: r for r in load_csv(os.path.join(RES, "prep", "prep_long30k_c_checkpoints.csv"))}
print("  준비 시험 (격자 16개, Model B) 의 S2 -> 30k 지연 c(15000) - c(30000):",
      ", ".join(f"{k} {float(prep[k + ' 30k']['c_15000']) - float(prep[k + ' 30k']['c_30000']):+.5f}" for k in ("B s0", "B s1")))
pde8 = [f(run[(n, m, S2)]["PDE_loss"]) for n in COUNTS[1:] for m in ("A", "B")]
print(f"  PDE_loss (S2): 4개 A {f(run[(4, 'A', S2)]['PDE_loss']):.2e}, B {f(run[(4, 'B', S2)]['PDE_loss']):.2e} | "
      f"8개 이상 {min(pde8):.2e} ~ {max(pde8):.2e}")
mis = [f(run[(n, m, S2)]["data_misfit_ratio"]) for n in COUNTS[1:] for m in ("A", "B")]
print(f"  센서 손실/잡음 분산 (S2): 4개 A {f(run[(4, 'A', S2)]['data_misfit_ratio']):.3f}, "
      f"B {f(run[(4, 'B', S2)]['data_misfit_ratio']):.3f} | 8개 이상 {min(mis):.3f} ~ {max(mis):.3f}")
print("  E_v = initial_velocity_rms / 2.088 (Cell 3 의 분모) 인지:",
      sum(abs(f(r["initial_velocity_rms"]) / 2.0880 - f(r["initial_velocity_error"])) < 5e-4 for r in R), "/", len(R))
print("  파동장 오차 (relative_L2_error) 가 S2 -> 30k 에서 준 칸:",
      sum(f(run[(n, m, L30)]["relative_L2_error"]) < f(run[(n, m, S2)]["relative_L2_error"]) for n in COUNTS for m in ("A", "B")),
      "/ 12 | 늘어난 칸", [(n, m) for n in COUNTS for m in ("A", "B")
                         if f(run[(n, m, L30)]["relative_L2_error"]) > f(run[(n, m, S2)]["relative_L2_error"])])
print(f"  센서 4개: 1/S_c = {1 / f(run[(4, 'A', S2)]['S_c']):.6f} | |c - 0.8|: "
      + ", ".join(f"{m} {b} {abs(f(run[(4, m, b)]['c_raw']) - C_TRUE):.4f}" for m in ("A", "B") for b in (S2, L30)))
