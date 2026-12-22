"""프로세스 2개로 나눠 돌린 결과가 프로세스 1개로 돌린 결과와 같은지 본다 (docs/ic_layout/local/run_local.py --worker).

비교: 시험 폴더(--test)의 results.csv 의 줄마다, 기준 폴더(--ref)의 results.csv 에서 같은 experiment_id 와 설정 해시의 줄을 찾아
  - 시간 열(training_time, adam_time, lbfgs_time, wall_time, timestamp)을 뺀 모든 열을 CSV 글자 그대로 비교한다
  - histories/<id>__<hash>.npz 의 모든 배열을 비트 단위로 비교한다 (dtype, 모양, 값. NaN 도 같은 자리면 같다고 본다)
또 시험 폴더에서 같은 실행이 두 번 기록되지 않았는지, 실패(error) 줄이 없는지, 프로세스별 로그에서 몫이 겹치지 않는지 본다.
시간: 같은 실행의 wall_time 을 기준(프로세스 1개)과 시험(프로세스 2개)에서 비교하고, 처리량 배수를 어림한다.

사용 예
  python docs/ic_layout/checks/stage4_two_process_check.py --ref C:/PINNS/pinn_ic_layout --test C:/PINNS/pinn_ic_layout_test_2proc
"""
import argparse
import csv
import glob
import os
import re
import statistics as st
import sys

import numpy as np

TIME_COLS = ("training_time", "adam_time", "lbfgs_time", "wall_time", "timestamp")


def read_rows(folder):
    with open(os.path.join(folder, "results.csv"), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def npz_equal(p1, p2):
    a, b = np.load(p1), np.load(p2)
    if sorted(a.files) != sorted(b.files):
        return False, f"배열 이름 다름 {sorted(a.files)} / {sorted(b.files)}"
    for k in a.files:
        x, y = a[k], b[k]
        if x.dtype != y.dtype or x.shape != y.shape:
            return False, f"{k}: dtype/모양 다름 {x.dtype}{x.shape} / {y.dtype}{y.shape}"
        if x.tobytes() != y.tobytes():
            n = int(np.sum(x.reshape(-1).view(np.uint8) != y.reshape(-1).view(np.uint8)))
            return False, f"{k}: 바이트 {n}개 다름"
    return True, f"배열 {len(a.files)}개 모두 같음"


def worker_shares(folder):
    """프로세스별 로그에서 '남은 것' 목록(실행할 experiment_id)을 읽는다."""
    shares = {}
    for p in sorted(glob.glob(os.path.join(folder, "local_logs", "run_*_w*of*.log"))):
        w = re.search(r"_w(\d+)of(\d+)\.log$", p).group(0)
        ids, on = [], False
        with open(p, encoding="utf-8") as f:
            for line in f:
                if "이 프로세스의 몫" in line:
                    on = True
                    continue
                if on:
                    m = re.match(r"^\s{2}\S+\s+\S+\s+(\S+)\s*$", line)
                    if m:
                        ids.append(m.group(1))
                    else:
                        on = False
        shares[os.path.basename(p)] = ids
    return shares


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="프로세스 1개로 돌린 결과 폴더")
    ap.add_argument("--test", required=True, help="프로세스 2개로 돌린 결과 폴더")
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass

    ref = {(r["experiment_id"], r["config_hash"]): r for r in read_rows(a.ref)
           if not r["convergence_status"].startswith("error")}
    test = read_rows(a.test)
    keys = [(r["experiment_id"], r["config_hash"]) for r in test]
    print(f"[시험 폴더] {a.test}: {len(test)}줄, 실행 {len(set(keys))}개")
    dup = sorted({k for k in keys if keys.count(k) > 1})
    err = [r["experiment_id"] for r in test if r["convergence_status"].startswith("error")]
    print(f"  같은 실행이 두 번 기록됨: {len(dup)}개 {dup if dup else ''}")
    print(f"  실패(error) 줄: {len(err)}개 {err if err else ''}")
    print(f"  GPU: {sorted({r['gpu_name'] for r in test})}, torch {sorted({r['torch_version'] for r in test})}")

    shares = worker_shares(a.test)
    if shares:
        print("[프로세스별 몫] (로그의 '남은 것' 목록)")
        all_ids = []
        for name, ids in shares.items():
            print(f"  {name}: {len(ids)}개")
            all_ids += ids
        print(f"  몫끼리 겹친 실행: {len(all_ids) - len(set(all_ids))}개")
        not_logged = sorted({k[0] for k in keys} - set(all_ids))
        print(f"  results.csv 에 있는데 어느 몫에도 없던 실행: {len(not_logged)}개 {not_logged if not_logged else ''}")

    cols_checked, n_same, n_hist_same, rows_out = None, 0, 0, []
    for r in test:
        k = (r["experiment_id"], r["config_hash"])
        if k not in ref:
            print(f"  [기준 없음] {k[0]}")
            continue
        q = ref[k]
        cols = [c for c in r if c not in TIME_COLS and c in q]
        cols_checked = len(cols)
        diff = [c for c in cols if r[c] != q[c]]
        h = f"{k[0]}__{k[1]}.npz"
        ok_h, msg_h = npz_equal(os.path.join(a.ref, "histories", h), os.path.join(a.test, "histories", h))
        n_same += not diff
        n_hist_same += ok_h
        t1, t2 = float(q["wall_time"]), float(r["wall_time"])
        rows_out.append((k[0], r["model"], not diff, diff, ok_h, msg_h, t1, t2, r["timestamp"]))
    print(f"\n[결과 비교] 시간 열 {len(TIME_COLS)}개를 뺀 열 {cols_checked}개를 CSV 글자 그대로, 학습 기록 npz 를 비트 단위로")
    for eid, model, same, diff, ok_h, msg_h, t1, t2, ts in rows_out:
        print(f"  {eid:<46} 열 {'모두 같음' if same else '다름: ' + ', '.join(diff)} | 기록 {msg_h} | "
              f"wall {t1 / 60:.2f}분 -> {t2 / 60:.2f}분 (x{t2 / t1:.2f}) | 끝 {ts}")
    print(f"  열이 모두 같은 실행: {n_same}/{len(rows_out)}, 학습 기록이 같은 실행: {n_hist_same}/{len(rows_out)}")

    if rows_out:
        ratio = [t2 / t1 for *_, t1, t2, _ in rows_out]
        print(f"\n[시간] 같은 실행의 wall_time 비 (프로세스 2개 / 1개): 평균 {st.mean(ratio):.3f}, "
              f"범위 {min(ratio):.3f} ~ {max(ratio):.3f}")
        print(f"  두 프로세스가 내내 함께 돈다고 보면 처리량은 프로세스 1개의 약 {2 / st.mean(ratio):.2f}배 [추론]")
    ok = rows_out and n_same == len(rows_out) == n_hist_same and not dup and not err
    print(f"\n[판정] {'같음: 프로세스 2개로 나눠도 결과가 프로세스 1개와 같다' if ok else '다름 또는 문제 있음: 위를 보세요'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
