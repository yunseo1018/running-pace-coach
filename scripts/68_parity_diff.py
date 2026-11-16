# -*- coding: utf-8 -*-
"""
수정 전후 변화(내 기록; 사양 docs/preprocess_parity_spec.md 8절). **결과 파일은 저장소 밖에만 쓴다**(개인 기록; 경로는 인자로 받는다).
같은 ZIP에서 가져오기·전처리 선택지를 하나씩 바꿔 가며 과거 월요일 00:00 기준 시점의 예측값이 얼마나 달라지는지 단계별로 분해한다(누적 분해: 순서에 따라 값이 달라질 수 있다).
  V0 옛 기준   : 종료 시각 = Workout 종료−시작, 거리 = 건강 앱, 겹침 처리 없음
  V1 종료 시각 : GPX 점 시각으로 변경
  V2 거리 출처 : GPS 재계산으로 변경(경로가 있는 기록)
  V3 겹침(시각만, 7bb65c8 이후 상태): 시연이 시각 조건만으로 겹침 처리(CSV에 has_loc 열 없음)
  V4 공통 함수(현재) : 가져오기가 연구와 같은 함수로 위치까지 보고 판정(has_loc 열, 5.0~5.5km 후보 판정은 반올림 없는 거리)
B2 계산식·파라미터·범위는 바꾸지 않는다(coach_demo.assess 그대로). 좌표·심박·날짜별 예측값은 출력하지 않는다(집계만).
사용법(저장소 루트): python scripts/68_parity_diff.py --zip <ZIP> --log <predictions_v2.mine.jsonl> --out <저장소 밖>/parity_diff.mine.md [--v1-log <predictions.mine.jsonl>]
"""
import argparse
import csv
import json
import os
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "demo"))
import coach_demo as cd  # noqa: E402
import import_apple_health as ia  # noqa: E402

VARIANTS = [
    ("V0", "옛 기준(종료−시작, 건강 앱 거리, 겹침 처리 없음)", dict(end_basis="workout", dist_src="health", dedup="none"), False),
    ("V1", "종료 시각 기준 변경(→ GPX 점 시각)", dict(end_basis="gpx", dist_src="health", dedup="none"), False),
    ("V2", "거리 출처 변경(→ GPS 재계산)", dict(end_basis="gpx", dist_src="gpx", dedup="none"), False),
    ("V3", "겹침 처리: 시각만(7bb65c8 이후 상태)", dict(end_basis="gpx", dist_src="gpx", dedup="none"), False),
    ("V4", "겹침 처리: 공통 함수(위치까지, 현재)", dict(end_basis="gpx", dist_src="gpx", dedup="common"), True),
]


def run_variant(zip_path, kw, with_loc, tmp, name, now, demo_merge=True):
    rows, st = ia.build_rows(zip_path, **kw)
    cols = ia.COLUMNS if with_loc else ia.COLUMNS[:-1]
    p = Path(tmp) / (name + ".csv")
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows([r if with_loc else r[:-1] for r in rows])
    real = cd.merge_overlapping
    if not demo_merge:
        cd.merge_overlapping = lambda sessions: (sessions, 0, 0, 0)          # V0~V2: 겹침 처리 없음(시연의 겹침 처리를 끈다)
    try:
        sess, notices = cd.load_sessions(str(p), now)
    finally:
        cd.merge_overlapping = real
    return rows, sess, notices


def mondays(sess, now):
    first = min(s["start"] for s in sess)
    d0 = datetime(1970, 1, 1)
    t = d0 + __import__("datetime").timedelta(seconds=first)
    t = (t - __import__("datetime").timedelta(days=t.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    out = []
    cur = (t - d0).total_seconds()
    while cur <= now - 86400:
        out.append(cur)
        cur += 7 * 86400
    return out


def predict_all(sess, asofs, params):
    out = {}
    for a in asofs:
        r = cd.assess(sess, a, params)
        out[a] = r["pred"] if r["eligible"] else None
    return out


def diff_stats(p0, p1, keys):
    both = [k for k in keys if p0[k] is not None and p1[k] is not None]
    d = np.array([abs(p1[k] - p0[k]) for k in both]) if both else np.array([0.0])
    lost = sum(1 for k in keys if p0[k] is not None and p1[k] is None)
    gained = sum(1 for k in keys if p0[k] is None and p1[k] is not None)
    return dict(n_both=len(both), n_changed=int((d > 0.5).sum()) if both else 0, max=float(d.max()), median=float(np.median(d)), lost=lost, gained=gained)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--log", required=True, help="과거 예측 가능 시점을 정하는 로그(predictions_v2.mine.jsonl)")
    ap.add_argument("--v1-log", default=None, help="지난번 첫 로그(predictions.mine.jsonl): 지난번 최대 차이 확인용")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if ia.inside_repo(a.out):
        sys.exit("--out이 저장소 안입니다(개인 기록). 저장소 밖 경로를 지정하세요.")
    now = time.time()
    params = cd.load_params()
    log = [json.loads(l) for l in open(a.log, encoding="utf-8") if l.strip()]
    ref_asofs = [float(x["asof_epoch"]) for x in log if x["status"] == "예측"]
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, label, kw, loc in VARIANTS:
            rows, sess, notices = run_variant(a.zip, kw, loc, tmp, name, now, demo_merge=name not in ("V0", "V1", "V2"))
            res[name] = dict(label=label, n_rows=len(rows), n_sess=len(sess), n_valid5=sum(1 for s in sess if cd.is_valid_5km(s)), sess=sess, notices=notices)
    grid = mondays(res["V4"]["sess"], now)
    for name in res:
        res[name]["pred_grid"] = predict_all(res[name]["sess"], grid, params)
        res[name]["pred_ref"] = {k: res[name]["pred_grid"].get(k) if k in res[name]["pred_grid"] else predict_all(res[name]["sess"], [k], params)[k] for k in ref_asofs}
    L = []
    P = L.append
    P("# 수정 전후 변화 (내 기록, 저장소 밖 · 커밋 금지)")
    P("")
    P("같은 ZIP에서 선택지를 하나씩 바꿔 예측값(초)의 변화를 단계별로 분해했다(누적 분해, 순서에 따라 값이 달라질 수 있음). B2 계산식·파라미터·범위는 그대로이며 날짜별 예측값·좌표·심박은 싣지 않았다. 기준 시점 = 과거 월요일 00:00(start_time 원값 기준, 시각 기준 미확인) %d개, "
      "그중 \"과거 예측 가능 시점\" = 이전 로그(`--log`)에서 예측이 가능했던 %d개." % (len(grid), len(ref_asofs)))
    P("")
    P("## 1. 변형별 요약")
    P("")
    P("| 변형 | 내용 | CSV 달리기 | 시연이 쓰는 세션 | 유효 5km(적격) | 예측 가능 시점(월요일 %d개 중) | 예측 가능 시점(과거 21개 로그 시점 중) |" % len(grid))
    P("|---|---|---|---|---|---|---|")
    for name, *_ in VARIANTS:
        r = res[name]
        P("| %s | %s | %d | %d | %d | %d | %d |" % (name, r["label"], r["n_rows"], r["n_sess"], r["n_valid5"], sum(1 for v in r["pred_grid"].values() if v is not None), sum(1 for v in r["pred_ref"].values() if v is not None)))
    P("")
    P("- 제거된 세션 수(겹침 처리로 1건으로 센 기록): V3(시각만) %d건, V4(공통 함수) %d건(둘 다 가져온 달리기 %d개에서). 두 방법이 같은 수를 제거하는지, 다르다면 공통 함수가 시작 좌표 50m까지 보고 위치가 다르면 별개로 두기 때문인지는 위 표의 세션 수로 확인한다." % (
        res["V2"]["n_rows"] - res["V3"]["n_sess"], res["V2"]["n_rows"] - res["V4"]["n_sess"], res["V2"]["n_rows"]))
    P("")
    P("## 2. 현재(V3, 7bb65c8 이후) → 공통 함수 적용 후(V4)")
    P("")
    for lab, keys in (("과거 예측 가능 21개 시점(로그)", ref_asofs), ("월요일 전체", grid)):
        d = diff_stats(res["V3"]["pred_ref"] if keys is ref_asofs else res["V3"]["pred_grid"], res["V4"]["pred_ref"] if keys is ref_asofs else res["V4"]["pred_grid"], keys)
        P("- %s: 두 상태에서 모두 예측 가능한 시점 %d개 중 값이 바뀐 시점 %d개, 변화 최대 %.1f초 · 중앙값 %.1f초. V3에서만 예측 가능 %d개, V4에서만 예측 가능 %d개." % (lab, d["n_both"], d["n_changed"], d["max"], d["median"], d["lost"], d["gained"]))
    P("")
    P("## 3. 최대 차이의 단계별 분해 (V0 → V4 누적)")
    P("")
    P("| 단계 | 바꾼 것 | 예측 가능 시점(21개 로그 시점) 중 값이 바뀐 시점 | 변화 최대(초) | 변화 중앙값(초) | 예측 가능성이 바뀐 시점(잃음/얻음) | 월요일 전체: 값이 바뀐 시점 · 최대(초) |")
    P("|---|---|---|---|---|---|---|")
    chain = ["V0", "V1", "V2", "V3", "V4"]
    for x, y in zip(chain, chain[1:]):
        d = diff_stats(res[x]["pred_ref"], res[y]["pred_ref"], ref_asofs)
        g = diff_stats(res[x]["pred_grid"], res[y]["pred_grid"], grid)
        P("| %s → %s | %s | %d / %d | %.1f | %.1f | %d / %d | %d · %.1f |" % (x, y, res[y]["label"], d["n_changed"], d["n_both"], d["max"], d["median"], d["lost"], d["gained"], g["n_changed"], g["max"]))
    d = diff_stats(res["V0"]["pred_ref"], res["V4"]["pred_ref"], ref_asofs)
    g = diff_stats(res["V0"]["pred_grid"], res["V4"]["pred_grid"], grid)
    P("| **V0 → V4 합계** | 세 변경 전체 | %d / %d | %.1f | %.1f | %d / %d | %d · %.1f |" % (d["n_changed"], d["n_both"], d["max"], d["median"], d["lost"], d["gained"], g["n_changed"], g["max"]))
    P("")
    P("- 단계별 최대 변화는 단계마다 다른 시점에서 나올 수 있어 합과 같지 않다. 값이 바뀐 시점 수는 두 단계 값의 차이가 0.5초를 넘는 시점을 센다.")
    if a.v1_log:
        l1 = {round(float(x["asof_epoch"])): x for x in (json.loads(l) for l in open(a.v1_log, encoding="utf-8") if l.strip())}
        l2 = {round(float(x["asof_epoch"])): x for x in log}
        dd = [abs(l2[k]["pred_sec"] - l1[k]["pred_sec"]) for k in l1 if k in l2 and l1[k]["pred_sec"] is not None and l2[k]["pred_sec"] is not None]
        P("- 참고(지난번 로그 비교): 첫 로그와 두 번째 로그에서 모두 예측이 있는 시점 %d개의 예측 차이는 최대 %.0f초 · 중앙값 %.0f초였다(그때는 이전 ZIP 기준)." % (len(dd), max(dd) if dd else 0, float(np.median(dd)) if dd else 0))
    P("")
    P("## 4. 해석 한계")
    P("")
    P("- 이 비교는 같은 ZIP(새 ZIP)에서 선택지만 바꾼 것이다. V0은 옛 가져오기 규칙을 재현한 근사이며 이전 ZIP·이전 CSV와 같지 않다.")
    P("- 예측값 변화는 입력 기록이 달라진 결과이며 어느 쪽이 더 정확한지를 뜻하지 않는다(정확도는 이 비교로 판정하지 않았다).")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("saved", a.out)
    for l in L:
        print(l)


if __name__ == "__main__":
    for _st in (sys.stdout, sys.stderr):
        if hasattr(_st, "reconfigure"):
            _st.reconfigure(encoding="utf-8")
    main()
