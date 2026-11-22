# -*- coding: utf-8 -*-
"""
거리 차이 표시 기록 점검과 '전체 포함 vs 품질 조건 적용' 비교(교수 피드백 11/17 C-4·C-5; 사양 docs/followup_1117_spec.md). 읽기 전용, 새 모형·새 예측 없음.
입력: import가 만든 CSV(dist_diff_pct·dist_flag 열 포함, 저장소 밖), 예측 로그(저장소 밖; 과거 예측 가능 시점(후향 점검)의 기준 시점만 읽음).
날짜·좌표·ID는 출력하지 않고 번호와 거리·개수만 적는다.
1) dist_flag=1 기록마다: 두 거리 기준 5km 적격 여부, t5 유무, 이 기록을 빼면 과거 시점 예측(자격·예측값·범위)과 정답 연결이 몇 개 바뀌는지(영향 확인이며 제외 규칙이 아님), 정답 기록으로 쓰이는지.
2) |차이 %| 상위 2건이 건강 앱 거리 기준이었다면 5km 후보였는지.
3) 제외는 측정 품질 기준만: (i) 5.0~5.5km인데 경로가 없어 t5를 계산할 수 없는 기록, (ii) 시간 순서 오류(coach_demo.load_sessions가 이미 제외·안내). 차이의 크기만으로 제외하지 않는다.
   "전체 포함"과 "(i) 적용"의 상태·예측값·범위·정답 연결이 바뀐 시점 수를 센다. 잘못 연결된 세션·단위 오류를 판별하는 규칙은 이 자료에 없다(해당 규칙 없음).
사용법(저장소 루트): python scripts/69_quality_compare.py --csv <runs CSV> --log <predictions 로그> [--write]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demo"))
import coach_demo as cd  # noqa: E402

OUT = ROOT / "docs" / "distance_diff_display_results.md"
BEGIN, END = "<!-- flag-quality:begin -->", "<!-- flag-quality:end -->"
KM_LO, KM_HI = cd.KM_LO, cd.KM_HI


def snapshot(sessions, asof, params, now):
    r = cd.assess(sessions, asof, params)
    fb = cd.find_actual(sessions, asof, now)
    act = fb["actual"]["start"] if fb["actual"] else None
    if not r["eligible"]:
        return ("입력 부족", None, None, None, act)
    return ("예측", int(round(r["pred"])), int(round(r["lo"])), int(round(r["hi"])), act)


def read_rows(csv_path):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def build(csv_path, log_path):
    now = time.time()
    params = cd.load_params()
    sessions, _n = cd.load_sessions(csv_path, now)
    rows = read_rows(csv_path)
    by_start = {}
    for r in rows:
        by_start[cd.parse_time(r["start_time"])] = r
    entries = cd.load_log(log_path)
    asofs = sorted({float(e["asof_epoch"]) for e in entries if e["status"] == cd.LOG_STATUS_OK and e["kind"] == "후향 점검"})
    base = {a: snapshot(sessions, a, params, now) for a in asofs}
    out = ["대상: CSV %d행(중복 처리 후), 과거 예측 가능 시점 %d개(저장된 예측 로그의 후향 점검 시점)." % (len(sessions), len(asofs)), ""]

    # 1) dist_flag=1 기록
    flagged = [s for s in sessions if s.get("dist_flag")]
    out += ["### 1. 거리 차이 표시(dist_flag = 1) 기록", "",
            "정의: 5km 적격 판정(5.0~5.5km)이 건강 앱 거리와 GPS 재계산 거리에서 서로 다름(결과의 좋고 나쁨과 무관, 숫자 임계값 없음). 경로가 있는 기록 %d개 중 **%d개**가 표시 대상이다." % (sum(1 for r in rows if r.get("dist_flag") in ("0", "1")), len(flagged)), "",
            "| 번호 | 건강 앱 거리(km) | GPS 재계산(km) | 차이 %% | 건강 앱 기준 5km 적격 | GPS 기준 5km 적격 | t5(GPS 기준, CSV) | 빼면 예측·범위·자격·정답 연결이 바뀌는 시점(/%d) | 정답 기록으로 쓰인 시점 |" % len(asofs), "|---|---|---|---|---|---|---|---|---|"]
    for i, s in enumerate(sorted(flagged, key=lambda s: s["start"]), start=1):
        r = by_start[s["start"]]
        h, g = float(r["distance_km_health"]), float(r["distance_km"])
        rest = [x for x in sessions if x is not s]
        changed = sum(1 for a in asofs if snapshot(rest, a, params, now) != base[a])
        as_actual = sum(1 for a in asofs if base[a][4] == s["start"])
        out.append("| %d | %.3f | %.3f | %+.1f%% | %s | %s | %s | %d | %d |" % (i, h, g, float(r["dist_diff_pct"]), "예" if KM_LO <= h <= KM_HI else "아니오", "예" if KM_LO <= g <= KM_HI else "아니오",
                                                                              "있음" if r["t5_sec"] else "비어 있음", changed, as_actual))
    out += ["", "빼면 바뀌는 시점은 **영향 확인**이며 제외 규칙이 아니다(표시 기록은 예측·결과에서 빼지 않는다). 21개 시점은 한 사람의 같은 기록에 대한 **한 입력의 민감도이며 독립 21건이 아니다**. 어느 거리가 맞는지는 이 자료로 알 수 없다.", ""]

    # 2) 상위 2건
    top = sorted((r for r in rows if r.get("dist_diff_pct")), key=lambda r: -abs(float(r["dist_diff_pct"])))[:2]
    out += ["### 2. |차이 %| 상위 2건이 건강 앱 거리 기준이었다면 5km 후보였는지", "", "| 상위 | 건강 앱 거리(km) | GPS 재계산(km) | 차이 % | 건강 앱 기준 5km 후보 | GPS 기준 5km 후보 | dist_flag |", "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(top, start=1):
        h, g = float(r["distance_km_health"]), float(r["distance_km"])
        out.append("| %d | %.3f | %.3f | %+.1f%% | %s | %s | %s |" % (i, h, g, float(r["dist_diff_pct"]), "예" if KM_LO <= h <= KM_HI else "아니오", "예" if KM_LO <= g <= KM_HI else "아니오", r["dist_flag"]))
    out += ["", "두 건 모두 어느 거리 기준으로도 5.0~5.5km가 아니므로 5km 후보가 아니고 `dist_flag`는 0이다. 차이가 커도 5km 적격 판정에는 영향이 없어 표시 대상이 아니다(제외하지도 않는다).", ""]

    # 3) 품질 조건
    def quality_ok(s):
        return not (KM_LO <= s["km"] <= KM_HI and s["t5"] is None and s["stop"] is None)       # (i) 5km 후보인데 경로가 없어 t5를 계산할 수 없는 기록
    q_sessions = [s for s in sessions if quality_ok(s)]
    n_drop = len(sessions) - len(q_sessions)
    diff_state = diff_pred = diff_range = diff_actual = 0
    for a in asofs:
        b, q = base[a], snapshot(q_sessions, a, params, now)
        diff_state += b[0] != q[0]
        diff_pred += b[1] != q[1]
        diff_range += (b[2], b[3]) != (q[2], q[3])
        diff_actual += b[4] != q[4]
    n_pred_all = sum(1 for a in asofs if base[a][0] == "예측")
    n_pred_q = sum(1 for a in asofs if snapshot(q_sessions, a, params, now)[0] == "예측")
    out += ["### 3. 전체 포함 vs 품질 조건 적용", "",
            "품질 조건(측정 품질만): (i) 5.0~5.5km인데 경로가 없어 t5를 계산할 수 없는 기록 제외(**%d개**), (ii) 시간 순서 오류는 `coach_demo.load_sessions`가 이미 제외·안내하므로 입력 단계에서 0개가 남는다. 잘못 연결된 세션·단위 오류를 판별하는 규칙은 이 자료에 없다(해당 규칙 없음). 차이 %%의 크기로는 제외하지 않았다." % n_drop, "",
            "| 항목 | 전체 포함 | 품질 조건 적용 | 바뀐 시점 수 (/%d) |" % len(asofs), "|---|---|---|---|",
            "| 예측이 나온 시점 수 | %d | %d | %d (상태) |" % (n_pred_all, n_pred_q, diff_state),
            "| 예측값(초)이 달라진 시점 수 | - | - | %d |" % diff_pred,
            "| 명목 80%% 범위가 달라진 시점 수 | - | - | %d |" % diff_range,
            "| 연결되는 정답 기록이 달라진 시점 수 | - | - | %d |" % diff_actual, "",
            "해석 한계: 21개 시점은 한 사람의 기록이며 일반화 근거가 아니다. 이 비교는 처리 규칙이 결과에 미치는 영향을 확인한 것이고 어느 쪽이 더 정확한지를 뜻하지 않는다."]
    return "\n".join(out)


def write_block(text):
    doc = OUT.read_text(encoding="utf-8") if OUT.exists() else "# 거리 차이 표시 결과 (집계만, 날짜·좌표 없음)\n"
    block = BEGIN + "\n\n## 표시 기록 점검과 품질 조건 비교(`scripts/69_quality_compare.py`)\n\n" + text + "\n\n" + END
    if BEGIN in doc:
        i, j = doc.index(BEGIN), doc.index(END) + len(END)
        doc = doc[:i] + block + doc[j:]
    else:
        doc = doc.rstrip("\n") + "\n\n" + block + "\n"
    OUT.write_text(doc, encoding="utf-8", newline="\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    text = build(a.csv, a.log)
    print(text)
    if a.write:
        write_block(text)
        print("\n쓴 곳: " + str(OUT.relative_to(ROOT)))
    return 0


if __name__ == "__main__":
    for _st in (sys.stdout, sys.stderr):
        if hasattr(_st, "reconfigure"):
            _st.reconfigure(encoding="utf-8")
    sys.exit(main())
