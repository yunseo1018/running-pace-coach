# -*- coding: utf-8 -*-
"""연구 경로와 시연 경로의 전처리 일치 회귀 테스트(사양 docs/preprocess_parity_spec.md). 합성 Apple 내보내기(XML + GPX)만 쓴다.
`python demo/test_preprocess_parity.py`로 실행(pytest 불필요). numpy/pandas 필요. 연구 자료(data/)가 있으면 연구 파이프라인 결과 보존 점검도 한다.

같은 합성 입력을
  - 연구 경로: 공통 중복 판정(preprocess_common) → 연구의 cum_with_skip·compute_t5 → 42번 build_dataset(직전 기록, m, 달리기 수)
  - 시연 경로: import_apple_health → CSV → coach_demo.load_sessions → assess
에 넣어 유지된 세션, 적격 5km 여부, 보간 5km 시간, 최종 입력값이 같음을 assert한다.
"""
import contextlib
import io
import math
import os
import sys
import tempfile
from datetime import datetime, timedelta
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import coach_demo as cd  # noqa: E402
import import_apple_health as ia  # noqa: E402
import preprocess_common as pc  # noqa: E402
import test_import_apple_health as ti  # noqa: E402

KM_RAD = 1.0 / 6371.0088             # 1km에 해당하는 위도 증가분(rad)
TZ = 9 * 3600                        # +0900
LAT0, LON0 = 37.0, 127.0


def track(total_km, n_steps, start_wall, step_sec=15, lat0=LAT0, lon0=LON0):
    """합성 GPX 문자열: 북쪽으로 일정 속도(총 total_km를 n_steps 구간으로). 시작 시각은 현지 벽시계(start_wall: datetime)이며 GPX는 UTC(−9h)로 쓴다."""
    base = start_wall - timedelta(seconds=TZ)
    d = math.degrees(total_km / n_steps * KM_RAD)
    body = ""
    for i in range(n_steps + 1):
        body += '<trkpt lat="%.10f" lon="%.10f"><time>%sZ</time></trkpt>' % (lat0 + d * i, lon0, (base + timedelta(seconds=i * step_sec)).strftime("%Y-%m-%dT%H:%M:%S"))
    return '<?xml version="1.0"?><gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>%s</trkseg></trk></gpx>' % body


def wk(start_wall, dur_sec, km, src="Apple Watch", route=None):
    end = start_wall + timedelta(seconds=dur_sec)
    fmt = "%Y-%m-%d %H:%M:%S +0900"
    return ti.workout(start_wall.strftime(fmt), end.strftime(fmt), km, src, route, dur=dur_sec / 60.0)


def load_research():
    """연구 모듈(42번: build_dataset 등)과 공통 모듈을 연구 쪽 그대로 가져온다."""
    old = os.getcwd()
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    saved = (sys.stdout, sys.stderr)
    sys.stdout, sys.stderr = io.TextIOWrapper(io.BytesIO(), encoding="utf-8"), io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    try:
        spec = spec_from_file_location("m42", REPO / "42_final_eval_5km.py")
        m42 = module_from_spec(spec)
        sys.modules["m42"] = m42
        spec.loader.exec_module(m42)
    finally:
        sys.stdout, sys.stderr = saved
        os.chdir(old)
    return m42


# ------------------------------------------------------------------ 합성 시나리오
def scenario(t_epoch):
    """기준 시점 t(현지 벽시계 epoch) 직전 28일 안의 합성 기록. 반환: [(라벨, 시작(datetime), 총 km, 걸음 수, 위치 오프셋(경도 도), 경로 있음)]"""
    t = datetime(1970, 1, 1) + timedelta(seconds=t_epoch)

    def at(days, hh=7, mm=0, ss=0):
        return t - timedelta(days=days) + timedelta(hours=hh, seconds=mm * 60 + ss)
    return [
        ("run_5.20", at(20), 5.20, 100, 0.0, True),          # 유효 5km
        ("run_3.00", at(15), 3.00, 80, 0.0, True),
        ("edge_5.0002", at(12), 5.0002, 100, 0.0, True),      # 경계: 5.000km 이상(후보)
        ("edge_4.999", at(10), 4.999, 100, 0.0, True),        # 경계: 5km 미만(후보 아님)
        ("edge_5.4998", at(9), 5.4998, 100, 0.0, True),       # 경계: 5.500km 이하(후보)
        ("edge_5.501", at(8), 5.501, 100, 0.0, True),         # 경계: 5.5km 초과(후보 아님)
        ("edge_5.50004", at(7), 5.50004, 100, 0.0, True),     # 반올림 함정: 소수 3자리로 반올림하면 5.500
        ("place_A", at(5), 3.00, 100, 0.0, True),             # 시간만 겹치고 위치가 다른 기록(둘 다 유지)
        ("place_B", at(5, ss=10), 3.00, 100, 0.01, True),
        ("dup_C", at(3), 5.20, 100, 0.0, True),               # 실제 중복(점이 많은 쪽 유지)
        ("dup_D", at(3, ss=20), 5.20, 60, 0.0, True),
        ("noloc_E", at(2), 5.10, 100, 0.0, True),             # 한쪽 위치 누락(경로 없음 기록은 시각만으로 판정)
        ("noloc_F", at(2, ss=10), 5.10, 0, 0.0, False),
    ]


def build_zip(tmp, items):
    ws, gp = [], {}
    for i, (lab, start, km, n, dlon, route) in enumerate(items):
        if route:
            name = "route_%02d.gpx" % i
            gp[name] = track(km, n, start, step_sec=15 if n >= 80 else 20, lon0=LON0 + dlon)
            dur = n * (15 if n >= 80 else 20)
            ws.append(wk(start, dur, "%.5f" % km, "Apple Watch", name))
        else:
            ws.append(wk(start, 1530, "%.5f" % km, "Nike Run Club"))
    return ti.make_zip(tmp, ws, gp)


def research_path(m42, items, t_epoch):
    """연구 경로: 공통 중복 판정 → 연구 함수로 거리·T5 → 42번 build_dataset. 반환 (유지 라벨 집합, {라벨: (후보, 극단, T5 또는 None)}, 데이터셋 행 dict)."""
    import numpy as np
    import pandas as pd
    mod, parse = ia.load_research()
    recs = []
    for i, (lab, start, km, n, dlon, route) in enumerate(items):
        s_epoch = (start - datetime(1970, 1, 1)).total_seconds()
        if route:
            name_gpx = track(km, n, start, step_sec=15 if n >= 80 else 20, lon0=LON0 + dlon)
            ts, lat, lon = ia.read_gpx(io.BytesIO(name_gpx.encode("utf-8")))
            cum, _ = mod.feas.cum_with_skip(parse, lat, lon, ts)
            recs.append(dict(id=i, lab=lab, start=s_epoch, duration=int(round(ts[-1] - ts[0])), lat=lat[0], lon=lon[0], n_points=len(ts), dist=float(cum[-1]), ts=ts, lat_=lat, lon_=lon))
        else:
            recs.append(dict(id=i, lab=lab, start=s_epoch, duration=1530, lat=None, lon=None, n_points=0, dist=km, ts=None))
    kept, _groups, _n_to = pc.dedup(recs)
    kept_labels = {r["lab"] for r in kept}
    info, rows = {}, []
    t5_by, ext_by = {}, {}
    for r in kept:
        cand = 5.0 <= r["dist"] <= 5.5                                   # 연구의 후보 정의(38번: actual_distance_km.between(5.0, 5.5)), 반올림 없음
        t5 = None
        if cand and r["ts"] is not None:
            t5 = float(mod.compute_t5(parse, {"latitude": r["lat_"], "longitude": r["lon_"], "timestamp": r["ts"]}, r["ts"][0]))
        info[r["lab"]] = (cand, bool(t5 is not None and t5 > 5000.0), t5)
        if t5 is not None:
            t5_by[r["id"]] = t5
            ext_by[r["id"]] = bool(t5 > 5000.0)
        rows.append(dict(user_id=1, session_id=r["id"], start_time=int(r["start"]), duration_sec=int(r["duration"]), actual_distance_km=r["dist"],
                         avg_heart_rate=150.0, avg_pace_sec_per_km=300.0, gender="unknown", merged_count=1, cand=cand))
    # 미래 정답(기준 시점 이후 7일 안 첫 5km 후보): 연구 build_dataset이 행을 만들려면 필요
    ans_start = t_epoch + 2 * 86400 + 7 * 3600
    ans_id = 999
    ans_ts = [ans_start + 15.0 * i for i in range(101)]
    lat_a = [LAT0 + math.degrees(5.2 / 100 * KM_RAD * i) for i in range(101)]
    lon_a = [LON0] * 101
    cum_a, _ = mod.feas.cum_with_skip(parse, lat_a, lon_a, ans_ts)
    t5_by[ans_id] = float(mod.compute_t5(parse, {"latitude": lat_a, "longitude": lon_a, "timestamp": ans_ts}, ans_ts[0]))
    ext_by[ans_id] = False
    rows.append(dict(user_id=1, session_id=ans_id, start_time=int(ans_start), duration_sec=1500, actual_distance_km=float(cum_a[-1]), avg_heart_rate=150.0,
                     avg_pace_sec_per_km=300.0, gender="unknown", merged_count=1, cand=True))
    d = pd.DataFrame(rows).sort_values(["user_id", "start_time"]).reset_index(drop=True)
    ds = m42.build_dataset({1}, {1: "train"}, d, ext_by, t5_by)
    row = ds[ds.t == t_epoch]
    assert len(row) == 1, "연구 데이터셋에 기준 시점 행이 없음"
    return kept_labels, info, row.iloc[0].to_dict()


def demo_path(tmp, items, t_epoch):
    """시연 경로: import → CSV → load_sessions → assess. 반환 (유지 라벨 집합, {라벨: (후보, 극단, T5)}, assess 결과, 안내 목록, import 요약 출력)."""
    zp = build_zip(tmp, items)
    out = str(Path(tmp) / "runs.csv")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert ia.main(["--zip", zp, "--out", out]) == 0
    sess, notices = cd.load_sessions(out, now=t_epoch + 30 * 86400)
    by_start = {}
    for lab, start, *_ in items:
        by_start[(start - datetime(1970, 1, 1)).total_seconds()] = lab
    # CSV 행의 시작 시각(GPX 첫 점 시각) → 라벨. 경로 없음 기록은 Workout 시작이다(둘 다 같은 벽시계).
    kept_labels, info = set(), {}
    for s in sess:
        lab = by_start[s["start"]]
        kept_labels.add(lab)
        info[lab] = (cd.KM_LO <= s["km"] <= cd.KM_HI, bool(s["t5"] is not None and s["t5"] > cd.EXTREME_SEC), s["t5"])
    res = cd.assess(sess, float(t_epoch), cd.load_params())
    return kept_labels, info, res, notices, buf.getvalue()


def _t_epoch(m42):
    k = int(round((datetime(2025, 10, 27) - datetime(1970, 1, 1)).total_seconds() - m42.m38.MONDAY0) / m42.m38.WEEK)
    return m42.m38.MONDAY0 + k * m42.m38.WEEK


def test_research_and_demo_paths_agree_on_synthetic_cases():
    m42 = load_research()
    t_epoch = _t_epoch(m42)
    items = scenario(t_epoch)
    with tempfile.TemporaryDirectory() as tmp:
        kept_r, info_r, row = research_path(m42, items, t_epoch)
        kept_d, info_d, res, notices, imp_text = demo_path(tmp, items, t_epoch)
    # 1) 유지된 세션이 같다
    assert kept_r == kept_d, (sorted(kept_r), sorted(kept_d))
    assert {"place_A", "place_B"} <= kept_d                       # 시간만 겹치고 위치가 다른 기록은 둘 다 유지
    assert ("dup_C" in kept_d) != ("dup_D" in kept_d) and "dup_C" in kept_d      # 실제 중복: 점이 많은 쪽(C)만 유지
    assert ("noloc_E" in kept_d) != ("noloc_F" in kept_d) and "noloc_E" in kept_d  # 한쪽 위치 누락: 시각만으로 판정, 경로 있는 쪽 유지
    # 2) 적격 5km 여부(후보·극단)와 보간 5km 시간이 같다
    for lab in kept_r:
        cr, er, tr = info_r[lab]
        cdm, ed, td = info_d[lab]
        assert cr == cdm and er == ed, (lab, info_r[lab], info_d[lab])
        assert (tr is None) == (td is None), (lab, tr, td)
        if tr is not None:
            assert abs(tr - td) < 1e-3, (lab, tr, td)
    assert info_d["edge_5.0002"][0] and info_d["edge_5.4998"][0]
    assert not info_d["edge_4.999"][0] and not info_d["edge_5.501"][0]
    assert not info_d["edge_5.50004"][0], "반올림 때문에 5.5km 경계가 연구와 달라짐"
    # 3) 최종 입력값(직전 기록, m, 달리기 수)이 같다
    assert abs(res["ref"] - row["t5_ref"]) < 1e-3, (res["ref"], row["t5_ref"])
    assert abs(res["m"] - row["m"]) < 1e-3, (res["m"], row["m"])
    assert res["n_runs"] == row["n_runs"], (res["n_runs"], row["n_runs"])
    # 4) 처리 건수·표시
    assert notices == [], notices        # 겹침은 가져오기 단계에서 이미 처리됐고(has_loc), CSV에 겹치는 기록이 남지 않는다
    assert "위치 없이 시각만으로 판정한 쌍: 1" in imp_text and "시간이 겹쳐 하나로 처리한 기록 묶음: 2" in imp_text


def test_csv_has_no_coordinates_and_has_loc_flags():
    m42 = load_research()
    t_epoch = _t_epoch(m42)
    items = scenario(t_epoch)
    with tempfile.TemporaryDirectory() as tmp:
        build_path = build_zip(tmp, items)
        out = str(Path(tmp) / "r.csv")
        with contextlib.redirect_stdout(io.StringIO()):
            ia.main(["--zip", build_path, "--out", out])
        text = Path(out).read_text(encoding="utf-8")
        assert text.startswith("# raw_zip_sha256=") and "has_loc" in text.splitlines()[1]      # 첫 줄은 버전 표식 주석, 둘째 줄이 헤더
        assert "37.0" not in text and "127.0" not in text            # 좌표 값이 없다
        rows = ti._read(out)
        assert {r["has_loc"] for r in rows} == {"1"} and len(rows) == 11      # 남은 기록은 모두 경로가 있어 위치까지 보고 판정(경로 없음 기록은 겹친 경로 기록에 합쳐짐)


def test_has_loc_pair_is_not_merged_again_by_demo():
    """가져오기가 위치까지 보고 별개로 판정한 쌍(둘 다 has_loc=1)은 시연이 시각만으로 다시 묶지 않는다. has_loc가 없으면 묶는다."""
    base = [{"start": 1000.0, "end": 2500.0, "km": 3.0, "t5": None, "stop": 5.0, "has_loc": True},
            {"start": 1010.0, "end": 2510.0, "km": 3.0, "t5": None, "stop": 5.0, "has_loc": True}]
    kept, n_in, n_out, _ = cd.merge_overlapping([dict(s) for s in base])
    assert len(kept) == 2 and n_in == 0
    kept, n_in, n_out, n_to = cd.merge_overlapping([dict(s, has_loc=False) for s in base])
    assert len(kept) == 1 and (n_in, n_out, n_to) == (2, 1, 1)
    mixed = [dict(base[0]), dict(base[1], has_loc=False, stop=None)]
    kept, *_ = cd.merge_overlapping(mixed)
    assert len(kept) == 1 and kept[0]["has_loc"] is True              # 한쪽 위치 없음 -> 시각만으로 판정, 경로 있는 쪽 유지


def test_common_function_rules():
    a = dict(id=1, start=0.0, duration=1000, lat=37.0, lon=127.0, n_points=500)
    b = dict(id=2, start=59.0, duration=900, lat=37.0, lon=127.0 + 0.0004, n_points=300)       # 약 35m
    c = dict(id=3, start=59.0, duration=900, lat=37.0, lon=127.0 + 0.0008, n_points=300)       # 약 71m
    d_ = dict(id=4, start=61.0, duration=900, lat=37.0, lon=127.0, n_points=300)                # 시작 61초 차이
    e = dict(id=5, start=1000.0, duration=900, lat=37.0, lon=127.0, n_points=300)               # 시간 겹침 없음(경계: 끝 시각과 같음)
    assert pc.is_duplicate_pair(a, b)[:2] == (True, False)
    assert pc.is_duplicate_pair(a, c)[0] is False
    assert pc.is_duplicate_pair(a, d_)[0] is False
    assert pc.is_duplicate_pair(a, e)[0] is False
    assert pc.is_duplicate_pair(a, dict(b, lat=None))[:2] == (True, True)                       # 위치 없음 -> 시각만, 표시
    kept, groups, n_to = pc.dedup([a, b])
    assert [k["id"] for k in kept] == [1] and len(groups) == 1 and n_to == 0
    kept, groups, n_to = pc.dedup([dict(a, n_points=10, duration=500), dict(b, n_points=10, duration=900)])
    assert [k["id"] for k in kept] == [2]                                                       # 점 같으면 duration 긴 쪽
    kept, groups, n_to = pc.dedup([dict(a, n_points=10, duration=900), dict(b, n_points=10, duration=900)])
    assert [k["id"] for k in kept] == [1]                                                       # 그래도 같으면 id 작은 쪽


# ------------------------------------------------------------------ 연구 파이프라인 결과 보존(연구 자료가 있을 때만)
def test_research_results_unchanged_if_data_present():
    """공통 함수를 쓰도록 바꾼 16번의 판정이 기존 결과와 같고(제거 2,687건), 메인 세션 105,709개와 평가 대상 2,072개·349명이 그대로임(scripts/66_research_results_check.py)."""
    import subprocess
    need = ("run_sessions.pkl", "run_sessions_deduped.pkl", "session_gps_endpoints.pkl", "session_point_counts.pkl", "run_sessions_deduped_merged.pkl", "t5_main_all.pkl")
    if not all((REPO / "data" / n).exists() for n in need):
        print("  (연구 자료 없음: 결과 보존 점검 생략)")
        return
    r = subprocess.run([sys.executable, "-X", "utf8", str(REPO / "scripts" / "66_research_results_check.py")], cwd=str(REPO), capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0 and "연구 결과 보존 확인" in r.stdout, r.stdout[-800:] + r.stderr[-800:]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print("ok", n)
    print(len(tests), "tests passed")
