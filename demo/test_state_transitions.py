# -*- coding: utf-8 -*-
"""예측 기록의 상태 전이 테스트(기능 검증; 예측 성능의 근거가 아님). 합성 CSV·임시 폴더·가상 시각(now 인자)만 쓰며 개인 기록과 data/는 쓰지 않는다.
사양: docs/raw_versioning_spec.md 2절. `python demo/test_state_transitions.py`로 실행된다(pytest 불필요). 10번 import 테스트는 numpy/pandas가 필요하다."""
import hashlib
import inspect
import json
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coach_demo as cd  # noqa: E402
import test_coach_demo as tc  # noqa: E402  (합성 CSV 도우미와 가짜 B2 파라미터 P를 같이 쓴다)

ASOF, DAY, P = tc.ASOF, cd.DAY, tc.P
COMMIT = ("c1", False)


def _log(tmp, logp, asof=ASOF, rows=None, name="in.csv", now=None, commit=COMMIT, meta=None):
    """합성 입력으로 예측을 저장하고 (CSV 경로, 저장된 줄 dict)를 돌려준다. meta가 있으면 CSV 첫 줄에 버전 표식 주석을 붙인다."""
    path = tc._csv(tmp, tc._rows_ok() if rows is None else rows, name)
    if meta:
        text = Path(path).read_text(encoding="utf-8")
        Path(path).write_text("# " + " ".join("%s=%s" % kv for kv in meta.items()) + "\n" + text, encoding="utf-8")
    res, _t = cd.run_full(path, str(asof), P, now=asof if now is None else now, log=logp, commit=commit)
    return path, res["log_entry"]


def _lines(logp):
    return Path(logp).read_text(encoding="utf-8").splitlines()


# ---- 1. 입력 부족 → 예측 없음(보류 기록)
def test_state_input_short_is_recorded_as_hold_and_resolves_as_input_short():
    with tempfile.TemporaryDirectory() as tmp:
        logp = str(Path(tmp) / "p.jsonl")
        _p, e = _log(tmp, logp, rows=[(ASOF - 1800 - DAY, ASOF - DAY, 3.0, None)])
        assert e["status"] == "입력 부족" and e["pred_sec"] is None and e["range_lo_sec"] is None and e["range_hi_sec"] is None
        data = tc._csv(tmp, [tc._after(2, 5.2, 1500.0)], "d.csv")
        rows, text = cd.resolve(logp, data, now=ASOF + 30 * DAY)
        assert [r["state"] for r in rows] == ["입력 부족"] and rows[0]["pos"] is None and rows[0]["actual_start"] is None
        assert "입력 부족: 1" in text and "전체 예측 수(입력 부족 제외): 0" in text and "관측 비율: 예측이 없어 계산하지 않음" in text


# ---- 2. 예측 → 7일 미경과 → 결과 관측(범위 안·빠름·느림)
def test_state_observed_before_seven_days_inside_and_outside_range():
    with tempfile.TemporaryDirectory() as tmp:
        logp = str(Path(tmp) / "p.jsonl")
        _log(tmp, logp)
        assert (lambda e: (e["range_lo_sec"], e["range_hi_sec"]))(json.loads(_lines(logp)[0])) == (1285, 1765)
        for t5, pos in ((1500.0, "in"), (1200.0, "fast"), (1900.0, "slow")):
            data = tc._csv(tmp, [tc._after(2, 5.2, t5)], "d_%s.csv" % pos)
            rows, text = cd.resolve(logp, data, now=ASOF + 3 * DAY)               # 3일째: 7일 미경과인데 결과가 이미 있음
            assert rows[0]["state"] == "결과 관측" and rows[0]["pos"] == pos, (t5, rows[0])
            assert "관측 사례 기준 포함률: %d/1" % (1 if pos == "in" else 0) in text


# ---- 3. 예측 → 7일 미경과 → 기록 없음
def test_state_not_elapsed_without_record():
    with tempfile.TemporaryDirectory() as tmp:
        logp = str(Path(tmp) / "p.jsonl")
        _log(tmp, logp)
        data = tc._csv(tmp, [tc._after(8, 5.2, 1500.0)], "d.csv")                  # 7일 창 밖(8일째)의 기록은 연결하지 않는다
        rows, text = cd.resolve(logp, data, now=ASOF + 3 * DAY)
        assert rows[0]["state"] == "7일 미경과" and rows[0]["actual_start"] is None
        assert "7일 미경과: 1" in text and "관측 수: 0 (독립 결과 수 0)" in text


# ---- 4. 예측 → 7일 경과 → 결과 미관측
def test_state_elapsed_without_record_is_unobserved_not_hit_or_miss():
    with tempfile.TemporaryDirectory() as tmp:
        logp = str(Path(tmp) / "p.jsonl")
        _log(tmp, logp)
        data = tc._csv(tmp, [tc._after(2, 4.0, None)], "d.csv")                    # 5km 후보가 아닌 기록만 있음
        rows, text = cd.resolve(logp, data, now=ASOF + 8 * DAY)
        assert rows[0]["state"] == "결과 미관측"
        assert "결과 미관측: 1" in text and "관측 비율: 0/1 = 0.0% / 7일이 지난 예측 기준 0/1 = 0.0%" in text
        assert "관측 사례 기준 포함률: 관측 사례가 없어 계산하지 않음" in text
        for w in ("적중률", "성공률", "실패율"):
            assert w not in text


# ---- 5. 7일 안에 5km 후보 여러 개 → 첫 적격 기록에 연결
def test_state_first_eligible_candidate_is_linked_and_out_of_range_distances_skipped():
    with tempfile.TemporaryDirectory() as tmp:
        logp = str(Path(tmp) / "p.jsonl")
        _log(tmp, logp)
        cands = [tc._after(1, 4.9, 1500.0),        # 4.9km: 범위 밖 거리 -> 건너뜀
                 tc._after(2, 6.0, 1500.0),        # 6.0km: 범위 밖 거리 -> 건너뜀
                 tc._after(3, 5.2, None),          # 5.0~5.5km인데 t5_sec 없음 -> 건너뜀
                 tc._after(4, 5.2, 1300.0),        # 첫 적격 기록
                 tc._after(5, 5.2, 1900.0)]        # 더 늦은 적격 기록은 쓰지 않는다
        rows, _t = cd.resolve(logp, tc._csv(tmp, cands, "d.csv"), now=ASOF + 30 * DAY)
        assert rows[0]["state"] == "결과 관측" and rows[0]["actual_start"] == ASOF + 4 * DAY + 0 and rows[0]["pos"] == "in"


# ---- 6. 두 예측이 같은 미래 기록 공유 → 독립 결과 수 1
def test_state_two_predictions_share_one_future_record_independent_count_one():
    with tempfile.TemporaryDirectory() as tmp:
        logp = str(Path(tmp) / "p.jsonl")
        _log(tmp, logp, asof=ASOF)
        _log(tmp, logp, asof=ASOF + DAY, name="in2.csv")
        data = tc._csv(tmp, [tc._after(3, 5.2, 1500.0)], "d.csv")
        rows, text = cd.resolve(logp, data, now=ASOF + 30 * DAY)
        assert [r["state"] for r in rows] == ["결과 관측", "결과 관측"] and [r["shared"] for r in rows] == [True, True]
        assert "결과 관측: 2 (" in text and "독립 결과 수: 1" in text and "관측 수: 2 (독립 결과 수 1)" in text
        assert "관측 사례 기준 포함률: 2/2 = 100.0%" in text and "중복이 들어 있습니다(독립 결과 수 1)" in text


# ---- 7. 원자료 버전이 바뀐 재계산 → 이전 기록 보존, 새 줄 추가
def test_state_raw_version_change_appends_new_line_and_keeps_previous_bytes():
    with tempfile.TemporaryDirectory() as tmp:
        logp = str(Path(tmp) / "p.jsonl")
        meta1 = {"raw_zip_sha256": "a" * 64, "raw_zip_file": "20261101_aaaaaaaa.zip", "export_date": "2026-11-01T09:00:00+0900", "importer_commit": "i1", "importer_dirty": "false"}
        meta2 = dict(meta1, raw_zip_sha256="b" * 64, raw_zip_file="20261109_bbbbbbbb.zip", export_date="2026-11-09T09:00:00+0900")
        _p1, e1 = _log(tmp, logp, name="v1.csv", meta=meta1)
        before = Path(logp).read_bytes()
        _p2, e2 = _log(tmp, logp, name="v2.csv", meta=meta2)                         # 같은 asof·같은 코드, 원자료 버전만 다름
        after = Path(logp).read_bytes()
        assert after.startswith(before) and len(_lines(logp)) == 2                  # 이전 줄 바이트 그대로, 새 줄만 추가
        assert e1["raw_zip_sha256"] == "a" * 64 and e1["supersedes"] is None
        assert e2["raw_zip_sha256"] == "b" * 64 and e2["supersedes"] == 1 and e2["supersedes_entry_sha256"] == e1["entry_sha256"]
        assert "raw_zip_sha256" in e2["supersede_reason"] and "csv_sha256" in e2["supersede_reason"] and "code_commit" not in e2["supersede_reason"]
        _p3, _e3 = _log(tmp, logp, name="v2.csv", meta=meta2)                        # 같은 입력으로 다시: 추가하지 않음
        assert Path(logp).read_bytes() == after
        data = tc._csv(tmp, [tc._after(2, 5.2, 1500.0)], "d.csv")
        rows, text = cd.resolve(logp, data, now=ASOF + 30 * DAY)
        assert len(rows) == 1 and "다시 계산으로 대체된 이전 줄: 1개(파일에 보존" in text and "저장된 예측 1개" in text   # 같은 기준 시점을 두 번 세지 않는다
        e1b = json.loads(_lines(logp)[0])
        assert e1b == e1                                                              # 이전 줄 내용 그대로


# ---- 8. 저장된 입력 기준·7일 창은 나중에 바꿀 수 없다
def test_stored_asof_and_window_cannot_be_changed_later():
    with tempfile.TemporaryDirectory() as tmp:
        logp = str(Path(tmp) / "p.jsonl")
        _p, e = _log(tmp, logp)
        assert e["obs_end_epoch"] == ASOF + 7 * DAY and e["entry_sha256"] == cd.entry_digest(e)
        data = tc._csv(tmp, [tc._after(2, 5.2, 1500.0)], "d.csv")
        good = Path(logp).read_text(encoding="utf-8")
        # (a) asof를 고치면 줄 해시가 어긋나 멈춘다
        d = json.loads(good); d["asof_epoch"] = ASOF + 20 * DAY
        Path(logp).write_text(json.dumps(d, ensure_ascii=False) + "\n", encoding="utf-8")
        err = tc._problem(cd.resolve, logp, data, now=ASOF + 30 * DAY)
        assert "저장 뒤 바뀐" in err.reason
        # (b) 해시를 지우고(이전 형식처럼) 관찰 종료 시각만 늘려도 asof+7일과 달라 멈춘다
        d = json.loads(good); del d["entry_sha256"]; d["obs_end_epoch"] = ASOF + 30 * DAY
        Path(logp).write_text(json.dumps(d, ensure_ascii=False) + "\n", encoding="utf-8")
        err = tc._problem(cd.resolve, logp, data, now=ASOF + 30 * DAY)
        assert "관찰 종료 시각" in err.reason
        # (c) 이 기능 이전에 저장한 줄(해당 키 없음)은 그대로 읽는다
        legacy = {k: v for k, v in json.loads(good).items() if k not in ("entry_sha256", "obs_end_epoch", "obs_end", "supersedes", "supersedes_entry_sha256", "supersede_reason")}
        Path(logp).write_text(json.dumps(legacy, ensure_ascii=False) + "\n", encoding="utf-8")
        rows, _t = cd.resolve(logp, data, now=ASOF + 30 * DAY)
        assert rows[0]["state"] == "결과 관측"
        # (d) 기준 시점·창 길이를 바꾸는 인자나 옵션이 없다
        assert list(inspect.signature(cd.resolve).parameters) == ["log_path", "data_path", "now", "detail"]
        src = inspect.getsource(cd.main)
        for opt in ("--asof-override", "--window", "--days", "--obs"):
            assert opt not in src
        # (e) 파일은 추가 모드로만 쓴다
        assert 'open(p, "a"' in inspect.getsource(cd.append_log)


# ---- 9. --log 항목(합성 CSV의 버전 표식 → 줄에 들어간다)과 resolve 요약의 절 구성
def test_log_entry_has_version_fields_and_resolve_sections_are_separated():
    with tempfile.TemporaryDirectory() as tmp:
        logp = str(Path(tmp) / "p.jsonl")
        meta = {"raw_zip_sha256": "c" * 64, "raw_zip_file": "20261109_cccccccc.zip", "export_date": "2026-11-09T12:00:00+0900", "importer_commit": "i9", "importer_dirty": "false"}
        path, e = _log(tmp, logp, name="m.csv", meta=meta, now=ASOF + 3600)       # now는 가상 시각(저장 시각 logged_at)
        assert (e["raw_zip_sha256"], e["export_date"], e["importer_commit"]) == ("c" * 64, "2026-11-09T12:00:00+0900", "i9")
        assert e["csv_sha256"] == hashlib.sha256(Path(path).read_bytes()).hexdigest()
        assert e["logged_at"] != e["created_at_actual"] and e["created_at_actual"].endswith("Z")   # 가상 시각과 실제 시계를 구분
        assert e["obs_end"].endswith("Z") and e["entry_sha256"] == cd.entry_digest(e)
        assert cd.read_csv_meta(path)["raw_zip_file"] == "20261109_cccccccc.zip"
        data = tc._csv(tmp, [tc._after(2, 5.2, 1500.0)], "d.csv")
        _rows, text = cd.resolve(logp, data, now=ASOF + 30 * DAY)
        i, j = text.index("[기능 검증]"), text.index("[예측 성능(실제 관측 사례)]")
        assert i < j
        func, perf = text[i:j], text[j:]
        assert "전체 예측 수: 1" in func and "결과 관측: 1 (" in func and "관측 비율" not in func
        for frag in ("전체 예측 수(입력 부족 제외): 1", "관측 수: 1 (독립 결과 수 1)", "관측 비율: 1/1 = 100.0% / 7일이 지난 예측 기준 1/1 = 100.0%",
                     "관측 사례 기준 포함률: 1/1 = 100.0% (명목 80% 범위 안; 범위보다 빠름 0, 느림 0)", cd.ONE_PERSON_LINE,
                     "다음 7일 안에 적격 5km가 관측된 경우에 한하며"):
            assert frag in perf, frag
        no_meta = tc._csv(tmp, tc._rows_ok(), "nm.csv")                                # 표식 없는 CSV(손으로 만든 파일)도 읽는다
        _p, e0 = _log(tmp, str(Path(tmp) / "q.jsonl"), name="nm2.csv")
        assert e0["raw_zip_sha256"] is None and e0["export_date"] is None and cd.read_csv_meta(no_meta) == {}


# ---- 10. import: 원본 ZIP 보관(덮어쓰기 금지)과 CSV 첫 줄 표식
def _export_zip(tmp, export_date_line=True):
    import test_import_apple_health as ti
    w = [ti.workout("2025-10-12 07:00:00 +0900", "2025-10-12 07:31:00 +0900", 5.2, "Apple Watch", "route_a.gpx", dur=25.5)]
    xml = ('<?xml version="1.0" encoding="UTF-8"?><HealthData locale="ko_KR">' + ('<ExportDate value="2026-11-09 12:00:00 +0900"/>' if export_date_line else "")
           + "".join(w) + "</HealthData>")
    p = Path(tmp) / ("e1.zip" if export_date_line else "e2.zip")
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("apple_health_export/export.xml", xml)
        zf.writestr("apple_health_export/workout-routes/route_a.gpx", ti.gpx(52))
    return str(p)


def test_import_archives_raw_zip_without_overwrite_and_marks_csv():
    import contextlib
    import io
    import import_apple_health as ia
    with tempfile.TemporaryDirectory() as tmp:
        z = _export_zip(tmp)
        sha = hashlib.sha256(Path(z).read_bytes()).hexdigest()
        out = str(Path(tmp) / "runs.mine.csv")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert ia.main(["--zip", z, "--out", out]) == 0
        dest = Path(tmp) / "raw" / ("20261109_%s.zip" % sha[:8])
        assert dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha and "새로 복사" in buf.getvalue()
        meta = cd.read_csv_meta(out)
        assert meta["raw_zip_sha256"] == sha and meta["raw_zip_file"] == dest.name and meta["export_date"] == "2026-11-09T12:00:00+0900" and "importer_commit" in meta
        assert Path(out).read_text(encoding="utf-8").startswith("# raw_zip_sha256=")
        sessions, _n = cd.load_sessions(out, now=2_000_000_000)                       # 주석 줄이 있어도 읽힌다
        assert len(sessions) == 1
        # 다시 import: 같은 내용이면 복사하지 않는다(파일 그대로)
        mtime = dest.stat().st_mtime_ns
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert ia.main(["--zip", z, "--out", out]) == 0
        assert "이미 보관됨" in buf.getvalue() and dest.stat().st_mtime_ns == mtime
        # 같은 이름에 다른 내용이 있으면 덮어쓰지 않고 멈춘다
        dest.write_bytes(b"other")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert ia.main(["--zip", z, "--out", out]) == 2
        assert dest.read_bytes() == b"other" and "덮어쓰지 않음" in buf.getvalue()
        # ExportDate가 없으면 날짜를 추측하지 않고 '미확인', 파일 이름은 복사한 날(UTC)
        z2 = _export_zip(tmp, export_date_line=False)
        out2 = str(Path(tmp) / "runs2.mine.csv")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert ia.main(["--zip", z2, "--out", out2, "--raw-dir", str(Path(tmp) / "raw2")]) == 0
        assert cd.read_csv_meta(out2)["export_date"] == "미확인" and "복사한 날(UTC; ExportDate 없음)" in buf.getvalue()
        # 보관 폴더가 저장소 안이면 멈춘다
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert ia.main(["--zip", z, "--out", out2, "--raw-dir", str(ia.REPO / "raw_should_not_exist")]) == 2
        assert not (ia.REPO / "raw_should_not_exist").exists()


# ---- 11. 정답 기록이 거리 차이 표시 대상이면 [거리 차이 표시]를 붙이되 결과에는 그대로 포함한다(C-6)
def test_resolve_marks_distance_diff_flag_without_excluding_result():
    with tempfile.TemporaryDirectory() as tmp:
        logp = str(Path(tmp) / "p.jsonl")
        _log(tmp, logp)
        # 정답 후보(2일째 5.2km, t5 있음)에 dist_flag=1을 붙인 CSV: 결과는 그대로 관측·범위 안으로 센다
        data = tc._csv(tmp, [tc._after(2, 5.2, 1500.0)], "d.csv")
        lines = Path(data).read_text(encoding="utf-8").splitlines()
        Path(data).write_text(chr(10).join([lines[0] + ",dist_flag"] + [l + ",1" for l in lines[1:]]) + chr(10), encoding="utf-8")
        rows, text = cd.resolve(logp, data, now=ASOF + 30 * DAY, detail=True)
        assert rows[0]["state"] == "결과 관측" and rows[0]["pos"] == "in" and rows[0]["dist_flag"] is True
        assert "[거리 차이 표시] 연결된 정답 기록이 거리 차이 표시 대상" in text and "예측: 1개(결과에는 그대로 포함, 제외하지 않음)" in text
        assert "결과 관측: 1 (명목 범위 안 1" in text and "관측 사례 기준 포함률: 1/1" in text and text.count(" [거리 차이 표시]") == 1
        plain = tc._csv(tmp, [tc._after(2, 5.2, 1500.0)], "p.csv")                           # 열이 없는 CSV는 표시 없음
        rows2, text2 = cd.resolve(logp, plain, now=ASOF + 30 * DAY, detail=True)
        assert rows2[0]["dist_flag"] is False and "[거리 차이 표시]" not in text2


def main():
    fs = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in fs:
        f()
        print("ok", n)
    print("%d tests passed" % len(fs))


if __name__ == "__main__":
    for _st in (sys.stdout, sys.stderr):
        if hasattr(_st, "reconfigure"):
            _st.reconfigure(encoding="utf-8")
    main()
