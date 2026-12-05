# -*- coding: utf-8 -*-
"""coach_demo 단위 테스트. pytest 없이도 `python demo/test_coach_demo.py`로 실행된다(test_ 함수를 assert로 직접 호출)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coach_demo as cd  # noqa: E402

P = {"a": -15.0, "b": -0.8, "resid_q10": -200.0, "resid_q90": 280.0, "test_coverage_cold": 0.739, "n_test_cold": 352, "n_test_users_cold": 71}
ASOF = 100 * cd.DAY


def S(days_before_end, km=3.0, t5=None, start_gap=1800):
    end = ASOF - days_before_end * cd.DAY
    return {"start": end - start_gap, "end": end, "km": km, "t5": t5}


def test_eligibility_runs_and_5km():
    four = [S(d) for d in (1, 5, 9, 13)]
    r = cd.assess(four, ASOF, P)
    assert not r["eligible"] and r["n_runs"] == 4 and len(r["shortfalls"]) == 1   # 5km 없음
    three_5km = [S(1, 5.2, 1500), S(5), S(9)]
    r = cd.assess(three_5km, ASOF, P)
    assert not r["eligible"] and "3회" in r["shortfalls"][0] and len(r["shortfalls"]) == 1   # 횟수 부족
    ok = four[:3] + [S(2, 5.2, 1500)]
    assert cd.assess(ok, ASOF, P)["eligible"]


def test_window_boundaries():
    # 기준 시점 이후(미완료) 세션과 28일보다 오래된 세션은 창에 안 들어간다
    sess = [S(1), S(5), S(9), S(13, 5.2, 1500), S(-1, 5.2, 1400), S(29, 5.2, 1450)]
    r = cd.assess(sess, ASOF, P)
    assert r["n_runs"] == 4 and r["eligible"]
    assert r["ref"] == 1500   # 28일보다 오래된 5km나 미래 5km가 기준이 되지 않는다


def test_invalid_5km_excluded():
    # 극단(5000초 초과)·거리 범위 밖은 유효 5km가 아님
    sess = [S(1), S(5), S(9), S(13, 5.2, 5001), S(14, 4.9, 1500)]
    assert not cd.assess(sess, ASOF, P)["eligible"]


def test_b2_formula():
    assert abs(cd.predict_change(1500, 1400, P) - (-15.0 + -0.8 * 100)) < 1e-9
    sess = [S(1), S(5), S(9), S(20, 5.2, 1400), S(2, 5.1, 1500)]
    r = cd.assess(sess, ASOF, P)
    assert r["ref"] == 1500 and r["m"] == 1450          # m = 중앙값(1400, 1500)
    y = -15.0 - 0.8 * (1500 - 1450)
    assert abs(r["y_hat"] - y) < 1e-9
    assert abs(r["pred"] - (1500 + y)) < 1e-9
    assert abs(r["lo"] - (1500 + y - 200)) < 1e-9 and abs(r["hi"] - (1500 + y + 280)) < 1e-9


def test_single_past_5km_m_equals_ref():
    sess = [S(1), S(5), S(9), S(2, 5.1, 1500)]
    r = cd.assess(sess, ASOF, P)
    assert r["m"] == r["ref"] == 1500 and abs(r["y_hat"] - (-15.0)) < 1e-9


def test_reference_is_latest_start():
    sess = [S(1), S(5), S(9, 5.2, 1600), S(3, 5.2, 1450)]
    assert cd.assess(sess, ASOF, P)["ref"] == 1450


def test_mmss():
    assert cd.mmss(1499.6) == "25:00" and cd.mmss(61) == "01:01" and cd.mmss(0) == "00:00"


def test_number_check_passes_and_catches_mismatch():
    sess = [S(1), S(5), S(9), S(20, 5.2, 1400), S(2, 5.1, 1500)]
    r = cd.assess(sess, ASOF, P)
    text = cd.format_report(r)
    assert cd.check_numbers(text, r)
    assert "50초 느렸" in text                        # 1500 - 1450
    bad = text.replace("50초", "51초")
    try:
        cd.check_numbers(bad, r)
    except ValueError:
        pass
    else:
        raise AssertionError("숫자 불일치를 잡지 못함")
    bad2 = text.replace(cd.mmss(r["pred"]), "99:59", 1)
    try:
        cd.check_numbers(bad2, r)
    except ValueError:
        pass
    else:
        raise AssertionError("시간 불일치를 잡지 못함")


def test_two_term_split_and_coverage_text():
    sess = [S(1), S(5), S(9), S(20, 5.2, 1400), S(2, 5.1, 1500)]
    r = cd.assess(sess, ASOF, P)
    assert r["a_term"] == -15.0 and abs(r["b_term"] - (-40.0)) < 1e-9 and r["tot_int"] == -55      # -15 + (-0.8 x 50)
    text = cd.format_report(r)
    assert "기본 변화량 a(−15.0초)" in text and "b×(직전 − 평소)(−40.0초)" in text and "예상 변화 약 −55초" in text
    assert "실측 포함률 73.9%(cold-start 평가 자료 352건·71명, 이미 열람한 탐색 결과), 개인에게 80%를 보장하지 않음" in text and "명목 80% 범위 " in text
    assert "다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측입니다(명목 80% 범위)" in text
    first = text.split("\n")
    assert first[1].startswith("다음 7일 안 적격 5km") and first[2].startswith("실측 포함률") and "personalized" not in text      # 첫 줄 바로 아래에 관측 조건·실측 포함률
    assert "직전 기록이 평소보다 50초 느렸던 만큼 보정 항(−40.0초)이 평소 쪽(빠른 쪽)으로 움직였고" in text and "통계적 현상이며, 원인 효과가 아님" in text and "때문에" not in text
    assert "중앙값은 약 −15초였음(상관, 인과 아님)" in text
    assert "평균 변화량" not in text and "49c02f8" not in text and "최종 평가 결과(docs/final_results_5km.md)" in text
    # N과 보정 항 일치: 50초 느림 <-> 보정 -40.0 (= -0.8 x 50)
    assert "평소보다 50초 느렸" in text
    # 항·포함률·N을 바꾸면 검사에서 걸린다
    for old, new in [("(−40.0초)", "(−41.0초)"), ("73.9%", "74.0%"), ("약 −15초였음", "약 −16초였음"), ("(−15.0초)", "(−15.1초)")]:
        try:
            cd.check_numbers(text.replace(old, new), r)
        except ValueError:
            continue
        raise AssertionError("검사를 통과함: " + old)
    # 보정 항이 N과 어긋난 결과 객체는 검사에서 걸린다
    bad = dict(r, b_term=-10.0, tot_int=-25)
    try:
        cd.check_numbers(cd.format_report(bad), bad)
    except ValueError:
        pass
    else:
        raise AssertionError("보정 항-N 불일치를 잡지 못함")


def test_ineligible_text_lists_only_shortfalls():
    r = cd.assess([S(1), S(5)], ASOF, P)
    text = cd.format_report(r)
    assert cd.check_numbers(text, r)
    assert "2회" in text and "5km" in text and "예상 기록" not in text


def test_faster_and_equal_wording():
    sess = [S(1), S(5), S(9), S(20, 5.2, 1600), S(2, 5.1, 1500)]
    assert "빨랐" in cd.format_report(cd.assess(sess, ASOF, P))
    sess = [S(1), S(5), S(9), S(2, 5.1, 1500)]
    assert "같아" in cd.format_report(cd.assess(sess, ASOF, P))


# ---------------------------------------------------------------- P4: 예외 처리 (프로그램이 멈추지 않고 이유·해결 방법을 한국어로 안내)
import contextlib
import io
import tempfile

NOW = ASOF + 10 * cd.DAY          # 테스트용 현재 시각(기준 시점보다 10일 뒤)
HEADER = "start_time,end_time,distance_km,duration_sec,avg_hr,t5_sec"


def _write(tmp, name, text):
    p = Path(tmp) / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def _csv(tmp, rows, name="s.csv"):
    """rows: (start, end, km, t5 또는 None) 목록 -> CSV 파일 경로(시각은 에포크 초 숫자)."""
    lines = [HEADER] + ["%s,%s,%s,1500,150,%s" % (s, e, km, "" if t5 is None else t5) for s, e, km, t5 in rows]
    return _write(tmp, name, "\n".join(lines) + "\n")


def _rows_ok(extra=()):
    """자격을 채우는 기본 기록: 4회 달리기(5km 1개 포함) + extra."""
    base = [(ASOF - d * cd.DAY - 1800, ASOF - d * cd.DAY, km, t5) for d, km, t5 in [(1, 3.0, None), (5, 3.5, None), (9, 4.0, None), (3, 5.2, 1500.0)]]
    return base + list(extra)


def _problem(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except cd.InputProblem as e:
        assert e.reason and e.fix, "이유와 해결 방법이 모두 있어야 함"
        return e
    raise AssertionError("InputProblem이 나와야 함")


def test_input_file_missing_empty_and_directory():
    with tempfile.TemporaryDirectory() as tmp:
        e = _problem(cd.load_sessions, str(Path(tmp) / "none.csv"), NOW)
        assert "찾을 수 없습니다" in e.reason and "경로" in e.fix
        e = _problem(cd.load_sessions, tmp, NOW)
        assert "폴더" in e.reason
        e = _problem(cd.load_sessions, _write(tmp, "empty.csv", ""), NOW)
        assert "비어 있습니다" in e.reason
        e = _problem(cd.load_sessions, _write(tmp, "header.csv", HEADER + "\n"), NOW)
        assert "데이터 행이 없습니다" in e.reason


def test_missing_columns_named():
    with tempfile.TemporaryDirectory() as tmp:
        e = _problem(cd.load_sessions, _write(tmp, "c.csv", "start_time,end_time,distance_km\n1,2,3\n"), NOW)
        assert "필요한 열이 없습니다" in e.reason and "duration_sec" in e.reason and "t5_sec" in e.reason and "헤더" in e.fix


def test_time_number_and_order_format_errors_with_line_numbers():
    with tempfile.TemporaryDirectory() as tmp:
        bad_time = _write(tmp, "t.csv", HEADER + "\n%d,%d,3.0,1500,150,\n어제,%d,3.0,1500,150,\n" % (ASOF - 100, ASOF - 50, ASOF - 10))
        e = _problem(cd.load_sessions, bad_time, NOW)
        assert "3번째 줄" in e.reason and "형식" in e.reason and "ISO" in e.fix
        bad_num = _write(tmp, "n.csv", HEADER + "\n%d,%d,abc,1500,150,\n" % (ASOF - 100, ASOF - 50))
        e = _problem(cd.load_sessions, bad_num, NOW)
        assert "2번째 줄" in e.reason and "숫자" in e.reason
        bad_order = _write(tmp, "o.csv", HEADER + "\n%d,%d,3.0,1500,150,\n" % (ASOF - 50, ASOF - 100))
        e = _problem(cd.load_sessions, bad_order, NOW)
        assert "end_time이 start_time보다 이릅니다" in e.reason


def test_iso_and_epoch_times_both_accepted():
    assert cd.parse_time("2025-03-03T00:00:00") == cd.parse_time("2025-03-03 00:00:00") == 1740960000.0
    assert cd.parse_time("1740960000") == 1740960000.0


def test_future_dated_records_excluded_with_notice_and_future_asof_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        rows = _rows_ok([(NOW + cd.DAY, NOW + cd.DAY + 1800, 5.2, 1400.0)])          # 현재 시각보다 미래
        sess, notes = cd.load_sessions(_csv(tmp, rows), NOW)
        assert len(sess) == 4 and len(notes) == 1 and "미래 날짜" in notes[0] and "1개" in notes[0]
    e = _problem(cd.parse_asof, str(NOW + cd.DAY), NOW)
    assert "미래" in e.reason and "오늘" in e.fix
    e = _problem(cd.parse_asof, "내일", NOW)
    assert "읽을 수 없습니다" in e.reason and "ISO" in e.fix
    assert cd.parse_asof(str(ASOF), NOW) == float(ASOF)


def test_duplicate_records_same_start_end_removed_with_notice():
    with tempfile.TemporaryDirectory() as tmp:
        rows = _rows_ok()
        sess, notes = cd.load_sessions(_csv(tmp, rows + [rows[0], rows[3]]), NOW)
        assert len(sess) == 4 and len(notes) == 1 and "중복 기록 2개" in notes[0] and "먼저 나온" in notes[0]
        sess, notes = cd.load_sessions(_csv(tmp, rows, "nodup.csv"), NOW)
        assert notes == []


def test_overlapping_records_within_60s_counted_once_keeping_route_record():
    """시작 10초 차이로 겹치는 두 기록(하나는 경로=stop_sec 있음) -> 1건, 경로 있는 쪽이 남는다. 겹치지 않는 연속 기록은 그대로."""
    with tempfile.TemporaryDirectory() as tmp:
        s0 = ASOF - 2 * cd.DAY
        rows = [(s0, s0 + 1500, 3.36, None, None),            # 경로 없음(더 짧음)
                (s0 + 10, s0 + 1900, 5.8, None, 120.0),       # 시작 10초 차이, 경로 있음
                (s0 + 1900, s0 + 3000, 4.0, None, None),      # 앞 기록이 끝난 뒤 이어진 기록(겹치지 않음)
                (s0 - cd.DAY, s0 - cd.DAY + 1800, 5.1, 1500.0, 100.0)]
        sess, notes = cd.load_sessions(_csv_stop(tmp, rows), NOW)
        assert len(sess) == 3 and len(notes) == 1 and "시간이 겹치는 기록 2건을 1건으로 처리" in notes[0]
        assert sorted(s["km"] for s in sess) == [4.0, 5.1, 5.8] and 3.36 not in [s["km"] for s in sess]
        # 경로가 없는 쪽이 더 길어도 경로 있는 기록을 남긴다
        rows2 = [(s0, s0 + 3000, 6.0, None, None), (s0 + 10, s0 + 900, 3.0, None, 50.0)]
        sess2, notes2 = cd.load_sessions(_csv_stop(tmp, rows2, "b.csv"), NOW)
        assert len(sess2) == 1 and sess2[0]["km"] == 3.0 and "2건을 1건" in notes2[0]
        # 경로 정보가 같으면 더 긴 기록, 그것도 같으면 먼저 시작한 기록
        rows3 = [(s0, s0 + 600, 2.0, None, None), (s0 + 30, s0 + 1800, 4.0, None, None)]
        assert [s["km"] for s in cd.load_sessions(_csv_stop(tmp, rows3, "c.csv"), NOW)[0]] == [4.0]
        # 시작 시각 차이가 60초를 넘으면 겹쳐도 별개 기록(연구 규칙의 60초 조건)
        rows4 = [(s0, s0 + 1800, 4.0, None, None), (s0 + 61, s0 + 1900, 4.0, None, None)]
        sess4, notes4 = cd.load_sessions(_csv_stop(tmp, rows4, "d.csv"), NOW)
        assert len(sess4) == 2 and notes4 == []
        # 겹치지 않는 연속 기록만 있으면 안내 없음
        rows5 = [(s0, s0 + 600, 2.0, None, None), (s0 + 600, s0 + 1200, 2.0, None, None)]
        sess5, notes5 = cd.load_sessions(_csv_stop(tmp, rows5, "e.csv"), NOW)
        assert len(sess5) == 2 and notes5 == []


def test_shortfall_shows_what_and_how_many_are_missing():
    r = cd.assess([S(1), S(5)], ASOF, P)
    assert not r["eligible"]
    assert "2회입니다(4회 이상 필요, 2회 부족)" in r["shortfalls"][0]
    assert "5km 기록이 없습니다(1회 이상 필요, 1회 부족)" in r["shortfalls"][1]
    text = cd.format_report(r)
    assert cd.check_numbers(text, r) and "해결:" in text
    r = cd.assess([S(1), S(5), S(9), S(13), S(2, 5.2, 1500)], ASOF, P)
    assert r["eligible"]                                                                 # 정확히 5회, 유효 5km 1개


def test_5km_outside_range_or_extreme_latest_falls_back_to_earlier_valid_record_and_says_so():
    # 가장 최근 5km 기록이 5.0~5.5km 범위 밖(4.8km)이면 그 이전 유효 기록(1500초)을 기준 기록으로 쓴다
    r = cd.assess([S(1), S(5), S(9), S(20, 5.2, 1500), S(2, 4.8, 1400)], ASOF, P)
    assert r["eligible"] and r["ref"] == 1500
    assert len(r["notices"]) == 1 and "5.0~5.5km 범위 밖 1개" in r["notices"][0] and "20일 전" in r["notices"][0] and "그 이전의 유효 기록" in r["notices"][0]
    # 극단(T5 > 5,000초)
    r = cd.assess([S(1), S(5), S(9), S(20, 5.2, 1500), S(2, 5.2, 6000)], ASOF, P)
    assert r["eligible"] and r["ref"] == 1500 and "극단(T5 > 5,000초) 1개" in r["notices"][0]
    # 유효 기록이 하나도 없으면 자격 미달이고 이유를 보여 준다
    r = cd.assess([S(1), S(5), S(9), S(13), S(2, 4.8, 1400), S(3, 5.2, 6000)], ASOF, P)
    assert not r["eligible"] and "5km 기록 2개가 있으나" in r["shortfalls"][0] and "범위 밖 1개" in r["shortfalls"][0] and "극단(T5 > 5,000초) 1개" in r["shortfalls"][0]
    assert cd.check_numbers(cd.format_report(r), r)
    # 가장 최근 기록이 유효하면 안내가 없다
    r = cd.assess([S(1), S(5), S(9), S(20, 4.8, 1400), S(2, 5.2, 1500)], ASOF, P)
    assert r["eligible"] and r["notices"] == [] and r["ref"] == 1500


def test_only_observable_inputs_are_used_records_after_asof_do_not_change_prediction():
    base = [S(1), S(5), S(9), S(2, 5.2, 1500)]
    r0 = cd.assess(base, ASOF, P)
    later = [{"start": ASOF + 1000, "end": ASOF + 2000, "km": 5.2, "t5": 1000.0}, {"start": ASOF - 100, "end": ASOF + 500, "km": 5.1, "t5": 900.0}]
    r1 = cd.assess(base + later, ASOF, P)
    assert (r1["pred"], r1["lo"], r1["hi"], r1["m"], r1["ref"]) == (r0["pred"], r0["lo"], r0["hi"], r0["m"], r0["ref"])
    assert len(r1["notices"]) == 1 and "기준 시점 이후에 끝난 기록 2개" in r1["notices"][0]


def _rows_clean():
    """층 안내가 없는 기본 기록: 달리기 6회, 유효 5km 5개(평소 1500초, 직전 1500초), 정지 시간 열 포함."""
    runs = [(ASOF - d * cd.DAY - 1800, ASOF - d * cd.DAY, 3.0, None, 0) for d in (1, 5, 9)]
    fives = [(ASOF - d * cd.DAY - 1800, ASOF - d * cd.DAY, 5.2, 1500.0, 40) for d in (3, 8, 12, 40, 50)]
    return runs + fives


def _csv_stop(tmp, rows, name="st.csv"):
    """rows: (start, end, km, t5 또는 None, stop 또는 None) -> stop_sec 열이 있는 CSV."""
    lines = [HEADER + ",stop_sec"] + ["%s,%s,%s,1500,150,%s,%s" % (s_, e, km, "" if t5 is None else t5, "" if st is None else st) for s_, e, km, t5, st in rows]
    return _write(tmp, name, "\n".join(lines) + "\n")


def test_run_prints_notices_before_prediction_and_no_notice_when_clean():
    with tempfile.TemporaryDirectory() as tmp:
        path = _csv_stop(tmp, _rows_clean())
        _res, clean = cd.run_full(path, str(ASOF), P, now=NOW)
        assert "※" not in clean and clean.startswith("다음 7일 안 5km 예상 기록")       # 안내 줄이 하나도 없다
        rows = _rows_clean()
        _res, noisy = cd.run_full(_csv_stop(tmp, rows + [rows[0]], "dup.csv"), str(ASOF), P, now=NOW)
        assert noisy.startswith("※ ") and noisy.endswith(clean)           # 안내만 앞에 붙고 예측 문구는 같다


def test_cli_input_problems_print_reason_and_fix_without_traceback():
    def call(argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cd.main(argv)
        return code, buf.getvalue()
    with tempfile.TemporaryDirectory() as tmp:
        code, out = call([str(Path(tmp) / "none.csv"), "--asof", str(ASOF)])
        assert code == 2 and out.startswith("오류: 입력 파일을 찾을 수 없습니다") and "\n해결: " in out and "Traceback" not in out
        code, out = call([_write(tmp, "e.csv", ""), "--asof", str(ASOF)])
        assert code == 2 and "비어 있습니다" in out
        code, out = call([_csv(tmp, _rows_ok()), "--asof", "내일"])
        assert code == 2 and "기준 시점" in out and "해결:" in out
        code, out = call([_csv(tmp, _rows_ok(), "ok.csv"), "--asof", "2025-03-03T00:00:00"])       # 기록이 1970년이라 자격 미달이지만 멈추지 않는다
        assert code == 0 and "예측할 수 없습니다" in out and "[해결]" in out


# ---------------------------------------------------------------- P4: 목표 비교 (--goal mm:ss)
def test_goal_format_and_range_errors():
    assert cd.parse_goal("10:00") == 600 and cd.parse_goal("24:30") == 1470 and cd.parse_goal("83:20") == 5000
    for bad in ["abc", "24", "24:7", "24:60", "24:30:00", "-5:00", ""]:
        e = _problem(cd.parse_goal, bad)
        assert "형식" in e.reason and "mm:ss" in e.reason and "예:" in e.fix, bad
    e = _problem(cd.parse_goal, "9:59")
    assert "10분 미만" in e.reason and "10:00" in e.fix
    e = _problem(cd.parse_goal, "83:21")
    assert "5,000초" in e.reason and "83:20" in e.fix


def _res_with_range():
    # 기준 1500초, 평소 1450초 -> 예상 변화 -55, 예측 1445, 범위 [1245, 1725]
    return cd.assess([S(1), S(5), S(9), S(20, 5.2, 1400), S(2, 5.1, 1500)], ASOF, P)


def test_goal_three_outcomes_and_boundaries():
    r = _res_with_range()
    lo, hi, pred = int(round(r["lo"])), int(round(r["hi"])), int(round(r["pred"]))
    assert (lo, hi, pred) == (1245, 1725, 1445)
    cases = [(lo - 1, "명목 범위보다 빠름"), (lo, "명목 범위 안"), (pred, "명목 범위 안"), (hi, "명목 범위 안"), (hi + 1, "명목 범위보다 느림")]
    for goal, label in cases:
        text, info = cd.format_goal(r, goal, P)
        assert ("(목표 %s): %s" % (cd.with_pace(goal), label)) in text, (goal, label)
        assert cd.check_goal_numbers(text, info)


def test_goal_difference_sign_and_words():
    r = _res_with_range()                                              # 예측 1445초
    text, _ = cd.format_goal(r, 1400, P)                              # 목표가 45초 빠름
    assert "예측값과 목표의 차이(예측 − 목표): +45초 (목표가 예측보다 45초 빠름)" in text
    text, _ = cd.format_goal(r, 1500, P)                              # 목표가 55초 느림
    assert "예측값과 목표의 차이(예측 − 목표): −55초 (목표가 예측보다 55초 느림)" in text
    text, _ = cd.format_goal(r, 1445, P)
    assert "차이(예측 − 목표): 0초 (목표와 예측이 같음)" in text


def test_goal_required_sentences_use_numbers_from_params():
    r = _res_with_range()
    text, info = cd.format_goal(r, 1445, P)
    assert "범위 안·밖은 달성 확률이나 달성 가능 여부를 뜻하지 않으며, 훈련 처방을 제공하지 않습니다." in text
    # P: q10 = -200, q90 = +280 -> 폭 480초 = 약 8분, 200초 = 3분 20초
    assert "현재 범위 폭은 약 8분(−200초 ~ +280초)으로 넓어, 예측보다 약 3분 20초 빠른 목표까지 범위 안으로 표시됩니다." in text
    p2 = dict(P, resid_q10=-202.1, resid_q90=277.9)                  # 현재 b2_params.json과 같은 크기의 값
    text2, _ = cd.format_goal(cd.assess([S(1), S(5), S(9), S(20, 5.2, 1400), S(2, 5.1, 1500)], ASOF, p2), 1445, p2)
    assert "현재 범위 폭은 약 8분(−202초 ~ +278초)으로 넓어, 예측보다 약 3분 22초 빠른 목표까지 범위 안으로 표시됩니다." in text2
    real = cd.load_params()                                            # 실제 b2_params.json의 값으로도 같은 문장이 나온다
    q10, q90 = real["resid_q10"], real["resid_q90"]
    s2 = cd.format_goal(cd.assess([S(1), S(5), S(9), S(20, 5.2, 1400), S(2, 5.1, 1500)], ASOF, real), 1445, real)[0]
    assert "(%s초 ~ %s초)" % (cd.signed(q10), cd.signed(q90)) in s2


def test_goal_numbers_check_catches_altered_numbers():
    r = _res_with_range()
    text, info = cd.format_goal(r, 1400, P)
    for old, new in [("+45초", "+46초"), ("약 8분", "약 9분"), ("약 3분 20초", "약 3분 21초"), ("목표 23:20", "목표 23:21")]:
        assert old in text, old
        try:
            cd.check_goal_numbers(text.replace(old, new), info)
        except ValueError:
            continue
        raise AssertionError("검사를 통과함: " + old)


def test_run_without_goal_is_unchanged_and_with_goal_only_appends():
    with tempfile.TemporaryDirectory() as tmp:
        path = _csv(tmp, _rows_ok())
        _r0, plain = cd.run_full(path, str(ASOF), P, now=NOW)
        _r1, none_goal = cd.run_full(path, str(ASOF), P, goal=None, now=NOW)
        assert plain == none_goal and "목표 비교" not in plain
        _r2, with_goal = cd.run_full(path, str(ASOF), P, goal="24:00", now=NOW)
        assert with_goal.startswith(plain + "\n") and "목표 비교(목표 24:00(km당 4:48))" in with_goal


def test_goal_with_ineligible_input_and_goal_errors_do_not_crash():
    with tempfile.TemporaryDirectory() as tmp:
        short = _csv(tmp, [(ASOF - cd.DAY - 1800, ASOF - cd.DAY, 3.0, None)])
        _r, text = cd.run_full(short, str(ASOF), P, goal="24:00", now=NOW)
        assert "예측할 수 없습니다" in text and "목표 비교는 예측이 가능할 때만 표시합니다" in text and "명목 범위" not in text
        e = _problem(cd.run_full, _csv(tmp, _rows_ok(), "g.csv"), str(ASOF), P, goal="9:00", now=NOW)
        assert "10분 미만" in e.reason
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cd.main([_csv(tmp, _rows_ok(), "g2.csv"), "--asof", "2025-03-03T00:00:00", "--goal", "abc"])
        assert code == 2 and buf.getvalue().startswith("오류: 목표 형식이 올바르지 않습니다") and "\n해결: " in buf.getvalue()


def test_goal_numbers_come_from_prediction_not_future_values():
    # 목표 비교는 예측 범위(관측 가능한 입력으로 계산)와 목표만 쓴다: 기준 시점 이후 기록을 더해도 결과가 같다
    base = [S(1), S(5), S(9), S(2, 5.2, 1500)]
    later = [{"start": ASOF + 1000, "end": ASOF + 2000, "km": 5.2, "t5": 900.0}]
    t0, _ = cd.format_goal(cd.assess(base, ASOF, P), 1400, P)
    t1, _ = cd.format_goal(cd.assess(base + later, ASOF, P), 1400, P)
    assert t0 == t1


# ---------------------------------------------------------------- 방향 문장: 두 항과 최종 예측의 방향 (다섯 경우)
def _trend_case(past_t5, ref_t5=1500.0):
    r = cd.assess(_sess_x(past_t5, ref_t5, ref_stop=0), ASOF, P)
    text = cd.format_report(r)
    assert cd.check_numbers(text, r)
    line = [l for l in text.split(chr(10)) if "통계적 현상이며, 원인 효과가 아님" in l]
    assert len(line) == 1 and "때문에" not in line[0]
    return r, line[0]


def test_trend_sentence_five_cases_match_final_direction():
    # P: a = -15.0, b = -0.8
    r, l = _trend_case([1500.0])                                   # (가) x = 0
    assert r["x"] == 0 and r["pred"] < r["ref"] and "보정 항은 없고" in l and "기본 변화량(−15.0초)만 반영" in l and "직전 기록보다 15초 빠릅니다" in l
    r, l = _trend_case([1450.0, 1450.0])                           # (나) 직전이 평소보다 50초 느림
    assert r["pred"] < r["ref"] and "50초 느렸던 만큼 보정 항(−40.0초)이 평소 쪽(빠른 쪽)" in l and "기본 변화량(−15.0초)도 같은 방향" in l and "직전 기록보다 55초 빠릅니다" in l
    r, l = _trend_case([1510.0, 1510.0])                           # (다) x = -10: 보정 +8.0 < |a| 15.0
    assert r["pred"] < r["ref"] and abs(r["b_term"]) < abs(r["a_term"]) and "평소보다 10초 빨랐던 만큼 평소 쪽으로 +8.0초 움직였지만" in l and "기본 변화량(−15.0초)이 더 커서" in l and "직전 기록보다 7초 빠릅니다" in l
    r, l = _trend_case([1530.0, 1530.0])                           # (라) x = -30: 보정 +24.0 > |a|
    assert r["pred"] > r["ref"] and abs(r["b_term"]) > abs(r["a_term"]) and "평소 쪽으로 +24.0초 움직였고 기본 변화량(−15.0초)보다 커서" in l and "직전 기록보다 9초 느립니다(평소 쪽)" in l
    r, l = _trend_case([1518.75, 1518.75])                         # (마) 두 항이 상쇄 -> |예상 변화| < 0.5
    assert abs(r["y_hat"]) < 0.5 and "거의 상쇄되어 최종 예측은 직전 기록과 거의 같습니다" in l and "빠릅니다" not in l and "느립니다" not in l


def test_trend_sentence_direction_matches_prediction_for_many_x():
    for m in [1300.0, 1450.0, 1499.0, 1500.0, 1501.0, 1510.0, 1518.0, 1518.75, 1519.0, 1530.0, 1600.0]:
        r, l = _trend_case([m] if m == 1500.0 else [m, m])
        d = r["pred"] - r["ref"]
        word = "거의 같습니다" if (abs(r["y_hat"]) < 0.5 or r["tot_int"] == 0) else ("빠릅니다" if d < 0 else "느립니다")
        assert word in l, (m, d, l)
        assert ("빠릅니다" in l) == (word == "빠릅니다") and ("느립니다" in l) == (word == "느립니다")



# ---------------------------------------------------------------- 조건별 범위 안내 (docs/demo_stratum_note_spec.md)
def _sess_x(past_t5, ref_t5=1500.0, ref_stop=None, n_other_runs=3):
    """직전 기록(ref_t5, 2일 전)과 과거 5km(past_t5 목록, 40일 이상 전)로 만든 세션. 과거 개수 = len(past_t5) + 1."""
    sess = [S(d) for d in (1, 5, 9)][:n_other_runs]
    ref = S(2, 5.2, ref_t5)
    ref["stop"] = ref_stop
    return sess + [ref] + [S(40 + 10 * i, 5.2, t) for i, t in enumerate(past_t5)]


def _notes():
    return cd.load_notes()


def test_notes_json_matches_doc_train_rows_and_selection_rule():
    import make_stratum_notes as mk
    rows = mk.read_train_rows()
    assert len(rows) == 16
    sel = mk.select(rows)
    notes = _notes()
    assert [(n["dim"], n["label"]) for n in notes] == mk.SPEC_STRATA == [(r["dim"], r["label"]) for r in sel]
    for n, r in zip(notes, sel):
        assert (n["cov"], n["ci_lo"], n["ci_hi"], n["n"], n["users"]) == (r["cov"], r["ci_lo"], r["ci_hi"], r["n"], r["users"])
        assert r["n"] >= 30 and r["ci_hi"] < 80.0
    assert [n["cov"] for n in notes] == [70.6, 73.1, 67.8, 39.1]
    assert all(not (r["n"] >= 30 and r["ci_hi"] < 80.0) for r in rows if r not in sel)      # 선정되지 않은 층은 규칙을 만족하지 않는다
    doc = mk.DOC.read_text(encoding="utf-8")
    for n in notes:                                         # 문서에 같은 포함률 [CI]가 train 폴드 밖 행으로 실제 있음
        assert ("| train 폴드 밖 | %s |" % n["label"]) in doc and ("%.1f%% [%.1f%%, %.1f%%]" % (n["cov"], n["ci_lo"], n["ci_hi"])) in doc


def _lines(sess):
    r = cd.assess(sess, ASOF, P)
    return r, cd.stratum_lines(r, _notes())


def test_stratum_a_boundaries():
    for n_other, expect in [(0, "과거 유효 5km가 직전 기록 1개뿐"), (1, "과거 유효 5km가 2~4개뿐"), (3, "과거 유효 5km가 2~4개뿐"), (4, None)]:
        r, (lines, matched) = _lines(_sess_x([1500.0] * n_other, ref_stop=0))
        assert r["n_past"] == n_other + 1
        tag = [l for l in lines if "과거 유효 5km" in l]
        if expect:
            assert len(tag) == 1 and ("(%s)" % expect) in tag[0], (n_other, lines)
        else:
            assert tag == [] and lines == [], (n_other, lines)                    # 5개 이상이면 안내 없음


def test_stratum_b_boundary_120_seconds():
    r, (lines, _m) = _lines(_sess_x([1380.0, 1380.0], ref_stop=0))               # 중앙값 1380 -> x = 120.0 (120 초과 아님)
    assert r["x"] == 120.0 and not any("2분 넘게" in l for l in lines)
    r, (lines, _m) = _lines(_sess_x([1379.0, 1379.0], ref_stop=0))               # x = 121
    assert r["x"] == 121.0 and any("직전 기록이 평소와 2분 넘게 차이" in l and "67.8%" in l for l in lines)
    r, (lines, _m) = _lines(_sess_x([1621.0, 1621.0], ref_stop=0))               # 음수 방향도 절대값 121
    assert r["x"] == -121.0 and any("2분 넘게" in l for l in lines)


def test_stratum_e_boundary_and_missing_stop_info():
    ok = [1500.0] * 4
    r, (lines, _m) = _lines(_sess_x(ok, ref_stop=300))
    assert lines == []                                                             # 정확히 300초는 초과 아님
    r, (lines, _m) = _lines(_sess_x(ok, ref_stop=300.5))
    assert len(lines) == 2 and "직전 기록 세션에 5분 넘는 정지가 있음" in lines[0] and "39.1%" in lines[0] and lines[1] == cd.WIDTH_LINE
    r, (lines, _m) = _lines(_sess_x(ok, ref_stop=None))                           # 정보 없음: 안내 줄 없이 확인 불가 문구만
    assert lines == [cd.NO_STOP_LINE] and "정지 시간 정보가 없어 이 조건은 확인하지 않았습니다" in lines[0]
    assert not any("5분 넘는" in l for l in lines)


def test_multiple_strata_show_all_lines_in_order_and_width_line_once():
    r, (lines, matched) = _lines(_sess_x([1000.0, 1000.0], ref_stop=400))        # 과거 3개, x = 500, 정지 400
    assert [m["dim"] for m in matched] == ["a", "b", "e"]
    assert len(lines) == 4
    assert "2~4개" in lines[0] and "73.1%" in lines[0] and "2분 넘게" in lines[1] and "67.8%" in lines[1] and "5분 넘는" in lines[2] and "39.1%" in lines[2]
    assert lines[3] == cd.WIDTH_LINE and sum(1 for l in lines if l == cd.WIDTH_LINE) == 1
    assert cd.check_stratum_lines(lines, matched, r)
    try:
        cd.check_stratum_lines([l.replace("73.1%", "73.2%") for l in lines], matched, r)
    except ValueError:
        pass
    else:
        raise AssertionError("문구 불일치를 잡아야 함")


def test_stratum_notes_do_not_change_prediction_or_range():
    r0 = cd.assess(_sess_x([1500.0] * 4, ref_stop=0), ASOF, P)                    # 안내 없음
    r1 = cd.assess(_sess_x([1500.0] * 4, ref_stop=900), ASOF, P)                  # 정지 안내만 다름
    assert cd.stratum_lines(r0, _notes())[0] == [] and cd.stratum_lines(r1, _notes())[0] != []
    assert (r0["pred"], r0["lo"], r0["hi"], r0["y_hat"]) == (r1["pred"], r1["lo"], r1["hi"], r1["y_hat"])
    assert r1["hi"] - r1["lo"] == P["resid_q90"] - P["resid_q10"]
    assert abs(r1["lo"] - (r1["pred"] + P["resid_q10"])) < 1e-9 and abs(r1["hi"] - (r1["pred"] + P["resid_q90"])) < 1e-9
    real = cd.load_params()
    assert real["a"] == -15.287228077141389 and real["resid_q10"] == -202.11038214375517 and real["resid_q90"] == 277.9097030360434


def test_stop_sec_column_is_optional_and_validated():
    with tempfile.TemporaryDirectory() as tmp:
        _r, text = cd.run_full(_csv(tmp, _rows_ok()), str(ASOF), P, now=NOW)         # 열 없음: 기존 CSV 그대로 동작
        assert cd.NO_STOP_LINE in text and text.index(cd.NO_STOP_LINE) > text.index("다음 7일 안 5km 예상 기록")
        for bad in ["abc", "-5"]:
            rows = _rows_clean()
            p = _csv_stop(tmp, rows[:-1] + [rows[-1][:4] + (bad,)], "bad.csv")
            e = _problem(cd.run_full, p, str(ASOF), P, now=NOW)
            assert "stop_sec" in e.reason and "0 이상" in e.reason
        _r, with_blank = cd.run_full(_csv_stop(tmp, [r[:4] + (None,) for r in _rows_clean()], "blank.csv"), str(ASOF), P, now=NOW)
        assert with_blank.endswith(cd.NO_STOP_LINE)                              # 열은 있으나 기준 기록의 값이 비어 있음


def test_notes_come_after_prediction_before_goal_and_goal_block_unchanged():
    with tempfile.TemporaryDirectory() as tmp:
        path = _csv_stop(tmp, [r[:4] + (900,) if r[3] else r for r in _rows_clean()])
        _r, plain = cd.run_full(path, str(ASOF), P, now=NOW)
        _r, goal = cd.run_full(path, str(ASOF), P, goal="24:00", now=NOW)
        assert plain.index("이 예측은 원인 분석이 아니며") < plain.index("※ 이 조건") and plain.endswith(cd.WIDTH_LINE)
        assert goal.startswith(plain + "\n") and "목표 비교(목표 24:00(km당 4:48))" in goal and goal.index("※ 이 조건") < goal.index("목표 비교(")


def test_avg_hr_column_is_optional_and_does_not_change_prediction():
    with tempfile.TemporaryDirectory() as tmp:
        rows = _rows_clean()
        with_hr = _csv_stop(tmp, rows, "with_hr.csv")
        text = Path(with_hr).read_text(encoding="utf-8").split(chr(10))
        no_hr = [",".join(c for i, c in enumerate(l.split(",")) if i != 4) for l in text]            # avg_hr(5번째 열) 제거
        p_no = _write(tmp, "no_hr.csv", chr(10).join(no_hr))
        blank = [text[0]] + [",".join("" if i == 4 else c for i, c in enumerate(l.split(","))) for l in text[1:] if l]
        p_blank = _write(tmp, "blank_hr.csv", chr(10).join(blank) + chr(10))
        t0 = cd.run_full(with_hr, str(ASOF), P, now=NOW)[1]
        assert cd.run_full(p_no, str(ASOF), P, now=NOW)[1] == t0 and cd.run_full(p_blank, str(ASOF), P, now=NOW)[1] == t0


# ---------------------------------------------------------------- 12/4 수정: 입력 부족 안내문 숫자 검사 (docs/followup_1204_spec.md)
def test_short_runs_only_with_valid_5km_passes_number_check():
    # 달리기 횟수만 부족(2회), 유효 5km는 충족 -> 수정 전에는 고정 문구 "5km 기록 1회 이상"의 1 때문에 ValueError
    sess = [S(1, 5.2, 1500), S(5)]
    r = cd.assess(sess, ASOF, P)
    assert not r["eligible"] and r["n_runs"] == 2 and len(r["shortfalls"]) == 1 and "2회 부족" in r["shortfalls"][0]
    text = cd.format_report(r)
    assert "5km 기록 1회 이상" in text and cd.check_numbers(text, r)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:                                    # 실행 경로(run)도 오류 없이 입력 부족 안내를 낸다
        rows = [(s["start"], s["end"], s["km"], s["t5"]) for s in sess]
        out = cd.run(_csv(tmp, rows), str(ASOF), P, now=NOW)[1]
        assert "[입력 부족]" in out and "2회 부족" in out


def test_short_text_numbers_come_from_rule_constants_and_template_has_no_one():
    assert "1" not in cd.TEMPLATE_INTS                                           # "1"을 통째로 허용하지 않는다
    assert {str(cd.MIN_RUNS), str(cd.MIN_VALID_5KM), str(cd.WIN_DAYS)} <= cd.RULE_INTS and cd.MIN_VALID_5KM == 1
    r = cd.assess([S(1, 5.2, 1500), S(5)], ASOF, P)
    bad = cd.format_report(r).replace("1회 이상", "7회 이상 3회 이상 9")           # 규칙 상수에 없는 숫자(9)는 여전히 잡힌다
    try:
        cd.check_numbers(bad, r)
        raise AssertionError("규칙 밖 숫자를 못 잡음")
    except ValueError:
        pass
    # 달리기도 5km도 부족한 경우와 5km만 부족한 경우도 계속 통과
    for sess in ([S(1), S(5)], [S(1), S(5), S(9), S(13)]):
        rr = cd.assess(sess, ASOF, P)
        assert not rr["eligible"] and cd.check_numbers(cd.format_report(rr), rr)


CONCLUSION = "이번 cold-start 평가에서 복잡한 모델의 B2 대비 개선을 확인하지 못해 평균 회귀 규칙(B2)을 사용합니다."
OLD_CONCLUSION = "현재 자료로는 지난 4주의 거리·횟수 정보가 이 예측을 더 좋게 만든다는 뚜렷한 증거를 확인하지 못해"


def test_conclusion_sentence_unified_and_no_forbidden_expressions():
    assert cd.CONCLUSION_LINE == CONCLUSION
    sess = [S(1), S(5), S(9), S(20, 5.2, 1400), S(2, 5.1, 1500)]
    r = cd.assess(sess, ASOF, P)
    text = cd.format_report(r)
    assert CONCLUSION in text and OLD_CONCLUSION not in text and cd.check_numbers(text, r)
    line = [l for l in text.split("\n") if CONCLUSION in l][0]
    for w in ["훈련", "처방", "권장", "추천", "때문", "원인", "향상", "나빠", "나았", "동등", "무효", "입증", "효과 없음", "영향 없음", "더 좋", "더 나"]:
        assert w not in line, w
    assert "근거: 최종 평가 결과(docs/final_results_5km.md)" in line
    bad = text.replace(CONCLUSION, CONCLUSION.replace("못해", "못해 ").replace("(B2)", "(B2) 3"))     # 문구가 바뀌면 점검에서 잡힌다
    try:
        cd.check_numbers(bad, r)
        raise AssertionError("결론 문구 변경을 못 잡음")
    except ValueError:
        pass


# ---------------------------------------------------------------- km당 페이스 표시 (표시만 변경, 예측·로그 형식 불변)
def test_pace_per_km_values_and_display():
    assert cd.pace_mmss(1481) == "4:56" and cd.pace_mmss(1759) == "5:52"          # 1481/5 = 296.2, 1759/5 = 351.8
    assert cd.pace_mmss(1482.5) == "4:57" and cd.pace_mmss(1500) == "5:00" and cd.pace_mmss(1499.9) == "5:00"     # 0.5는 올림
    assert cd.with_pace(1481) == "24:41(km당 4:56)" and cd.with_pace(1759) == "29:19(km당 5:52)"


def test_pace_in_report_goal_feedback_summary_and_checked():
    sess = [S(1), S(5), S(9), S(20, 5.2, 1400), S(2, 5.1, 1481)]
    r = cd.assess(sess, ASOF, P)
    text = cd.format_report(r)
    for k in ("pred", "lo", "hi", "m", "ref"):
        assert cd.with_pace(r[k]) in text
    assert cd.check_numbers(text, r)
    bad = text.replace("(km당 %s)" % cd.pace_mmss(r["ref"]), "(km당 %s)" % "9:59", 1)        # 페이스 숫자가 계산값과 다르면 검사가 실패한다
    try:
        cd.check_numbers(bad, r)
        raise AssertionError("틀린 페이스를 못 잡음")
    except ValueError:
        pass
    g_text, info = cd.format_goal(r, 1500, P)
    assert "목표 25:00(km당 5:00)" in g_text and cd.check_goal_numbers(g_text, info)
    try:
        cd.check_goal_numbers(g_text.replace("(km당 5:00)", "(km당 5:01)"), info)
        raise AssertionError("틀린 목표 페이스를 못 잡음")
    except ValueError:
        pass
    fb = {"actual": {"start": ASOF + 2 * cd.DAY, "t5": 1759.0}, "skipped": 0, "n_cands": 1, "elapsed": True}
    f_text, f_info = cd.format_feedback(r, fb, cd.load_quantiles())
    assert "5km 시간 29:19(km당 5:52)" in f_text and cd.check_feedback_numbers(f_text, f_info)
    try:
        cd.check_feedback_numbers(f_text.replace("(km당 5:52)", "(km당 5:53)"), f_info)
        raise AssertionError("틀린 피드백 페이스를 못 잡음")
    except ValueError:
        pass
    assert any("(km당 5:52)" in l for l in f_info["summary"])


def test_pace_does_not_change_prediction_or_log_entry():
    sess = [S(1), S(5), S(9), S(20, 5.2, 1400), S(2, 5.1, 1481)]
    r1 = cd.assess(sess, ASOF, P)
    e = cd.build_log_entry(__file__, "x", ASOF, r1, [], [], sess, NOW, commit=("c", False))
    assert "km" not in " ".join(k for k in e if "pace" in k) and not any("pace" in k or "페이스" in k for k in e)
    assert e["pred_sec"] == int(round(r1["pred"]))


# ---------------------------------------------------------------- 뛴 다음의 피드백 (docs/demo_feedback_spec.md)
# 기본 기록(_rows_ok): 직전 5km 1500초(과거 5km 1개 -> m = 직전) -> 예측 1485초(24:45), 명목 범위 1285 ~ 1765초.
FB_FORBIDDEN = ["훈련", "휴식", "쉬", "권장", "추천", "하세요", "해야", "늘리", "줄이", "늘었", "줄었", "향상", "좋아졌", "나빠졌", "나아졌", "퇴보", "저하",
                "확률", "달성", "때문", "원인", "덕분", "탓", "결과로"]


def _after(days, km, t5, hours=0):
    """기준 시점 이후 달리기 한 줄(시작 = ASOF + days일 + hours시간, 30분 소요)."""
    st = ASOF + days * cd.DAY + hours * 3600
    return (st, st + 1800, km, t5)


def _fb(tmp, extra, now=NOW, name="fb.csv", rows=None):
    path = _csv(tmp, (_rows_ok() if rows is None else rows) + list(extra), name)
    res, text = cd.run_full(path, str(ASOF), P, now=now, feedback=True)
    return res, text, text[text.index("뛴 다음의 피드백("):]


def test_feedback_inside_range_slower_than_prediction():
    with tempfile.TemporaryDirectory() as tmp:
        res, _t, blk = _fb(tmp, [_after(2, 5.2, 1500.0)])
        assert "차이(실제 − 예측): +15초 (음수 = 예측보다 빠름)" in blk and "명목 범위 대비 위치: 범위 안" in blk
        assert "예측: 24:45(km당 4:57) / 명목 80% 범위 21:25(km당 4:17) ~ 29:25(km당 5:53)" in blk and "실제 기록: 1970-04-13 5km 시간 25:00(km당 5:00)" in blk
        assert "학습 자료에서 예측보다 15초 이상 느렸던 경우: " in blk and "(train 폴드 밖 B2 잔차 기준)" in blk
        assert res["feedback"]["pos"] == "in" and res["feedback"]["d"] == 15


def test_feedback_faster_and_slower_than_range():
    with tempfile.TemporaryDirectory() as tmp:
        _r, _t, fast = _fb(tmp, [_after(2, 5.2, 1200.0)])
        assert "차이(실제 − 예측): −285초" in fast and "명목 범위 대비 위치: 범위보다 빠름" in fast and "285초 이상 빨랐던 경우: " in fast
        _r, _t, slow = _fb(tmp, [_after(2, 5.2, 1800.0)])
        assert "차이(실제 − 예측): +315초" in slow and "명목 범위 대비 위치: 범위보다 느림" in slow and "315초 이상 느렸던 경우: " in slow
        _r, _t, edge = _fb(tmp, [_after(2, 5.2, 1765.0)])                      # 범위 끝값(반올림 정수 기준)은 범위 안
        assert "범위 안" in edge
        _r, _t, same = _fb(tmp, [_after(2, 5.2, 1485.0)])
        assert "차이(실제 − 예측): 0초" in same and "예측과 같았습니다" in same and "이상" not in same


def test_feedback_no_record_and_not_elapsed():
    with tempfile.TemporaryDirectory() as tmp:
        _r, _t, blk = _fb(tmp, [_after(2, 3.0, None)])                         # 5km 아님
        assert "다음 7일 안에 비교할 5km 기록이 없습니다" in blk and "아직 7일이 지나지 않았습니다" not in blk and "실제 기록" not in blk
        _r, _t, early = _fb(tmp, [], now=ASOF + 3 * cd.DAY)                    # 7일 미경과
        assert "다음 7일 안에 비교할 5km 기록이 없습니다" in early and "아직 7일이 지나지 않았습니다" in early
        _r, _t, found = _fb(tmp, [_after(1, 5.2, 1500.0)], now=ASOF + 3 * cd.DAY)   # 이미 찾았으면 미경과 문구 없음
        assert "실제 기록" in found and "아직 7일" not in found
        for b in (blk, early, found):                                          # 고정 문장은 항상 출력
            assert all(f in b for f in cd.FB_FIXED) and "다음 7일 안에 5km가 관측된 경우에 한한 비교" in b


def test_feedback_window_boundaries_and_earliest():
    with tempfile.TemporaryDirectory() as tmp:
        extra = [_after(7, 5.2, 1400.0),            # 정확히 asof+7일: 제외([asof, asof+7일))
                 _after(-10, 5.2, 1500.0),          # 기준 시점 전: 제외(예측에는 과거 기록으로 쓰이나 m은 그대로)
                 _after(1, 4.9, 1400.0), _after(1, 5.6, 1400.0),     # 거리 범위 밖: 제외
                 _after(5, 5.2, 1600.0), _after(3, 5.2, 1650.0)]     # 5일 뒤와 3일 뒤: 가장 이른 3일 뒤 기록(1650)을 쓴다
        _r, _t, blk = _fb(tmp, extra, now=ASOF + 30 * cd.DAY)
        assert "5km 시간 27:30" in blk and "차이(실제 − 예측): +165초" in blk and "건너뛰었습니다" not in blk and "1970-04-14" in blk


def test_feedback_skips_runs_without_t5_and_reports_count():
    with tempfile.TemporaryDirectory() as tmp:
        _r, _t, blk = _fb(tmp, [_after(1, 5.2, None), _after(1, 5.3, None, hours=2), _after(2, 5.2, 1500.0)])
        assert "이보다 먼저 뛴 5.0~5.5km 기록 2개는 5km 시간(t5_sec)이 없어 건너뛰었습니다" in blk and "실제 기록" in blk
        _r, _t, only = _fb(tmp, [_after(1, 5.2, None)])                        # t5 있는 기록이 하나도 없음
        assert "비교할 5km 기록이 없습니다" in only and "5.0~5.5km 기록 1개가 있으나 5km 시간(t5_sec)이 없어 비교하지 못했습니다" in only
        _r, _t, later = _fb(tmp, [_after(1, 5.2, 1500.0), _after(2, 5.2, None)])  # 비교 대상 뒤의 t5 없는 기록은 세지 않는다
        assert "건너뛰었습니다" not in later


def test_feedback_extreme_actual_is_not_excluded():
    with tempfile.TemporaryDirectory() as tmp:
        _r, _t, blk = _fb(tmp, [_after(2, 5.2, 6000.0)])
        assert "5km 시간 100:00" in blk and "범위보다 느림" in blk and "느렸던 경우: 1% 미만" in blk


def test_feedback_ineligible_prediction_has_no_comparison():
    with tempfile.TemporaryDirectory() as tmp:
        _r, text, blk = _fb(tmp, [_after(2, 5.2, 1500.0)], rows=[(ASOF - 1800 - cd.DAY, ASOF - cd.DAY, 3.0, None)])
        assert "예측할 수 없습니다" in text and "예측이 없어 비교하지 않습니다" in blk and "실제 기록" not in blk and all(f in blk for f in cd.FB_FIXED)


def test_residual_cdf_interpolation_and_tails():
    q = {"levels_percent": [10, 50, 90], "quantiles_sec": [-100.0, 0.0, 100.0]}
    assert abs(cd.residual_cdf(-50, q) - 30.0) < 1e-9 and abs(cd.residual_cdf(50, q) - 70.0) < 1e-9 and abs(cd.residual_cdf(0, q) - 50.0) < 1e-9
    assert abs(cd.residual_cdf(-100, q) - 10.0) < 1e-9 and abs(cd.residual_cdf(100, q) - 90.0) < 1e-9
    assert cd.residual_cdf(-100.1, q) is None and cd.residual_cdf(100.1, q) is None
    flat = {"levels_percent": [10, 50, 90], "quantiles_sec": [-10.0, -10.0, 10.0]}
    assert 10.0 <= cd.residual_cdf(-10, flat) <= 50.0                           # 같은 값이 이어져도 오류 없이 계산
    real = cd.load_quantiles()
    v = real["quantiles_sec"]
    assert abs(cd.residual_cdf(v[9], real) - 10.0) < 1e-9 and abs(cd.residual_cdf(v[49], real) - 50.0) < 1e-9 and abs(cd.residual_cdf(v[89], real) - 90.0) < 1e-9
    mid = (v[9] + v[10]) / 2
    assert abs(cd.residual_cdf(mid, real) - 10.5) < 1e-6                         # 인접 분위수 사이는 선형


def test_feedback_share_matches_interpolated_table():
    with tempfile.TemporaryDirectory() as tmp:
        q = cd.load_quantiles()
        _r, _t, blk = _fb(tmp, [_after(2, 5.2, 1200.0)])
        f = cd.residual_cdf(-285, q)
        assert "285초 이상 빨랐던 경우: %.1f%%" % f in blk
        _r, _t, blk = _fb(tmp, [_after(2, 5.2, 1800.0)])
        assert "315초 이상 느렸던 경우: %.1f%%" % (100.0 - cd.residual_cdf(315, q)) in blk


def test_feedback_quantile_file_is_valid_and_matches_b2_params():
    q = cd.load_quantiles()
    assert q["levels_percent"] == list(range(1, 100)) and len(q["quantiles_sec"]) == 99 and q["n"] == 1720
    assert all(q["quantiles_sec"][i] <= q["quantiles_sec"][i + 1] for i in range(98))
    real = cd.load_params()
    assert abs(q["quantiles_sec"][9] - real["resid_q10"]) < 1e-3 and abs(q["quantiles_sec"][89] - real["resid_q90"]) < 1e-3     # 범위와 같은 폴드 밖 분포
    assert set(q) == {"source", "n", "levels_percent", "quantiles_sec"}                                                             # ID·행 정보 없음
    try:
        import tempfile as _t
        with _t.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "q.json"
            bad.write_text('{"levels_percent":[1,2],"quantiles_sec":[5.0,1.0]}', encoding="utf-8")
            cd.load_quantiles(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("단조가 아닌 분위수 표를 잡아야 함")


def test_feedback_has_no_forbidden_expressions():
    with tempfile.TemporaryDirectory() as tmp:
        cases = [[_after(2, 5.2, 1500.0)], [_after(2, 5.2, 1200.0)], [_after(2, 5.2, 1800.0)], [_after(2, 5.2, 1485.0)], [_after(2, 5.2, 6000.0)],
                 [], [_after(1, 5.2, None)], [_after(1, 5.2, None), _after(2, 5.2, 1500.0)]]
        blocks = [_fb(tmp, ex)[2] for ex in cases] + [_fb(tmp, [], now=ASOF + 3 * cd.DAY)[2], _fb(tmp, [], rows=[(ASOF - 1800 - cd.DAY, ASOF - cd.DAY, 3.0, None)])[2]]
        for b in blocks:
            bad = [w for w in FB_FORBIDDEN if w in b]
            assert not bad, (bad, b)


def test_without_feedback_flag_output_is_unchanged():
    with tempfile.TemporaryDirectory() as tmp:
        path = _csv(tmp, _rows_ok([_after(2, 5.2, 1500.0)]))
        res0, plain = cd.run_full(path, str(ASOF), P, now=NOW)
        res1, with_fb = cd.run_full(path, str(ASOF), P, now=NOW, feedback=True)
        assert "뛴 다음의 피드백" not in plain and "feedback" not in res0
        assert with_fb.startswith(plain + "\n\n뛴 다음의 피드백(") and with_fb.count("뛴 다음의 피드백(") == 1
        for k in ("pred", "lo", "hi", "y_hat", "ref", "m"):                                  # 예측·범위는 피드백 유무와 무관
            assert res0[k] == res1[k]
        _r, goal_fb = cd.run_full(path, str(ASOF), P, goal="24:00", now=NOW, feedback=True)         # 목표 비교 블록 뒤에 붙는다
        assert goal_fb.index("목표 비교(") < goal_fb.index("뛴 다음의 피드백(")


def test_feedback_number_check_catches_mismatch():
    with tempfile.TemporaryDirectory() as tmp:
        res, _t, blk = _fb(tmp, [_after(2, 5.2, 1500.0)])
        info = res["feedback"]
        assert cd.check_feedback_numbers(blk, info)
        for old, new in [("+15초", "+16초"), ("21:25", "21:26"), ("24:45", "24:46")]:
            try:
                cd.check_feedback_numbers(blk.replace(old, new), info)
            except ValueError:
                continue
            raise AssertionError("검사를 통과함: " + old)


# ---------------------------------------------------------------- 사례표 docs/demo_cases.md
def test_demo_cases_doc_matches_regeneration():
    import make_demo_cases as mc
    doc = (Path(mc.DOC)).read_text(encoding="utf-8")
    assert mc.build() == doc                                                   # make_examples.py로 다시 만든 예시와 같은 표
    assert mc.build() == mc.build()                                            # 결정적
    import make_examples as mx
    keep = mx.OUT
    with tempfile.TemporaryDirectory() as tmp:                                  # make_examples.py로 예시를 처음부터 다시 만들어도 같은 표
        mx.OUT = Path(tmp)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                mx.main()
            assert mc.build() == doc
            for p in keep.glob("*.csv"):
                assert (Path(tmp) / p.name).read_bytes() == p.read_bytes(), p.name
        finally:
            mx.OUT = keep


def test_demo_cases_cover_all_examples_and_reference_existing_tests():
    import make_demo_cases as mc
    import make_examples as mx
    src = Path(__file__).read_text(encoding="utf-8")
    assert [c[0] for c in mc.CASES] == list("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰")
    used = {c[1] for c in mc.CASES}
    assert used == {p.name for p in Path(mx.OUT).glob("*.csv")}                # demo/examples의 CSV가 하나도 빠지지 않음
    cats = {c[2] for c in mc.CASES}
    assert cats == {"정상 예측", "조건별 안내", "예측 불가(자격 미달)", "목표 비교", "뛴 다음의 피드백"}
    names = [t for c in mc.CASES for t in c[5]] + [e[3] for e in mc.input_error_cases()]
    for t in names:
        assert ("def %s(" % t) in src, t                                       # 표에 적은 테스트 이름이 실제로 있음
    assert "정상 예측" in Path(mc.DOC).read_text(encoding="utf-8") and "입력 오류" in Path(mc.DOC).read_text(encoding="utf-8")


def test_demo_cases_forbidden_list_matches_feedback_test_list():
    import make_demo_cases as mc
    assert mc.FORBIDDEN == FB_FORBIDDEN
    doc = Path(mc.DOC).read_text(encoding="utf-8")
    for w in FB_FORBIDDEN:
        assert '"%s"' % w in doc
    for kind in ("처방", "확률", "원인 설명", "실력 변화 판정"):
        assert kind in doc.split("## 3. 이 프로그램이 하지 않는 것")[1]


# ---------------------------------------------------------------- 예측 저장(--log)·결과 연결(--resolve)·상태 표시 (docs/prospective_log_spec.md)
import hashlib as _hashlib
import json as _json

LOG_KEYS = {"logged_at", "asof", "asof_epoch", "csv_sha256", "code_commit", "code_dirty", "params_sha256", "notes_sha256", "status", "pred_sec",
            "range_lo_sec", "range_hi_sec", "notices", "kind", "n_later_sessions",
            "raw_zip_sha256", "export_date", "importer_commit", "created_at_actual", "obs_end_epoch", "obs_end", "supersedes", "supersedes_entry_sha256", "supersede_reason", "entry_sha256"}


def _sha(path):
    return _hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_log(tmp, entries, name="pred.jsonl"):
    p = Path(tmp) / name
    p.write_text("".join(_json.dumps(e, ensure_ascii=False) + "\n" for e in entries), encoding="utf-8")
    return str(p)


def _entry(asof_epoch, status="예측", lo=1285, hi=1765, kind="후향 점검"):
    return {"logged_at": "2026-01-01T00:00:00Z", "asof": str(asof_epoch), "asof_epoch": asof_epoch, "csv_sha256": "x", "code_commit": "c", "code_dirty": False,
            "params_sha256": "p", "notes_sha256": "n", "status": status, "pred_sec": 1485 if status == "예측" else None,
            "range_lo_sec": lo if status == "예측" else None, "range_hi_sec": hi if status == "예측" else None, "notices": [], "kind": kind, "n_later_sessions": 0}


def test_status_tags_input_short_warning_and_unobserved():
    with tempfile.TemporaryDirectory() as tmp:
        _r, text = cd.run_full(_csv(tmp, [(ASOF - 1800 - cd.DAY, ASOF - cd.DAY, 3.0, None)]), str(ASOF), P, now=NOW)
        assert text.startswith("[입력 부족] 예측할 수 없습니다. 부족한 조건:")
        _r, warn = cd.run_full(_csv(tmp, _rows_ok(), "w.csv"), str(ASOF), P, now=NOW)                              # 과거 5km 1개 -> 조건별 안내
        lines = warn.split("\n")
        i = lines.index(cd.WARN_TAG)
        assert lines[i + 1].startswith("※ 이 조건(") and "[조건별 검증 부족: 개발 결과 기준 경고]" in cd.WARN_TAG and "새 자료로 확인되지 않았습니다" in cd.WARN_TAG
        _r, clean = cd.run_full(_csv_stop(tmp, _rows_clean(), "c.csv"), str(ASOF), P, now=NOW)
        assert "[조건별 검증 부족" not in clean and "[입력 부족]" not in clean and "[결과 미관측]" not in clean
        _r, _t, none_el = _fb(tmp, [], now=NOW)                                                              # 7일 지남 + 기록 없음
        assert none_el.split("\n")[1].startswith("[결과 미관측] 다음 7일 안에 비교할 5km 기록이 없습니다")
        _r, _t, none_wait = _fb(tmp, [], now=ASOF + 3 * cd.DAY)                                             # 7일 미경과: 미관측 표시 없음
        assert "[결과 미관측]" not in none_wait and "아직 7일이 지나지 않았습니다" in none_wait
        _r, _t, short = _fb(tmp, [_after(2, 5.2, 1500.0)], rows=[(ASOF - 1800 - cd.DAY, ASOF - cd.DAY, 3.0, None)])
        assert "[입력 부족] 예측이 없어 비교하지 않습니다" in short


def test_screen_first_lines_show_observation_condition_and_cold_start_coverage_only():
    with tempfile.TemporaryDirectory() as tmp:
        res, text = cd.run_full(_csv(tmp, _rows_ok(), "s.csv"), str(ASOF), P, now=NOW)
        lines = text.split("\n")
        assert lines[0].startswith("다음 7일 안 5km 예상 기록: ") and lines[1] == "다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측입니다(명목 80% 범위)"
        assert lines[2] == "실측 포함률 73.9%(cold-start 평가 자료 352건·71명, 이미 열람한 탐색 결과), 개인에게 80%를 보장하지 않음" and "personalized" not in text and "77.8" not in text
        assert (res["pred"], res["lo"], res["hi"]) == (1485.0, 1285.0, 1765.0)                          # 예측·범위는 그대로


def test_log_entry_fields_hashes_and_no_coordinates():
    with tempfile.TemporaryDirectory() as tmp:
        csvp = _csv(tmp, _rows_ok(), "in.csv")
        logp = str(Path(tmp) / "pred.jsonl")
        res, text = cd.run_full(csvp, str(ASOF), P, now=NOW, log=logp, commit=("abc123", False))
        assert text.endswith("예측을 저장했습니다(1번째 줄).")
        raw = Path(logp).read_text(encoding="utf-8")
        assert raw.count("\n") == 1
        e = _json.loads(raw)
        assert set(e) == LOG_KEYS
        assert e["csv_sha256"] == _sha(csvp) and e["params_sha256"] == _sha(cd.PARAMS_PATH) and e["notes_sha256"] == _sha(cd.NOTES_PATH)
        assert e["code_commit"] == "abc123" and e["code_dirty"] is False and e["logged_at"] == "1970-04-21T00:00:00Z"        # NOW = ASOF + 10일
        assert e["status"] == "예측" and e["pred_sec"] == 1485 and e["range_lo_sec"] == 1285 and e["range_hi_sec"] == 1765
        assert e["notices"] == ["과거 5km 1개", "정지 정보 없음"] and e["kind"] == "전향" and e["n_later_sessions"] == 0 and e["asof"] == str(ASOF)
        # 좌표·개별 기록 값은 저장하지 않는다: CSV의 시각·거리·T5 값이 줄 안에 없다
        for needle in ("latitude", "longitude", "heart", "coord", "1500.0", str(int(ASOF - 3 * cd.DAY)), "5.2", "t5"):
            assert needle not in raw, needle
        real = cd.git_commit()                                                                              # 실제 git 호출: 해시 또는 'unknown'
        assert real[0] == "unknown" or len(real[0]) == 40


def test_log_duplicate_skipped_inside_repo_rejected_and_input_short_status():
    with tempfile.TemporaryDirectory() as tmp:
        csvp = _csv(tmp, _rows_ok(), "in.csv")
        logp = str(Path(tmp) / "p.jsonl")
        cd.run_full(csvp, str(ASOF), P, now=NOW, log=logp, commit=("c1", False))
        _r, again = cd.run_full(csvp, str(ASOF), P, now=NOW, log=logp, commit=("c1", False))
        assert again.endswith("이미 저장되어 있습니다(1번째 줄, 같은 기준 시점·입력 파일·코드 커밋).") and len(Path(logp).read_text(encoding="utf-8").splitlines()) == 1
        _r, other = cd.run_full(csvp, str(ASOF), P, now=NOW, log=logp, commit=("c2", True))                    # 코드 커밋이 다르면 별도 줄
        assert other.endswith("예측을 저장했습니다(2번째 줄).") and len(Path(logp).read_text(encoding="utf-8").splitlines()) == 2
        e = _problem(cd.run_full, csvp, str(ASOF), P, now=NOW, log=str(cd.REPO / "demo" / "should_not_exist.mine.jsonl"), commit=("c", False))
        assert "저장소 폴더 안" in e.reason and not (cd.REPO / "demo" / "should_not_exist.mine.jsonl").exists()
        short = _csv(tmp, [(ASOF - 1800 - cd.DAY, ASOF - cd.DAY, 3.0, None)], "short.csv")
        cd.run_full(short, str(ASOF), P, now=NOW, log=logp, commit=("c1", False))
        last = _json.loads(Path(logp).read_text(encoding="utf-8").splitlines()[-1])
        assert last["status"] == "입력 부족" and last["pred_sec"] is None and last["range_lo_sec"] is None and last["notices"] == []


def test_log_kind_prospective_vs_retrospective_and_notice_kinds():
    with tempfile.TemporaryDirectory() as tmp:
        logp = str(Path(tmp) / "k.jsonl")
        cd.run_full(_csv(tmp, _rows_ok(), "a.csv"), str(ASOF), P, now=NOW, log=logp, commit=("c", False))
        cd.run_full(_csv(tmp, _rows_ok([_after(2, 5.2, 1500.0), _after(4, 3.0, None)]), "b.csv"), str(ASOF), P, now=NOW, log=logp, commit=("c", False))
        e1, e2 = (_json.loads(l) for l in Path(logp).read_text(encoding="utf-8").splitlines())
        assert (e1["kind"], e1["n_later_sessions"]) == ("전향", 0) and (e2["kind"], e2["n_later_sessions"]) == ("후향 점검", 2)
        assert (e1["pred_sec"], e1["range_lo_sec"], e1["range_hi_sec"]) == (e2["pred_sec"], e2["range_lo_sec"], e2["range_hi_sec"])   # 예측은 asof 이전 기록만 사용
        assert e1["notices"] == ["과거 5km 1개", "정지 정보 없음"]


def test_resolve_four_states_and_summary_counts():
    with tempfile.TemporaryDirectory() as tmp:
        now = ASOF + 40 * cd.DAY
        data = _csv(tmp, [_after(2, 5.2, 1500.0),            # E1(asof 0): 범위 안
                          _after(12, 5.2, 1200.0),           # E5(asof 10): 범위보다 빠름
                          _after(27, 5.2, 1900.0)], "d.csv")  # E6(asof 25): 범위보다 느림
        e = [_entry(ASOF), _entry(ASOF + 20 * cd.DAY), _entry(ASOF + 35 * cd.DAY), _entry(ASOF, status="입력 부족"), _entry(ASOF + 10 * cd.DAY), _entry(ASOF + 25 * cd.DAY)]
        rows, text = cd.resolve(_write_log(tmp, e), data, now=now)
        assert [r["state"] for r in rows] == ["결과 관측", "결과 미관측", "7일 미경과", "입력 부족", "결과 관측", "결과 관측"]
        assert [r["pos"] for r in rows] == ["in", None, None, None, "fast", "slow"]
        assert "전체 예측 수: 6" in text and "입력 부족: 1" in text and "결과 관측: 3 (명목 범위 안 1 / 범위보다 빠름 1 / 범위보다 느림 1), 독립 결과 수: 3" in text
        assert "결과 미관측: 1" in text and "7일 미경과: 1" in text and cd.ONE_PERSON_LINE in text
        assert "실패나 적중으로 세지 않음" in text


def test_resolve_shared_outcome_session_counts_independent_results_once():
    with tempfile.TemporaryDirectory() as tmp:
        data = _csv(tmp, [_after(12, 5.2, 1200.0), _after(30, 5.2, 1500.0)], "d.csv")
        e = [_entry(ASOF + 10 * cd.DAY), _entry(ASOF + 11 * cd.DAY), _entry(ASOF + 28 * cd.DAY)]       # 앞의 둘은 12일째 5km를 같이 정답으로 씀
        rows, text = cd.resolve(_write_log(tmp, e), data, now=ASOF + 60 * cd.DAY, detail=True)
        assert [r["shared"] for r in rows] == [True, True, False]
        assert "결과 관측: 3 (" in text and "독립 결과 수: 2" in text and "정답으로 공유한 예측: 2개" in text
        detail = text.split("번호 | 종류")[1]
        assert detail.count("공유") == 3 and detail.count(" | 공유") == 3          # 헤더의 '공유' 1회 + 공유 표시 2줄
        assert "1485" not in text and "1285" not in text                           # 점예측·범위 값은 나열하지 않는다


def test_resolve_seven_day_boundaries_and_unobserved_not_counted_as_result():
    with tempfile.TemporaryDirectory() as tmp:
        at7 = _csv(tmp, [_after(7, 5.2, 1500.0)], "at7.csv")                       # 정확히 asof+7일에 시작: 제외
        rows, text = cd.resolve(_write_log(tmp, [_entry(ASOF)]), at7, now=ASOF + 8 * cd.DAY)
        assert rows[0]["state"] == "결과 미관측" and "결과 관측: 0 (" in text and "독립 결과 수: 0" in text
        just = _csv(tmp, [(ASOF + 7 * cd.DAY - 1, ASOF + 7 * cd.DAY + 1800, 5.2, 1500.0)], "just.csv")      # 1초 전에 시작: 포함
        rows, _t = cd.resolve(_write_log(tmp, [_entry(ASOF)], "j.jsonl"), just, now=ASOF + 8 * cd.DAY)
        assert rows[0]["state"] == "결과 관측"
        empty = _csv(tmp, [_after(2, 3.0, None)], "none.csv")
        r1, _t = cd.resolve(_write_log(tmp, [_entry(ASOF)], "e1.jsonl"), empty, now=ASOF + 7 * cd.DAY)         # now == asof+7일 -> 7일 지남
        r2, _t = cd.resolve(_write_log(tmp, [_entry(ASOF)], "e2.jsonl"), empty, now=ASOF + 7 * cd.DAY - 1)     # 1초 모자람 -> 미경과
        assert r1[0]["state"] == "결과 미관측" and r2[0]["state"] == "7일 미경과"
        # 5.0~5.5km인데 t5가 없는 기록만 있으면 결과 미관측이며 그 사실만 덧붙인다(적격 기록 선택·기간 연장 없음)
        no_t5 = _csv(tmp, [_after(2, 5.2, None), _after(9, 5.2, 1500.0)], "not5.csv")
        rows, text = cd.resolve(_write_log(tmp, [_entry(ASOF)], "n.jsonl"), no_t5, now=ASOF + 30 * cd.DAY)
        assert rows[0]["state"] == "결과 미관측" and "t5_sec가 없는 예측: 1개" in text


def test_resolve_split_by_kind_sums_and_forbidden_expressions():
    with tempfile.TemporaryDirectory() as tmp:
        data = _csv(tmp, [_after(2, 5.2, 1500.0)], "d.csv")
        e = [_entry(ASOF, kind="전향"), _entry(ASOF + 30 * cd.DAY, kind="전향"), _entry(ASOF, kind="후향 점검"), _entry(ASOF, status="입력 부족", kind="후향 점검")]
        rows, text = cd.resolve(_write_log(tmp, e), data, now=ASOF + 60 * cd.DAY, detail=True)
        assert "전향 2개: 입력 부족 0, 결과 관측 1(독립 결과 수 1), 결과 미관측 1, 7일 미경과 0" in text
        assert "후향 점검 2개: 입력 부족 1, 결과 관측 1(독립 결과 수 1), 결과 미관측 0, 7일 미경과 0" in text
        bad = [w for w in FB_FORBIDDEN if w in text]
        assert not bad, bad
        for w in ("적중률", "정확도", "성공률", "실패율"):
            assert w not in text


def test_resolve_cli_errors_and_end_to_end_log_then_resolve():
    with tempfile.TemporaryDirectory() as tmp:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert cd.main(["--resolve", str(Path(tmp) / "none.jsonl"), "--data", str(Path(tmp) / "d.csv")]) == 2
        assert buf.getvalue().startswith("오류: 저장 파일을 찾을 수 없습니다")
        bad = Path(tmp) / "bad.jsonl"
        bad.write_text('{"a": 1}\n', encoding="utf-8")
        data = _csv(tmp, _rows_ok([_after(2, 5.2, 1500.0)]), "d.csv")
        for argv, frag in ((["--resolve", str(bad), "--data", data], "1번째 줄을 읽을 수 없습니다"), (["--resolve", str(bad)], "--resolve에는 --data CSV가 필요합니다")):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                assert cd.main(argv) == 2
            assert frag in buf.getvalue() and "Traceback" not in buf.getvalue()
        logp = str(Path(tmp) / "e2e.jsonl")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert cd.main([data, "--asof", str(ASOF), "--log", logp]) == 0
        assert buf.getvalue().rstrip("\n").endswith("예측을 저장했습니다(1번째 줄).")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert cd.main(["--resolve", logp, "--data", data]) == 0
        out = buf.getvalue()
        assert "전체 예측 수: 1" in out and "결과 관측: 1 (명목 범위 안 1 / 범위보다 빠름 0 / 범위보다 느림 0), 독립 결과 수: 1" in out and "후향 점검 1개" in out
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert cd.main([data, "--asof", str(ASOF)]) == 0                                             # --log가 없으면 저장하지 않는다
        assert "저장" not in buf.getvalue()


# ---------------------------------------------------------------- 요약 화면 + 자세히 보기 (docs/demo_screen_spec.md)
def _example_cases():
    """(CSV 이름, 목표, 피드백 여부, 요약 출력 파일 이름) 전체 목록."""
    import make_examples as mx
    return [(c, g, False, o) for c, g, o in mx.OUTPUTS] + [(c, None, True, o) for c, o in mx.FEEDBACK_OUTPUTS]


def _cli_text(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert cd.main(argv) == 0
    return buf.getvalue()


def _example_argv(csv_name, goal, fb, extra=()):
    import make_examples as mx
    return [str(Path(mx.OUT) / csv_name), "--asof", mx.ASOF_TEXT] + (["--goal", goal] if goal else []) + (["--feedback"] if fb else []) + list(extra)


def test_example_outputs_match_live_runs_and_cover_each_stratum():
    import make_examples as mx
    ex = Path(mx.OUT)
    seen, full = {}, {}
    for csv_name, goal, fb, out_name in _example_cases():
        text = _cli_text(_example_argv(csv_name, goal, fb))
        assert (ex / out_name).read_text(encoding="utf-8") == text, out_name                               # 요약 화면 = 기본 출력
        _r, legacy = cd.run_full(str(ex / csv_name), mx.ASOF_TEXT, goal=goal, feedback=fb)
        assert (ex / mx.full_name(out_name)).read_text(encoding="utf-8") == legacy + "\n", out_name        # 기존 전체 출력은 그대로
        seen[out_name], full[out_name] = text, legacy
    keys = {"ex5_past1.out.txt": "직전 기록 1개뿐", "ex6_past3.out.txt": "2~4개뿐", "ex7_far_from_usual.out.txt": "2분 넘게", "ex8_long_stop.out.txt": "5분 넘는 정지"}
    for name, frag in keys.items():
        assert frag in seen[name] and "학습 자료 교차검증 포함률" in seen[name] and cd.WIDTH_LINE in full[name], name
    assert "[상태] 특이 조건 없음" in seen["ex9_no_note.out.txt"] and "[안내] 조건별 안내 없음" in seen["ex9_no_note.out.txt"] and "※" not in full["ex9_no_note.out.txt"]
    assert cd.NO_STOP_LINE[2:] in seen["ex1_steady.out.txt"] and "과거 유효 5km가 2~4개뿐" in seen["ex1_steady.out.txt"]
    assert "평소 쪽으로 +5.5초 움직였지만" in full["ex11_trend_smaller_a.out.txt"] and "직전 기록보다 10초 빠릅니다" in full["ex11_trend_smaller_a.out.txt"]
    assert "직전 기록보다" in full["ex12_trend_larger_a.out.txt"] and "느립니다(평소 쪽)" in full["ex12_trend_larger_a.out.txt"]
    assert seen["ex10_multi.out.txt"].count("학습 자료 교차검증 포함률") == 3


def test_feedback_example_outputs_match_live_runs():
    import make_examples as mx
    ex = Path(mx.OUT)
    for csv_name, out_name in mx.FEEDBACK_OUTPUTS:
        text = _cli_text([str(ex / csv_name), "--asof", mx.ASOF_TEXT, "--feedback"])
        assert (ex / out_name).read_text(encoding="utf-8") == text, out_name
        plain = _cli_text([str(ex / csv_name), "--asof", mx.ASOF_TEXT])
        assert text.startswith(plain.rstrip("\n") + "\n\n[뛴 다음의 피드백]")          # 요약 화면 부분은 --feedback 없는 출력과 같다
    assert "범위 안" in (ex / mx.FEEDBACK_OUTPUTS[0][1]).read_text(encoding="utf-8") and "범위보다 빠름" in (ex / mx.FEEDBACK_OUTPUTS[1][1]).read_text(encoding="utf-8")


def test_summary_keeps_required_phrases_status_and_line_budget():
    import make_examples as mx
    for csv_name, goal, fb, out_name in _example_cases():
        res, text = cd.run(str(Path(mx.OUT) / csv_name), mx.ASOF_TEXT, goal=goal, feedback=fb)
        base = text.split("\n\n")[0].split("\n")
        assert len(base) <= 12, (out_name, len(base))                                                    # 기본 요약은 10줄 안팎
        labels = [l.split(" ")[0] for l in base if l.startswith("[")]
        assert labels == ["[결과]", "[상태]", "[안내]", "[근거]" if res["eligible"] else "[해결]", "[주의]"], (out_name, labels)
        status = [l for l in base if l.startswith("[상태]")][0]
        assert "원인 분석·훈련 처방이 아닙니다" in text and "[상태]" in text
        if res["eligible"]:
            for frag in ("다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측", "명목 80% 범위", "실측 포함률 75.3%(cold-start 평가 자료 352건·71명, 이미 열람한 탐색 결과)", "개인에게 80%를 보장하지 않음"):
                assert frag in text, (out_name, frag)
            assert (cd.STATUS_WARN in status) == bool(res["_parts"]["matched"])
            assert cd.STATUS_SHORT not in status
        else:
            assert cd.STATUS_SHORT in status and "예측할 수 없습니다" in base[0]
        if not res["_parts"]["matched"] and res["eligible"] and not (fb and res["_parts"]["fb"][1]["unobserved"]):
            assert status == "[상태] " + cd.NO_SPECIAL
        assert "personalized" not in text and "77.8" not in text
        if goal:
            assert "달성 확률이나 달성 가능 여부를 뜻하지 않으며, 훈련 처방을 제공하지 않습니다" in text and "[목표 비교] 목표 " in text
        if fb:
            assert all(f in text for f in cd.FB_FIXED) and "[뛴 다음의 피드백]" in text


def test_detail_shows_every_legacy_line_unchanged():
    import make_examples as mx
    for csv_name, goal, fb, out_name in _example_cases():
        ex = Path(mx.OUT)
        legacy = (ex / mx.full_name(out_name)).read_text(encoding="utf-8")                              # 요약 도입 직전의 출력(고정 파일)
        summary = (ex / out_name).read_text(encoding="utf-8")
        detail = _cli_text(_example_argv(csv_name, goal, fb, ["--detail"]))
        lines = detail.split("\n")
        missing = [l for l in legacy.split("\n") if l.strip() and l not in lines]
        assert not missing, (out_name, missing[:2])                                                     # 기존 출력의 어떤 줄도 빠지지 않는다
        assert cd.DETAIL_HEAD in lines and legacy.split("\n")[0] in detail.split(cd.DETAIL_HEAD)[1]
        assert lines[0] == summary.split("\n")[0] and cd.DETAIL_TAIL in detail and cd.SUMMARY_TAIL not in detail
        assert detail.split(cd.DETAIL_HEAD + "\n")[1].rstrip("\n") == legacy.rstrip("\n")             # 자세히 보기 본문 = 기존 전체 출력
        assert len(lines) > len(summary.split("\n"))


def test_summary_notice_line_has_coverage_counts_and_development_label():
    import make_examples as mx
    t = _cli_text([str(Path(mx.OUT) / "ex7_far_from_usual.csv"), "--asof", mx.ASOF_TEXT])
    n = [s for s in cd.load_notes() if s["dim"] == "b"][0]
    assert ("직전 기록이 평소와 2분 넘게 차이: 학습 자료 교차검증 포함률 %.1f%%(%d건/%d명, 개발 결과)" % (n["cov"], n["n"], n["users"])) in t
    assert "556건/180명" in t and "[상태] [조건별 검증 부족: 개발 결과 기준 경고]" in t


def test_summary_status_variants_and_unobserved_with_feedback():
    with tempfile.TemporaryDirectory() as tmp:
        _r, short = cd.run(_csv(tmp, [(ASOF - 1800 - cd.DAY, ASOF - cd.DAY, 3.0, None)]), str(ASOF), P, now=NOW)
        assert "[상태] [입력 부족]" in short and "[안내] 부족한 조건:" in short and "[해결] " + cd.FIX_SUMMARY in short and "[근거]" not in short and "예측할 수 없습니다" in short
        assert "지정하세요" not in short and "추가하세요" not in short and short.count("예측할 수 있습니다") == 1      # 명령형이 아닌 문장
        _r, warn = cd.run(_csv(tmp, _rows_ok(), "w.csv"), str(ASOF), P, now=NOW)
        assert "[상태] [조건별 검증 부족: 개발 결과 기준 경고]" in warn and "과거 유효 5km가 직전 기록 1개뿐: 학습 자료 교차검증 포함률 70.6%(109건/109명, 개발 결과)" in warn
        _r, clean = cd.run(_csv_stop(tmp, _rows_clean(), "c.csv"), str(ASOF), P, now=NOW)
        assert "[상태] 특이 조건 없음" in clean and "[안내] 조건별 안내 없음" in clean
        _r, unobs = cd.run(_csv_stop(tmp, _rows_clean(), "c2.csv"), str(ASOF), P, now=NOW, feedback=True)               # 7일 지남 + 적격 기록 없음
        assert "[상태] [결과 미관측]" in unobs and "[결과 미관측] 다음 7일 안에 비교할 5km 기록이 없습니다" in unobs
        _r, wait = cd.run(_csv_stop(tmp, _rows_clean(), "c3.csv"), str(ASOF), P, now=ASOF + 3 * cd.DAY, feedback=True)  # 7일 미경과: 미관측 아님
        assert "[상태] 특이 조건 없음" in wait and "(아직 7일이 지나지 않았습니다)" in wait
        _r, both = cd.run(_csv(tmp, _rows_ok(), "b.csv"), str(ASOF), P, now=NOW, feedback=True)
        assert "[상태] [조건별 검증 부족: 개발 결과 기준 경고] [결과 미관측]" in both
        _r, sg = cd.run(_csv(tmp, [(ASOF - 1800 - cd.DAY, ASOF - cd.DAY, 3.0, None)], "g.csv"), str(ASOF), P, now=NOW, goal="24:00", feedback=True)
        assert "[목표 비교] 예측이 가능할 때만 표시합니다" in sg and "[입력 부족] 예측이 없어 비교하지 않습니다" in sg


def test_summary_numbers_are_checked_against_full_output():
    with tempfile.TemporaryDirectory() as tmp:
        res, text = cd.run(_csv(tmp, _rows_ok(), "n.csv"), str(ASOF), P, now=NOW)
        P_ = res["_parts"]
        assert cd.check_summary_numbers(text, P_["core"], cd.load_notes())
        for old, new in (("24:45", "24:46"), ("73.9%", "74.9%"), ("109건", "110건")):
            try:
                cd.check_summary_numbers(text.replace(old, new), P_["core"], cd.load_notes())
            except ValueError:
                continue
            if old in text:
                raise AssertionError("검사를 통과함: " + old)


def test_summary_has_no_forbidden_expressions_outside_negated_sentences():
    import make_examples as mx
    skip = ("[주의]", "달성 확률이나 달성 가능 여부를 뜻하지 않으며")                                          # '원인·처방 아님'을 알리는 부정 문장(필수 문구)만 예외
    for csv_name, goal, fb, out_name in _example_cases():
        text = (Path(mx.OUT) / out_name).read_text(encoding="utf-8")
        for l in text.split("\n"):
            if any(a in l for a in skip):
                continue
            bad = [w for w in FB_FORBIDDEN if w in l]
            assert not bad, (out_name, bad, l)


def test_log_line_stays_last_with_summary_and_detail():
    with tempfile.TemporaryDirectory() as tmp:
        csvp = _csv(tmp, _rows_ok(), "in.csv")
        _r, text = cd.run(csvp, str(ASOF), P, now=NOW, log=str(Path(tmp) / "p.jsonl"), commit=("c", False))
        assert text.endswith("예측을 저장했습니다(1번째 줄).") and text.index("[주의]") < text.index("예측을 저장했습니다")
        _r, det = cd.run(csvp, str(ASOF), P, now=NOW, log=str(Path(tmp) / "p2.jsonl"), commit=("c", False), detail=True)
        assert det.endswith("예측을 저장했습니다(1번째 줄).") and det.count("예측을 저장했습니다") == 1


def test_screen_spec_example_blocks_match_live_example_1():
    doc = (Path(cd.REPO) / "docs" / "demo_screen_spec.md").read_text(encoding="utf-8")
    import make_examples as mx
    ex = Path(mx.OUT)
    nl = chr(10)
    blocks = [b.split(nl + "```")[0] for b in doc.split("```text" + nl)[1:]]
    assert blocks[0] == (ex / "ex1_steady.full.txt").read_text(encoding="utf-8").rstrip(nl)
    assert blocks[1] == _cli_text(_example_argv("ex1_steady.csv", None, False)).rstrip(nl)
    for frag in ("다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측", "실측 포함률 75.3%(cold-start 평가 자료 352건·71명, 이미 열람한 탐색 결과)", "개인에게 80%를 보장하지 않음", "원인 분석·훈련 처방이 아닙니다", "[상태]"):
        assert frag in doc                       # 사양의 필수 문구 목록이 코드와 같은 문구를 쓴다


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print("ok", n)
    print(len(tests), "tests passed")
