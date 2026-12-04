# -*- coding: utf-8 -*-
"""scripts/71_model_preds_log.py 테스트(합성 CSV·가상 시각, 학습은 가짜 예측 함수로 대체; 적합 일치 확인은 71번 실행 때 data/ 로 따로 한다).
사양: docs/followup_1122_spec.md 1절. `python demo/test_model_preds_log.py`로 실행된다(pytest 불필요). 연구 모듈(42·43) import에 numpy/pandas/torch가 필요하다."""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import coach_demo as cd  # noqa: E402
import test_coach_demo as tc  # noqa: E402

_spec = importlib.util.spec_from_file_location("p71", HERE.parent / "scripts" / "71_model_preds_log.py")
p71 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p71)

DAY = cd.DAY
ASOF = 345600 + 20 * 604800                      # 평가 격자(MONDAY0 + k주)의 월요일 00:00
FIT = ({}, {}, {"final_preds_max_abs_diff": 0.0, "per_model_max_abs_diff": {}, "train_rows": 1720, "train_users": 278, "test_rows": 352, "hp_sha256": "x"})
STUB = {"Ridge": -10.0, "GBM": -5.0, "MLP": 3.0}


def stub_fit(tr, X, hp):
    return {m: [v] * len(X) for m, v in STUB.items()}


p71.fit_predict_basic = stub_fit               # 학습을 가짜 함수로 대체(입력 11개를 만드는 쪽만 실제 함수)


def rows_ok(asof=ASOF):
    return [(asof - d * DAY - 1800, asof - d * DAY, km, t5) for d, km, t5 in [(1, 3.0, None), (5, 3.5, None), (9, 4.0, None), (3, 5.2, 1500.0)]]


def csv_path(tmp, rows, name="s.csv", hr="150"):
    """tc._csv와 같은 형식에 avg_hr 값을 고를 수 있게 한 합성 CSV(hr = 문자열, 빈 문자열이면 값 없음)."""
    lines = [tc.HEADER] + ["%s,%s,%s,1500,%s,%s" % (s, e, km, hr if not isinstance(hr, dict) else hr.get((s, e), "150"), "" if t5 is None else t5) for s, e, km, t5 in rows]
    p = Path(tmp) / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(p)


def run(csv, asof=ASOF, log=None, b2=None, now=None):
    return p71.run(csv, str(asof), log, b2, now=ASOF if now is None else now, fitted=FIT)


# ---- 입력 11개가 평가 파이프라인(build_dataset)으로 계산되고 자리표시 기록·기준 시점 이후 기록이 영향을 주지 않는다
def test_inputs_use_build_dataset_and_ignore_placeholder_and_later_records():
    with tempfile.TemporaryDirectory() as tmp:
        r = p71.compute_inputs(csv_path(tmp, rows_ok()), ASOF, ASOF)
        assert r["ok"] and r["row"]["n_runs"] == 4 and abs(r["row"]["total_km"] - 15.7) < 1e-9 and r["row"]["t5_ref"] == 1500.0
        assert r["row"]["t5_ref_minus_m"] == 0.0 and r["row"]["mean_hr"] == 150.0 and r["row"]["longest_km"] == 5.2        # 과거 5km 1개 -> m = 기준 기록
        assert len(r["row"]) == 11 and set(r["row"]) == set(p71.research()["m40"].SETS["기본(11)"])
        # 기준 시점 이후 기록(후향 점검)이 있어도 입력은 같다
        later = rows_ok() + [(ASOF + 2 * DAY, ASOF + 2 * DAY + 1800, 5.3, 1400.0), (ASOF + 4 * DAY, ASOF + 4 * DAY + 1800, 3.0, None)]
        r2 = p71.compute_inputs(csv_path(tmp, later, "later.csv"), ASOF, ASOF + 30 * DAY)
        assert r2["ok"] and r2["row"] == r["row"] and r2["t5_ref"] == r["t5_ref"]
        # 과거 5km가 2개면 m이 중앙값으로 바뀐다(평가 파이프라인의 규칙)
        two = rows_ok() + [(ASOF - 20 * DAY - 1800, ASOF - 20 * DAY, 5.1, 1700.0)]
        r3 = p71.compute_inputs(csv_path(tmp, two, "two.csv"), ASOF, ASOF)
        assert r3["ok"] and r3["row"]["n_runs"] == 5 and r3["row"]["t5_ref_minus_m"] == -100.0                          # 기준 1500, m = 중앙값(1500, 1700) = 1600


# ---- 입력 부족: 결측 대체 없이 사유를 기록한다 (심박 없음, 자격 미달, 격자 아님)
def test_input_short_reasons_without_imputation_and_no_range():
    with tempfile.TemporaryDirectory() as tmp:
        rows = rows_ok()
        hr = {(rows[0][0], rows[0][1]): ""}                                              # 직전 28일 달리기 하나의 평균 심박이 비어 있음
        entry, text, code = run(csv_path(tmp, rows, "hr.csv", hr=hr))
        assert code == 0
        for m in p71.MODELS:
            v = entry["models"][m]
            assert v["status"] == "입력 부족" and v["pred_sec"] is None and v["pred_change_sec"] is None and v["reason"] == "평균 심박 없음: 직전 28일 달리기 4개 중 1개", v
        assert "범위" not in json.dumps(entry["models"], ensure_ascii=False) and "range" not in json.dumps(entry)             # 모델에는 범위 필드가 없다
        e2, _t, _c = run(csv_path(tmp, rows[:3], "short.csv"))
        assert all(v["status"] == "입력 부족" and v["reason"].startswith("자격 미달") for v in e2["models"].values())
        e3, _t, _c = run(csv_path(tmp, rows_ok(ASOF + 3600), "off.csv"), asof=ASOF + 3600, now=ASOF + 3600)
        assert all(v["reason"] == "기준 시점이 평가 격자의 월요일 00:00이 아님" for v in e3["models"].values())


# ---- 예측이 있으면 예측 = 기준 기록 + 예상 변화, 로그 필드와 B2 줄 연결
def test_prediction_fields_and_b2_link():
    with tempfile.TemporaryDirectory() as tmp:
        csv = csv_path(tmp, rows_ok(), "ok.csv", hr="150")
        b2log, mlog = str(Path(tmp) / "b2.jsonl"), str(Path(tmp) / "models.jsonl")
        res, _t = cd.run_full(csv, str(ASOF), tc.P, now=ASOF, log=b2log, commit=("c1", False))
        b2line = json.loads(Path(b2log).read_text(encoding="utf-8").splitlines()[0])
        entry, text, code = run(csv, log=mlog, b2=b2log)
        assert code == 0 and "저장했습니다(1번째 줄)" in text
        assert entry["models"]["Ridge"] == {"status": "예측", "pred_sec": 1490, "pred_change_sec": -10.0, "reason": None}
        assert entry["models"]["MLP"]["pred_sec"] == 1503 and entry["models"]["GBM"]["pred_sec"] == 1495
        assert entry["b2_entry_sha256"] == b2line["entry_sha256"] and entry["b2_pred_sec"] == b2line["pred_sec"] and entry["b2_link"] == "연결됨"
        for k in ("asof", "asof_epoch", "csv_sha256", "raw_zip_sha256", "code_commit", "created_at_actual", "obs_end", "obs_end_epoch", "entry_sha256", "fit_check", "freeze_tag"):
            assert k in entry, k
        assert entry["obs_end_epoch"] == ASOF + 7 * DAY and entry["entry_sha256"] == cd.entry_digest(entry) and entry["fit_check"]["final_preds_max_abs_diff"] == 0.0
        assert not ({"lat", "lon", "latitude", "longitude", "start_time", "t5_sec", "distance_km"} & set(entry))                                     # 좌표·개별 기록 값 없음
        e2, _t, _c = run(csv, log=mlog)                                                                                     # B2 로그 없이: 연결 없음 표시
        assert e2["b2_entry_sha256"] is None and e2["b2_link"] in ("B2 로그 미지정",)


# ---- 추가 모드: 같은 입력은 추가하지 않고, 바뀐 입력은 이전 줄을 가리키는 새 줄, 저장소 안 경로 거부, 변조 탐지
def test_append_only_supersedes_inside_repo_rejected_and_tamper_detected():
    with tempfile.TemporaryDirectory() as tmp:
        mlog = str(Path(tmp) / "models.jsonl")
        c1 = csv_path(tmp, rows_ok(), "a.csv", hr="150")
        e1, _t, _c = run(c1, log=mlog)
        before = Path(mlog).read_bytes()
        _e, text, _c = run(c1, log=mlog)
        assert "이미 저장되어 있습니다(1번째 줄" in text and Path(mlog).read_bytes() == before
        c2 = csv_path(tmp, rows_ok() + [(ASOF - 15 * DAY - 1800, ASOF - 15 * DAY, 3.0, None)], "b.csv", hr="150")       # 입력 CSV가 달라짐
        e2, _t, _c = run(c2, log=mlog)
        assert Path(mlog).read_bytes().startswith(before) and len(Path(mlog).read_text(encoding="utf-8").splitlines()) == 2
        assert e2["supersedes"] == 1 and e2["supersedes_entry_sha256"] == e1["entry_sha256"] and "csv_sha256" in e2["supersede_reason"]
        try:
            run(c1, log=str(cd.REPO / "demo" / "should_not_exist.mine.jsonl"))
            raise AssertionError("저장소 안 경로가 거부되어야 함")
        except cd.InputProblem as e:
            assert "저장소 폴더 안" in e.reason
        d = json.loads(Path(mlog).read_text(encoding="utf-8").splitlines()[0])
        d["asof_epoch"] = ASOF + 7 * DAY
        Path(mlog).write_text(json.dumps(d, ensure_ascii=False) + "\n", encoding="utf-8")
        try:
            p71.load_models_log(mlog)
            raise AssertionError("변조가 탐지되어야 함")
        except cd.InputProblem as e:
            assert "저장 뒤 바뀐" in e.reason


# ---- 결과 연결: coach_demo.find_actual 재사용, 상태 4종, 독립 결과 수
def test_resolve_uses_find_actual_and_four_states():
    assert p71.cd.find_actual is cd.find_actual and p71.cd.sha256_file is cd.sha256_file         # 같은 함수(수정 없이 import)
    with tempfile.TemporaryDirectory() as tmp:
        mlog = str(Path(tmp) / "models.jsonl")
        ok_csv = csv_path(tmp, rows_ok(), "ok.csv", hr="150")
        run(ok_csv, log=mlog)                                                                    # 줄 1: 예측(asof = ASOF)
        short = csv_path(tmp, rows_ok(ASOF + 7 * 604800)[:3], "short.csv")
        p71.cd.append_log(mlog, p71.build_entry(short, "x", ASOF + 7 * 604800, dict(ok=False, reason="자격 미달: 테스트", row=None), None, FIT[2], ("B2 줄 없음",) and (None, None, "B2 줄 없음"), ASOF + 7 * 604800))   # 줄 2: 입력 부족
        run(csv_path(tmp, rows_ok(ASOF + 14 * 604800), "n.csv", hr="150"), asof=ASOF + 14 * 604800, log=mlog, now=ASOF + 14 * 604800)       # 줄 3: 예측(결과 없음)
        run(csv_path(tmp, rows_ok(ASOF + 21 * 604800), "w.csv", hr="150"), asof=ASOF + 21 * 604800, log=mlog, now=ASOF + 21 * 604800)       # 줄 4: 예측(7일 미경과)
        # 데이터: 줄 1의 7일 창에 범위 밖 거리·t5 없는 후보를 먼저 두고, 첫 적격 기록(1일 뒤 5.2km, 1400초)이 정답
        data = tc._csv(tmp, rows_ok() + [(ASOF + 1 * DAY, ASOF + 1 * DAY + 1800, 4.9, 1300.0), (ASOF + 2 * DAY, ASOF + 2 * DAY + 1800, 5.2, None),
                                         (ASOF + 3 * DAY, ASOF + 3 * DAY + 1800, 5.2, 1400.0), (ASOF + 4 * DAY, ASOF + 4 * DAY + 1800, 5.2, 1600.0)], "d.csv")
        now = ASOF + 21 * 604800 + 3 * DAY
        rows, text = p71.resolve(mlog, data, now=now)
        assert [r["state"] for r in rows] == ["결과 관측", "입력 부족", "결과 미관측", "7일 미경과"], [r["state"] for r in rows]
        assert rows[0]["actual_t5"] == 1400 and rows[0]["actual_start"] == ASOF + 3 * DAY                  # 4.9km와 t5 없는 후보는 건너뛰고 첫 적격, 더 늦은 적격은 안 씀
        assert "시연 사례 4건, 성능 근거 아님" in text and "결과 관측: 1 (독립 결과 수: 1)" in text and "입력 부족: 1" in text and "결과 미관측: 1" in text and "7일 미경과: 1" in text
        assert "1 | -90 | -95 | -103 | -" in text.replace("  ", " ")                                          # 실제 1400 − 예측(1490·1495·1503), B2 연결 없음
        assert p71.cd.ONE_PERSON_LINE in text and "적중률" not in text
        assert "자격 미달: 테스트" in text


# ---- 12/4 수정(docs/followup_1204_spec.md): 달리기 횟수만 부족(유효 5km는 충족)해도 71번은 B2 표시 검사(check_numbers) 경로를 타지 않고 오류 없이 입력 부족 줄을 만든다
def test_runs_only_short_with_valid_5km_makes_short_line_without_display_check():
    assert "check_numbers" not in Path(p71.__file__).read_text(encoding="utf-8")        # 71번은 표시 검사를 부르지 않는다(load_sessions·assess만 사용)
    with tempfile.TemporaryDirectory() as tmp:
        rows = [(ASOF - 3 * DAY - 1800, ASOF - 3 * DAY, 5.2, 1500.0), (ASOF - 5 * DAY - 1800, ASOF - 5 * DAY, 3.5, None)]       # 달리기 2회, 유효 5km 1개
        entry, text, code = run(csv_path(tmp, rows, "two.csv"))
        assert code == 0
        for m in p71.MODELS:
            v = entry["models"][m]
            assert v["status"] == "입력 부족" and v["pred_sec"] is None and v["reason"].startswith("자격 미달") and "2회 부족" in v["reason"], v


def main():
    fs =[(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in fs:
        f()
        print("ok", n)
    print("%d tests passed" % len(fs))


if __name__ == "__main__":
    for _st in (sys.stdout, sys.stderr):
        if hasattr(_st, "reconfigure"):
            _st.reconfigure(encoding="utf-8")
    main()
