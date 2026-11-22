# -*- coding: utf-8 -*-
"""
모델 예측 동시 저장(교수 피드백 11/22 1순위; 사양 docs/followup_1122_spec.md 1절).
동결 설정(freeze-5km-v1)의 기본 입력(11개) Ridge·GBM·MLP를 cold-start 학습 자료 1,720개로 다시 적합하고, 개인 CSV + --asof의 입력 11개를 **평가 파이프라인의 build_dataset**으로 계산해
저장소 밖 별도 로그에 한 줄 추가한다(추가 모드만). 예측 범위는 만들지 않는다(범위 보정은 B2용). 결측 대체 없음: 입력이 없으면 그 줄의 모델은 "입력 부족(사유)".
결과 연결은 demo/coach_demo.py의 find_actual을 수정 없이 import해 같은 규칙(첫 적격 5km, 7일 창, 상태 4종)으로 한다. 한 사람의 시연 사례이며 성능 근거가 아니다.
demo/import_apple_health.py·demo/coach_demo.py는 읽기 전용으로 import만 한다(11/30까지 수정 금지).

사용법(저장소 루트, data/ 필요):
  python scripts/71_model_preds_log.py --csv <runs CSV> --asof 2026-11-23T00:00:00 --log <predictions_models.v3.mine.jsonl> --b2-log <predictions.v3.mine.jsonl>   # 저장
  python scripts/71_model_preds_log.py --csv <runs CSV> --asof 2026-11-16T00:00:00                                                                               # 로그 없이 시험 실행
  python scripts/71_model_preds_log.py --resolve <predictions_models.v3.mine.jsonl> --data <runs CSV>                                                              # 결과 연결 요약
먼저 test 352개 예측을 다시 계산해 data/final_preds_5km.pkl과 최대 차이 0을 확인하고, 0이 아니면 멈춘다(종료 코드 3, 저장 없음).
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))
import coach_demo as cd  # noqa: E402  (읽기 전용 import: load_sessions·assess·find_actual·append_log·entry_digest)

MODELS = ["Ridge", "GBM", "MLP"]
SET_NAME = "기본(11)"
FREEZE_TAG = "freeze-5km-v1"
EXPECT = dict(train=(1720, 278), test=(352, 71))
_R = {}


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def research():
    """연구 파이프라인 모듈(42: build_dataset·read_selected, 43: load_base·main_dataset, 40: 세트·MLP). 처음 부를 때만 불러온다."""
    if not _R:
        m42 = _load("42_final_eval_5km.py", "m42")
        m43 = _load("43_within_person_5km.py", "m43")
        _R.update(m42=m42, m43=m43, m40=m42.m40, m38=m42.m38, feas=m42.feas)
    return _R


# ---------------------------------------------------------------- 입력 11개 계산 (평가 파이프라인 build_dataset 재사용)
def read_rows(csv_path):
    """CSV 행에서 시작 시각(에포크) -> (duration_sec, avg_hr 또는 None). 중복 처리는 coach_demo.load_sessions가 하고 여기서는 값만 찾는다."""
    import csv
    out = {}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(l for l in f if not l.startswith("#")):
            try:
                st = cd.parse_time(r["start_time"])
                dur = float(r["duration_sec"])
            except (KeyError, ValueError):
                continue
            hr = (r.get("avg_hr") or "").strip()
            try:
                hrv = float(hr) if hr else None
            except ValueError:
                hrv = None
            out.setdefault(st, (dur, hrv))
    return out


def compute_inputs(csv_path, asof_s, now=None, params=None):
    """반환 dict: ok(bool), reason(str 또는 None), row(입력 11개 + t5_ref, dict 또는 None).
    입력이 하나라도 없으면 결측 대체 없이 ok=False와 사유를 돌려준다."""
    R = research()
    m42, m38, feas = R["m42"], R["m38"], R["feas"]
    now = time.time() if now is None else now
    params = params or cd.load_params()
    sessions, _notes = cd.load_sessions(csv_path, now)
    if (asof_s - feas.MONDAY0) % feas.WEEK != 0:
        return dict(ok=False, reason="기준 시점이 평가 격자의 월요일 00:00이 아님", row=None)
    res = cd.assess(sessions, asof_s, params)
    if not res["eligible"]:
        return dict(ok=False, reason="자격 미달: " + "; ".join(res["shortfalls"]), row=None)
    rows = read_rows(csv_path)
    pre = [s for s in sessions if s["start"] < asof_s]                        # 기준 시점 이전에 시작한 기록만(전향 상태와 같게)
    dur = {id(s): (rows.get(s["start"], (s["end"] - s["start"], None))[0]) for s in pre}
    hr = {id(s): rows.get(s["start"], (None, None))[1] for s in pre}
    win = [s for s in pre if asof_s - feas.WIN <= s["start"] + dur[id(s)] < asof_s]
    miss = [s for s in win if hr[id(s)] is None]
    if miss:
        return dict(ok=False, reason="평균 심박 없음: 직전 28일 달리기 %d개 중 %d개" % (len(win), len(miss)), row=None)
    recs = []
    for i, s in enumerate(sorted(pre, key=lambda x: x["start"])):
        d_ = dur[id(s)]
        recs.append(dict(user_id=0, session_id=i, start_time=int(round(s["start"])), duration_sec=int(round(d_)), actual_distance_km=s["km"],
                         avg_heart_rate=hr[id(s)] if hr[id(s)] is not None else float("nan"), avg_pace_sec_per_km=d_ / s["km"] if s["km"] else float("nan"),
                         merged_count=1, gender="unknown", cand=bool(cd.KM_LO <= s["km"] <= cd.KM_HI and s["t5"] is not None),
                         t5x=s["t5"]))
    # 자리표시 5km 후보: build_dataset이 정답이 있는 기준 시점만 남기므로 기준 시점 3일 뒤에 시작하는 기록 하나를 덧붙인다. 입력은 e < t인 세션으로만 계산되어 영향이 없다.
    n = len(recs)
    recs.append(dict(user_id=0, session_id=n, start_time=int(asof_s) + 3 * 86400, duration_sec=1800, actual_distance_km=5.2, avg_heart_rate=150.0,
                     avg_pace_sec_per_km=346.0, merged_count=1, gender="unknown", cand=True, t5x=1500.0))
    d = pd.DataFrame(recs)
    t5_by_sid = {int(r.session_id): (float(r.t5x) if r.t5x is not None else float("nan")) for r in d.itertuples()}
    ext_by_sid = {sid: (v == v and v > 5000.0) for sid, v in t5_by_sid.items()}
    ds = m42.build_dataset({0}, {0: "unknown"}, d.drop(columns=["t5x"]), ext_by_sid, t5_by_sid)
    got = ds[ds.t == int(asof_s)]
    if len(got) != 1:
        return dict(ok=False, reason="평가 파이프라인이 이 기준 시점의 입력을 만들지 못함", row=None)
    row = got.iloc[0]
    cols = R["m40"].SETS[SET_NAME]
    if any(not math.isfinite(float(row[c])) for c in cols):
        return dict(ok=False, reason="입력 11개 중 값이 없는 항목이 있음", row=None)
    return dict(ok=True, reason=None, row={c: float(row[c]) for c in cols}, t5_ref=float(row["t5_ref"]))


# ---------------------------------------------------------------- 다시 적합과 일치 확인
def fit_predict_basic(tr, Xev, hp):
    """42번 predict_all의 기본(11) 세 줄과 같은 호출. 모든 학습·전처리는 tr에서만."""
    R = research()
    m42, m40 = R["m42"], R["m40"]
    cols = m40.SETS[SET_NAME]
    Xtr, ytr, uid_tr = tr[cols].to_numpy(float), tr.y.to_numpy(), tr.uid.to_numpy()
    out = {}
    out["Ridge"] = m42.ridge_lib.RidgePipeline(hp[("Ridge", SET_NAME)]["alpha"]).fit(Xtr, ytr).predict(Xev)
    out["GBM"] = m42.m25.build_gbt(hp[("GBM", SET_NAME)], "absolute_error").fit(Xtr, ytr).predict(Xev)
    out["MLP"], _ep = m40.fit_predict_mlp(hp[("MLP", SET_NAME)], Xtr, ytr, Xev, uid_tr)
    return out


def verify_refit():
    """test 352개 예측을 다시 계산해 49c02f8 저장 예측과 비교. 반환 (tr, hp, fit_check dict, 모델별 최대 절대 차이)."""
    import torch
    R = research()
    m42, m43, m40 = R["m42"], R["m43"], R["m40"]
    torch.set_num_threads(4)
    d, tr_users, te_users, grp, cache = m43.load_base()
    ds = m43.main_dataset(d, grp, cache)
    m43.verify_against_final(ds, tr_users, te_users)                        # 49c02f8 평가 행과 (uid, t, y) 일치 assert
    tr = ds[ds.uid.isin(tr_users)].reset_index(drop=True)
    ev = ds[ds.uid.isin(te_users)].reset_index(drop=True)
    assert (len(tr), tr.uid.nunique()) == EXPECT["train"], (len(tr), tr.uid.nunique())
    assert (len(ev), ev.uid.nunique()) == EXPECT["test"], (len(ev), ev.uid.nunique())
    hp = m42.read_selected()
    cols = m40.SETS[SET_NAME]
    mine = fit_predict_basic(tr, ev[cols].to_numpy(float), hp)
    saved = pd.read_pickle(m42.PRED_OUT)["cold"]
    key = lambda m: str((m, SET_NAME))
    order = pd.DataFrame({"uid": saved["uid"], "t": saved["t"]}).reset_index().merge(ev[["uid", "t"]].reset_index().rename(columns={"index": "ev_i"}), on=["uid", "t"])
    assert len(order) == len(ev) == len(saved["uid"])
    diffs = {m: float(np.max(np.abs(np.asarray(saved["preds"][key(m)])[order["index"].to_numpy()] - np.asarray(mine[m])[order["ev_i"].to_numpy()]))) for m in MODELS}
    hp_sha = hashlib.sha256(json.dumps({"%s/%s" % k: v for k, v in sorted(hp.items()) if k[1] == SET_NAME}, sort_keys=True).encode("utf-8")).hexdigest()
    check = {"final_preds_max_abs_diff": max(diffs.values()), "per_model_max_abs_diff": diffs, "train_rows": len(tr), "train_users": int(tr.uid.nunique()),
             "test_rows": len(ev), "hp_sha256": hp_sha[:16]}
    return tr, hp, check


# ---------------------------------------------------------------- 로그 줄
def link_b2(b2_log, asof_s, csv_sha):
    """같은 asof_epoch·같은 csv_sha256의 가장 늦은 B2 줄. 반환 (entry_sha256, pred_sec, 설명)."""
    if not b2_log:
        return None, None, "B2 로그 미지정"
    hit = None
    for e in cd.load_log(b2_log):
        if float(e["asof_epoch"]) == float(asof_s) and e.get("csv_sha256") == csv_sha:
            hit = e
    if hit is None:
        return None, None, "B2 줄 없음"
    return hit.get("entry_sha256"), hit.get("pred_sec"), "연결됨"


def build_entry(csv_path, asof_text, asof_s, inputs, preds, fit_check, b2, now, commit=None):
    """저장할 한 줄(dict). 좌표·개별 기록 값은 넣지 않는다. preds = {모델: 예상 변화(초)} 또는 None(입력 부족)."""
    import datetime as _dt
    h, dirty = commit if commit is not None else cd.git_commit()
    meta = cd.read_csv_meta(csv_path)
    sessions, _n = cd.load_sessions(csv_path, now)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    models = {}
    for m in MODELS:
        if inputs["ok"] and preds is not None:
            p = float(preds[m])
            models[m] = {"status": "예측", "pred_sec": int(round(inputs["t5_ref"] + p)), "pred_change_sec": round(p, 1), "reason": None}
        else:
            models[m] = {"status": "입력 부족", "pred_sec": None, "pred_change_sec": None, "reason": inputs["reason"]}
    n_later = sum(1 for s in sessions if s["start"] >= asof_s)
    return {"logged_at": _dt.datetime.fromtimestamp(now, tz=_dt.timezone.utc).strftime(fmt), "asof": str(asof_text), "asof_epoch": asof_s,
            "csv_sha256": cd.sha256_file(csv_path), "code_commit": h, "code_dirty": dirty,
            "raw_zip_sha256": meta.get("raw_zip_sha256"), "export_date": meta.get("export_date"), "importer_commit": meta.get("importer_commit"),
            "created_at_actual": _dt.datetime.now(_dt.timezone.utc).strftime(fmt),
            "obs_end_epoch": asof_s + cd.OBS_DAYS * cd.DAY, "obs_end": _dt.datetime.fromtimestamp(asof_s + cd.OBS_DAYS * cd.DAY, tz=_dt.timezone.utc).strftime(fmt),
            "kind": "후향 점검" if n_later else "전향", "n_later_sessions": n_later, "freeze_tag": FREEZE_TAG, "input_set": SET_NAME,
            "models": models, "b2_entry_sha256": b2[0], "b2_pred_sec": b2[1], "b2_link": b2[2], "fit_check": fit_check}


# ---------------------------------------------------------------- 결과 연결 (coach_demo.find_actual 재사용)
def load_models_log(path):
    p = Path(path)
    if not p.exists():
        raise cd.InputProblem("저장 파일을 찾을 수 없습니다: %s" % path, "71번이 만든 .jsonl 경로를 확인하세요.")
    out = []
    for i, l in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not l.strip():
            continue
        try:
            e = json.loads(l)
            float(e["asof_epoch"])
            assert set(e["models"]) == set(MODELS)
        except (ValueError, KeyError, TypeError, AssertionError):
            raise cd.InputProblem("%d번째 줄을 읽을 수 없습니다." % i, "71번이 저장한 줄이 아니거나 손상되었습니다.")
        if "entry_sha256" in e and cd.entry_digest(e) != e["entry_sha256"]:
            raise cd.InputProblem("%d번째 줄이 저장 뒤 바뀐 것 같습니다(줄 해시 불일치)." % i, "저장된 예측의 기준 시점·관찰 기간은 바꿀 수 없습니다.")
        if abs(float(e["obs_end_epoch"]) - (float(e["asof_epoch"]) + cd.OBS_DAYS * cd.DAY)) > 1e-6:
            raise cd.InputProblem("%d번째 줄의 관찰 종료 시각이 기준 시점 + 7일과 다릅니다." % i, "저장된 관찰 기간은 바꿀 수 없습니다.")
        e["_line"] = i
        out.append(e)
    if not out:
        raise cd.InputProblem("저장 파일에 예측이 없습니다.", "71번으로 예측을 먼저 저장하세요.")
    return out


def classify(entries, sessions, now):
    rows = []
    for e in entries:
        any_pred = any(m["status"] == "예측" for m in e["models"].values())
        r = {"line": e["_line"], "asof": float(e["asof_epoch"]), "state": None, "actual_t5": None, "actual_start": None, "e": e}
        if not any_pred:
            r["state"] = cd.RES_SHORT
        else:
            fb = cd.find_actual(sessions, r["asof"], now)
            if fb["actual"] is not None:
                r.update(state=cd.RES_OBS, actual_t5=int(round(fb["actual"]["t5"])), actual_start=fb["actual"]["start"])
            else:
                r["state"] = cd.RES_WAIT if not fb["elapsed"] else cd.RES_NONE
        rows.append(r)
    return rows


def format_resolve(entries, rows, n_old, data_sha):
    cnt = {s: sum(1 for r in rows if r["state"] == s) for s in (cd.RES_SHORT, cd.RES_OBS, cd.RES_NONE, cd.RES_WAIT)}
    indep = len({r["actual_start"] for r in rows if r["actual_start"] is not None})
    out = ["모델 예측 결과 연결 요약(시연 사례 %d건, 성능 근거 아님; 데이터 sha256 %s…)" % (len(rows), data_sha[:12]),
           "각 줄은 [asof, asof+7일)에 시작한 첫 적격 5km(5.0~5.5km, t5_sec 있음, 극단 포함) 하나와만 연결했고(coach_demo.find_actual과 같은 규칙) 예측은 다시 계산하지 않았습니다. 모델 줄에는 범위가 없어 범위 안/밖은 판정하지 않습니다.",
           "한 사람의 기록이며 한 줄이 한 기준 시점입니다. 다음 7일 안에 적격 5km가 관측된 경우에 한합니다.", "",
           "저장된 줄(집계 대상): %d" % len(rows),
           "입력 부족: %d" % cnt[cd.RES_SHORT],
           "결과 관측: %d (독립 결과 수: %d)" % (cnt[cd.RES_OBS], indep),
           "결과 미관측: %d (7일이 지났으나 적격 5km 기록 없음; 실패나 적중으로 세지 않음)" % cnt[cd.RES_NONE],
           "7일 미경과: %d" % cnt[cd.RES_WAIT]]
    if n_old:
        out.append("다시 계산으로 대체된 이전 줄: %d개(파일에 보존, 위 집계에서 제외)" % n_old)
    out.append("")
    out.append("모델별(저장된 상태): " + " / ".join("%s 예측 %d·입력 부족 %d" % (m, sum(1 for r in rows if r["e"]["models"][m]["status"] == "예측"),
                                                                         sum(1 for r in rows if r["e"]["models"][m]["status"] != "예측")) for m in MODELS))
    reasons = sorted({r["e"]["models"][m]["reason"] for r in rows for m in MODELS if r["e"]["models"][m]["reason"]})
    for why in reasons:
        out.append("입력 부족 사유: " + why)
    obs = [r for r in rows if r["state"] == cd.RES_OBS]
    if obs:
        out.append("")
        out.append("결과 관측 줄의 실제 − 예측(초; 양수 = 실제가 더 느림). 우열·순위를 뜻하지 않음.")
        out.append("줄 | " + " | ".join(MODELS) + " | B2(연결된 줄)")
        for r in obs:
            cells = []
            for m in MODELS:
                p = r["e"]["models"][m]["pred_sec"]
                cells.append("-" if p is None else "%+d" % (r["actual_t5"] - p))
            b2 = r["e"].get("b2_pred_sec")
            out.append("%d | %s | %s" % (r["line"], " | ".join(cells), "-" if b2 is None else "%+d" % (r["actual_t5"] - b2)))
    out.append("")
    out.append("1인 기록은 입력 연결·계산·표시 확인 사례이며 일반화 성능의 근거가 아님")
    return "\n".join(out)


def resolve(log_path, data_path, now=None):
    now = time.time() if now is None else now
    entries = load_models_log(log_path)
    heads, n_old = cd.current_entries(entries)
    sessions, _n = cd.load_sessions(data_path, now)
    rows = classify(heads, sessions, now)
    return rows, format_resolve(heads, rows, n_old, cd.sha256_file(data_path))


# ---------------------------------------------------------------- 실행
def run(csv_path, asof_text, log=None, b2_log=None, now=None, fitted=None):
    """fitted = (tr, hp, fit_check) 또는 None(다시 적합). 반환 (entry, 문구, 종료 코드)."""
    now = time.time() if now is None else now
    asof_s = cd.parse_asof(asof_text, now)
    inputs = compute_inputs(csv_path, asof_s, now)
    if fitted is None:
        tr, hp, check = verify_refit()
        if check["final_preds_max_abs_diff"] != 0.0:
            return None, "중단: 다시 적합한 test 예측이 저장된 final_preds와 다릅니다(모델별 최대 절대 차이 %s). 아무것도 저장하지 않았습니다." % check["per_model_max_abs_diff"], 3
    else:
        tr, hp, check = fitted
    preds = None
    if inputs["ok"]:
        cols = research()["m40"].SETS[SET_NAME]
        X = np.array([[inputs["row"][c] for c in cols]], dtype=float)
        preds = {m: float(v[0]) for m, v in fit_predict_basic(tr, X, hp).items()}
    csv_sha = cd.sha256_file(csv_path)
    entry = build_entry(csv_path, asof_text, asof_s, inputs, preds, check, link_b2(b2_log, asof_s, csv_sha), now)
    lines = ["적합 일치 확인: test %d개 예측을 다시 계산해 저장된 final_preds와 비교, 최대 절대 차이 %s(학습 %d개·%d명, 하이퍼파라미터 해시 %s)" % (
        check["test_rows"], check["final_preds_max_abs_diff"], check["train_rows"], check["train_users"], check["hp_sha256"])]
    for m in MODELS:
        v = entry["models"][m]
        lines.append("%s: %s" % (m, ("예측 약 %s(예상 변화 %+.1f초)" % (cd.mmss(v["pred_sec"]), v["pred_change_sec"])) if v["status"] == "예측" else "입력 부족(%s)" % v["reason"]))
    lines.append("예측 범위는 모델에 만들지 않았습니다(범위 보정은 B2용). 결측 대체 없음. 한 사람의 시연 사례이며 성능 근거가 아닙니다.")
    if log:
        added, n = cd.append_log(log, entry)
        lines.append("예측을 저장했습니다(%d번째 줄)." % n if added else "이미 저장되어 있습니다(%d번째 줄, 같은 기준 시점·입력 파일·코드 커밋)." % n)
    else:
        lines.append("--log가 없어 저장하지 않았습니다(시험 실행).")
    return entry, "\n".join(lines), 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="모델 예측 동시 저장(시연 사례, 성능 근거 아님)")
    ap.add_argument("--csv")
    ap.add_argument("--asof")
    ap.add_argument("--log", help="저장소 밖 .jsonl(추가 모드). 없으면 저장하지 않는 시험 실행")
    ap.add_argument("--b2-log", help="같은 asof·같은 CSV의 B2 줄을 연결할 B2 로그")
    ap.add_argument("--resolve")
    ap.add_argument("--data")
    a = ap.parse_args(argv)
    try:
        if a.resolve:
            if not a.data:
                raise cd.InputProblem("--resolve에는 --data CSV가 필요합니다.", "예: python scripts/71_model_preds_log.py --resolve 로그.jsonl --data 세션.csv")
            print(resolve(a.resolve, a.data)[1])
            return 0
        if not a.csv or not a.asof:
            ap.error("--csv와 --asof가 필요합니다(결과 연결은 --resolve 로그 --data CSV).")
        entry, text, code = run(a.csv, a.asof, a.log, a.b2_log)
        print(text)
        return code
    except cd.InputProblem as e:
        print(cd.problem_text(e))
        return 2


if __name__ == "__main__":
    for _st in (sys.stdout, sys.stderr):
        if hasattr(_st, "reconfigure"):
            _st.reconfigure(encoding="utf-8")
    sys.exit(main())
