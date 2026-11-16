# -*- coding: utf-8 -*-
"""
자료 겹침 영향 범위 점검(교수 피드백 11/16 1번). **읽기 전용**: 모형·결과 숫자·범위·시연 규칙을 바꾸지 않고, 기존 데이터셋(주 분석 2,072개)을 42번과 같은 논리로 다시 풀어
행마다 (사용자, 예측 시점 t, 입력 세션 집합, 정답 세션, 정답 세션 종료 시각)을 연결한 뒤 단계 쌍마다 겹침을 센다. 출력은 docs/overlap_audit.md뿐이다.
- 입력 세션 집합 = 직전 28일 안에 끝난 세션(inwin) ∪ m 계산에 쓴 과거 5km 후보(t 이전에 끝난 비병합 5.0~5.5km, T5 ≤ 5,000초; 기준 기록 포함).
- 단계: (a) 시연 B2 a·b 적합 (b) 범위·피드백 분위수(train 폴드 밖) (c) 조건별 안내 층 선정 (d) 최종 평가 cold-start (e) 최종 평가 personalized
        (f) 모델 선택(교차검증, E-MLP 포함) (g) 사후 분석 43·44·47·54·56·60.
- ID(사용자·세션)는 문서에 쓰지 않는다: 개수와 행 집합의 해시(sha256 앞 12자리)만 싣는다. 정답 T5·y 값은 집계(분포)로만 쓴다.
사용법(저장소 루트): python scripts/63_overlap_audit.py   (data/t5_main_all.pkl 캐시 필요; 원본 JSON 불필요)
출력: docs/overlap_audit.md
"""
import hashlib
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import config  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


m43 = _load(ROOT / "43_within_person_5km.py", "m43")
m42, m38, feas = m43.m42, m43.m38, m43.feas
m40 = m42.m40
m55 = _load(ROOT / "scripts" / "55_interval_calibration_5km.py", "m55")

OUT = ROOT / "docs" / "overlap_audit.md"
WEEK, DAY, WIN = feas.WEEK, feas.DAY, feas.WIN


# ------------------------------------------------------------------ 1. 행 단위 연결
def trace_rows(d, grp, cache):
    """42번 build_dataset와 같은 논리로 평가 대상마다 세션 ID 집합을 모은다(메모리 안에서만 사용)."""
    ext_by_sid, t5_by_sid = cache["ext"], cache["t5"]
    rows = []
    for uid, g in d.groupby("user_id", sort=True):
        uid = int(uid)
        s = g["start_time"].to_numpy(np.int64)
        dur = g["duration_sec"].to_numpy(np.int64)
        e = s + dur
        iscand = g["cand"].to_numpy()
        sids = g["session_id"].to_numpy()
        hr = g["avg_heart_rate"].to_numpy(float)
        ext = np.array([ext_by_sid.get(int(x), False) for x in sids])
        for k in feas.span_ks({"s": s}, m38.MONDAY0):
            t = m38.MONDAY0 + k * WEEK
            inwin = (e >= t - WIN) & (e < t)
            if int(inwin.sum()) < 4:
                continue
            cw = np.flatnonzero(inwin & iscand)
            valid = cw[~ext[cw]]
            if len(valid) == 0:
                continue
            ref = int(valid[-1])
            fut = np.flatnonzero(iscand & (s >= t) & (s < t + WEEK))
            if len(fut) == 0:
                continue
            ans = int(fut[0])
            past = np.flatnonzero(iscand & (e < t) & ~ext)
            others = past[past != ref]
            hv = hr[others]
            hv = hv[np.isfinite(hv)]
            win_ids = frozenset(int(x) for x in sids[inwin])
            past_ids = frozenset(int(x) for x in sids[past])
            rows.append(dict(
                uid=uid, t=int(t), group=grp[uid], win=win_ids, past=past_ids, inputs=win_ids | past_ids, ref=int(sids[ref]), ans=int(sids[ans]),
                ans_start=int(s[ans]), ans_end=int(e[ans]), ans_obs=float(s[ans] + t5_by_sid[int(sids[ans])]),
                n_past=int(len(past)), has_m_ex=bool(len(others)), has_h=bool(len(hv)) and bool(np.isfinite(hr[ref]))))
    return pd.DataFrame(rows)


def key(df):
    return set(zip(df.uid.astype(int), df.t.astype(int)))


def digest(keys):
    h = hashlib.sha256()
    for u, t in sorted(keys):
        h.update(("%d:%d;" % (u, t)).encode())
    return h.hexdigest()[:12]


def fmt(x):
    return "{:,}".format(int(x))


# ------------------------------------------------------------------ 2. 단계 정의
def build():
    d, tr, te, grp, cache = m43.load_base()
    ds = m43.main_dataset(d, grp, cache)
    n_cold, n_pers = m43.verify_against_final(ds, tr, te)
    assert len(ds) == 2072 and (n_cold, n_pers) == (352, 442)
    tt = trace_rows(d, grp, cache)
    assert len(tt) == len(ds)
    tt = tt.sort_values(["uid", "t"]).reset_index(drop=True)
    assert np.array_equal(tt.uid.to_numpy(), ds.uid.to_numpy()) and np.array_equal(tt.t.to_numpy(), ds.t.to_numpy()), "행 정합 실패"
    tt["y"] = ds.y.to_numpy()
    tt["m"] = ds.m.to_numpy()
    assert np.array_equal(tt.n_past.to_numpy(), ds.n_past.to_numpy())
    tt["y_ans_check"] = [cache["t5"][a] - cache["t5"][r] for a, r in zip(tt.ans, tt.ref)]
    assert np.allclose(tt.y_ans_check.to_numpy(), tt.y.to_numpy())
    sid_user = {int(s): int(u) for s, u in zip(d.session_id, d.user_id)}
    # 분할
    p_tr, p_ev, p_users = m42.personalized_split(ds)
    assert (len(p_tr), len(p_ev), p_users) == (1531, 442, 250)
    S = {"T1720": key(tt[tt.group == "train"]), "X352": key(tt[tt.group == "test"]), "P1531": key(p_tr), "P442": key(p_ev)}
    assert (len(S["T1720"]), len(S["X352"])) == (1720, 352)
    ref_tr = pd.read_pickle(m42.TRAIN_DATASET)
    assert key(ref_tr) == S["T1720"], "38번 train 데이터셋과 행 불일치"
    S["P442_train_users"] = {k for k in S["P442"] if k in S["T1720"]}
    S["P442_test_users"] = {k for k in S["P442"] if k in S["X352"]}
    assert len(S["P442_train_users"]) == 364 and len(S["P442_test_users"]) == 78
    return d, tr, te, grp, cache, ds, tt, sid_user, p_tr, p_ev, S


def stage_sets(tt, S):
    all2072 = S["T1720"] | S["X352"]
    cnt = tt.groupby("uid").size()
    multi = set(cnt[cnt >= 2].index)
    k_multi = {k for k in all2072 if k[0] in multi}
    row = {(int(u), int(t)): r for u, t, r in zip(tt.uid, tt.t, tt.itertuples())}
    k47 = {k for k in k_multi if row[k].has_h}
    k54 = {k for k in k_multi if row[k].has_m_ex}
    stages = {
        "a": ("시연 B2 a·b 적합", S["T1720"], set()),
        "b": ("범위·피드백 분위수(train 폴드 밖)", S["T1720"], S["T1720"]),
        "c": ("조건별 안내 층 선정(train 폴드 밖)", S["T1720"], S["T1720"]),
        "d": ("최종 평가 cold-start", S["T1720"], S["X352"]),
        "e": ("최종 평가 personalized", S["P1531"], S["P442"]),
        "f": ("모델 선택(교차검증, E-MLP 포함)", S["T1720"], S["T1720"]),
        "g43": ("사후 43 같은 사람 안", k_multi, set()),
        "g47": ("사후 47 상대 심박", k47, set()),
        "g54": ("사후 54 γ 결합 점검", k54, set()),
        "g56": ("사후 56 B2 층별(train 폴드 밖 + test 탐색)", S["T1720"], S["X352"]),
        "g60": ("사후 60 최근 기간 B2r(train 선택 + test 탐색)", S["T1720"], S["X352"]),
    }
    return stages, row


def agg(keys, row):
    """행 집합 -> (사용자 집합, 입력 세션 집합, 정답 세션 집합)."""
    us, ins, ans = set(), set(), set()
    for k in keys:
        r = row[k]
        us.add(k[0])
        ins |= r.inputs
        ans.add(r.ans)
    return us, ins, ans


def matrices(stages, row):
    names = list(stages)
    uni = {n: stages[n][1] | stages[n][2] for n in names}
    A = {n: agg(uni[n], row) for n in names}
    M = {m: {} for m in ("users", "rows", "inputs", "answers", "ans_in", )}
    for i in names:
        for j in names:
            ui, ii, ai = A[i]
            uj, ij, aj = A[j]
            M["users"][i, j] = len(ui & uj)
            M["rows"][i, j] = len(uni[i] & uni[j])
            M["inputs"][i, j] = len(ii & ij)
            M["answers"][i, j] = len(ai & aj)
            M["ans_in"][i, j] = len(ai & ij)          # i 단계의 정답 세션이 j 단계의 입력으로 쓰인 수
    return names, uni, A, M


def md_matrix(names, M):
    L = ["| 행 단계 ＼ 열 단계 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for i in names:
        L.append("| **%s** | " % i + " | ".join(fmt(M[i, j]) for j in names) + " |")
    return L


# ------------------------------------------------------------------ 3. personalized 시각 검사
def pers_timing(tt, p_tr, p_ev):
    t_ev = {}
    for u, g in p_ev.groupby("uid"):
        t_ev[int(u)] = int(g.t.min())
    row = tt.set_index(["uid", "t"])
    r = []
    for u, t in zip(p_tr.uid, p_tr.t):
        x = row.loc[(int(u), int(t))]
        fe = t_ev[int(u)]
        r.append(dict(uid=int(u), end_margin=fe - int(x.ans_end), start_margin=fe - int(x.ans_start), obs_margin=fe - float(x.ans_obs), week_margin=fe - (int(t) + WEEK)))
    return pd.DataFrame(r)


def dist(a, unit=DAY):
    a = np.asarray(a, float) / unit
    return "최소 %.2f일 · 하위 1%% %.2f일 · 중앙값 %.2f일" % (a.min(), np.percentile(a, 1), np.median(a))


def dist_sec(a):
    a = np.asarray(a, float)
    return "최소 %d초 · 하위 1%% %.0f초 · 중앙값 %.0f초" % (a.min(), np.percentile(a, 1), np.median(a))


# ------------------------------------------------------------------ 4. 대표성
def describe(df):
    n = len(df)
    per = df.groupby("uid").size()
    y = df.y.to_numpy(float)
    dirn = m40.direction(y)
    ts = [datetime.fromtimestamp(float(x), tz=timezone.utc).strftime("%Y-%m") for x in np.percentile(df.t.to_numpy(float), [0, 25, 50, 75, 100])]
    npast = df.n_past.to_numpy()
    return {
        "행": fmt(n), "사용자": fmt(per.size), "사용자당 행(평균/중앙값/최대)": "%.2f / %.0f / %d" % (per.mean(), per.median(), per.max()),
        "사용자당 행 1개 사용자": fmt((per == 1).sum()), "사용자당 행 2~3개": fmt(((per >= 2) & (per <= 3)).sum()), "사용자당 행 4개 이상": fmt((per >= 4).sum()),
        "t 분포(최소/25%/중앙/75%/최대, 원값 epoch를 UTC 달력으로 표기, 기준 미확인)": " / ".join(ts),
        "과거 5km 1개": "%s (%.1f%%)" % (fmt((npast == 1).sum()), 100 * (npast == 1).mean()),
        "과거 5km 2~4개": "%s (%.1f%%)" % (fmt(((npast >= 2) & (npast <= 4)).sum()), 100 * ((npast >= 2) & (npast <= 4)).mean()),
        "과거 5km 5개 이상": "%s (%.1f%%)" % (fmt((npast >= 5).sum()), 100 * (npast >= 5).mean()),
        "과거 5km 개수(중앙값/최대)": "%.0f / %d" % (np.median(npast), npast.max()),
        "정답 변화량 y(초) 10/25/50/75/90%": " / ".join("%.0f" % v for v in np.percentile(y, [10, 25, 50, 75, 90])),
        "y 평균(초)": "%.1f" % y.mean(),
        "방향(밴드 ±10초) 개선/변화 없음/악화": " / ".join("%.1f%%" % (100 * (dirn == v).mean()) for v in (-1, 0, 1)),
    }


def md_side(cols):
    names = list(cols)
    keys = list(cols[names[0]])
    L = ["| 항목 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in keys:
        L.append("| %s | " % k + " | ".join(cols[n][k] for n in names) + " |")
    return L


def main():
    d, tr, te, grp, cache, ds, tt, sid_user, p_tr, p_ev, S = build()
    stages, row = stage_sets(tt, S)
    names, uni, A, M = matrices(stages, row)
    out = []
    P = out.append

    # ---- 검산: 단계 정의가 코드와 맞는지(읽기 전용 재계산)
    ref_tr = pd.read_pickle(m42.TRAIN_DATASET).sort_values(["uid", "t"]).reset_index(drop=True)
    a_fit, b_fit = m40.lad_fit(ref_tr.t5_ref_minus_m.to_numpy(), ref_tr.y.to_numpy())
    prm = json.loads((ROOT / "demo" / "b2_params.json").read_text(encoding="utf-8"))
    assert abs(a_fit - prm["a"]) < 1e-6 and abs(b_fit - prm["b"]) < 1e-9, (a_fit, b_fit)
    q10, q90, _c, _r = m55.oof_quantiles(ref_tr)
    assert abs(q10 - prm["resid_q10"]) < 1e-6 and abs(q90 - prm["resid_q90"]) < 1e-6
    # 사용자·세션 소속 검산
    u_tr = {k[0] for k in S["T1720"]}
    u_te = {k[0] for k in S["X352"]}
    assert u_tr.isdisjoint(u_te)
    in_tr = set().union(*[row[k].inputs | {row[k].ans} for k in S["T1720"]])
    in_te = set().union(*[row[k].inputs | {row[k].ans} for k in S["X352"]])
    assert in_tr.isdisjoint(in_te)
    assert all(sid_user[s] in u_tr for s in in_tr) and all(sid_user[s] in u_te for s in in_te)
    # 시연 학습 자료와 겹치지 않는 442-364 = 78행이 모두 test 사용자 행
    assert S["P442_test_users"] == (S["P442"] - S["T1720"])
    assert not (S["P442"] & S["P1531"]), "personalized 학습·평가 행이 겹침"

    # ---- personalized 시각 검사
    tm = pers_timing(tt, p_tr, p_ev)
    n_late_end = int((tm.end_margin < 0).sum())
    n_late_start = int((tm.start_margin < 0).sum())
    n_late_obs = int((tm.obs_margin < 0).sum())
    n_week = int((tm.week_margin < 0).sum())
    # 평가 행 정답이 학습 행 입력에 들어갔는지(시간상 불가능해야 함)
    ev_ans = {row[k].ans for k in S["P442"]}
    tr_in = set().union(*[row[k].inputs for k in S["P1531"]])
    tr_ans = {row[k].ans for k in S["P1531"]}
    ev_in = set().union(*[row[k].inputs for k in S["P442"]])
    n_evans_in_trin = len(ev_ans & tr_in)
    n_trans_in_evin = len(tr_ans & ev_in)
    n_ans_same = len(ev_ans & tr_ans)
    # 사용자별: 학습 행의 정답 세션 종료 중 가장 늦은 것 vs 첫 평가 시점
    # (행 단위 비교는 위 tm 값)

    # ---- 단계별 자료 표
    P("# 자료 겹침 영향 범위 점검 (교수 피드백 11/16 1번)")
    P("")
    P("생성: `scripts/63_overlap_audit.py`(읽기 전용). **결과 숫자·모형·범위·시연 규칙을 바꾸지 않았고**, 기존 데이터셋(주 분석 평가 대상 2,072개)을 `42_final_eval_5km.py`의 `build_dataset`과 같은 논리로 다시 풀어 행마다 "
      "사용자, 예측 시점 t, 입력 세션 집합, 정답 세션, 정답 세션 종료 시각을 연결한 뒤 단계 쌍마다 겹침을 셌다. 사용자·세션 ID는 싣지 않고 개수와 행 집합의 해시(sha256 앞 12자리)만 싣는다. "
      "시각은 start_time 원값(기준 미확인)이다. 분할 정의는 `docs/interval_by_condition.md` 4절, 열람 기록은 `docs/results_viewed_log.md`.")
    P("")
    P("- **입력 세션 집합** = 직전 28일 안에 끝난 세션 ∪ m 계산에 쓴 과거 5km 후보(t 이전에 끝난 비병합 5.0~5.5km, T5 ≤ 5,000초, 기준 기록 포함). **정답 세션** = t 이후 7일 안에 *시작*한 첫 5km 후보.")
    P("- 검산(assert 통과): 42번 데이터셋과 (사용자, t, y, 과거 5km 개수) 일치, 정답 T5 − 기준 T5 = y, 38번 train 데이터셋 행 = train 1,720행, 49c02f8 평가 행 = cold 352·personalized 442, "
      "시연 a·b와 범위 분위수를 train 1,720행으로 다시 계산해 `demo/b2_params.json`과 일치(a, b, q10, q90), train·test 사용자와 세션이 서로 겹치지 않음, personalized 학습·평가 행이 겹치지 않음.")
    P("")
    P("## 1. 단계별 자료")
    P("")
    P("| 단계 | 내용 | 적합·학습 행 | 평가·잔차 행 | 사용자 | 입력 세션 | 정답 세션 | 행 집합 해시 |")
    P("|---|---|---|---|---|---|---|---|")
    for n in names:
        lab, fit, ev = stages[n]
        us, ins, ans = A[n]
        P("| %s | %s | %s | %s | %s | %s | %s | %s |" % (n, lab, fmt(len(fit)) if fit else "—", fmt(len(ev)) if ev else "—", fmt(len(us)), fmt(len(ins)), fmt(len(ans)), digest(uni[n])))
    P("")
    P("- (a)(b)(c)(f)는 같은 train 1,720행(278명)이다. (a)는 전체 적합(표본 내), (b)는 사용자 단위 GroupKFold(5, seed 42) 폴드 밖 잔차(각 행이 한 번씩 평가 행), (c)는 (b)의 폴드 밖 잔차를 층별로 모은 것, (f)는 같은 폴드의 교차검증(`40_models_cv_5km.py`·`41_emlp_cv_5km.py`, test 미사용)이다.")
    P("- (d)는 학습 = train 1,720행, 평가 = test 사용자 352행(71명). (e)는 학습 = personalized 학습 1,531행, 평가 = 442행(250명; train 사용자 364행 + test 사용자 78행).")
    P("- (g43)(g47)(g54)는 평가 대상이 2개 이상인 사용자의 모든 평가 대상(train·test 합쳐 %s행)에서 각각 필요한 값이 없는 행을 뺀 것이다(47: 상대 심박 기준 필요, 54: 기준 기록을 뺀 과거 5km 필요). (g56)(g60)은 train 폴드 밖 규칙 정의 + test 탐색 병기다." % fmt(len(stages["g43"][1])))
    P("- (g44) 민감도 S1~S5는 정의를 바꿔 데이터셋을 다시 만든 것이라 **행 단위 집합을 이 점검에서 산출하지 않았다(미확인)**. 사용자 분할(train/test)·세션 풀은 주 분석과 같다.")
    P("")
    P("## 2. 겹침 검사표 (단계 쌍)")
    P("")
    P("행 단계와 열 단계가 쓴 자료의 교집합 개수다. 한 단계의 행 집합 = 적합·학습 행 ∪ 평가·잔차 행. 대각선은 그 단계 자체의 개수다.")
    P("")
    for key_, title in (("users", "2-1. 사용자 겹침 수"), ("rows", "2-2. (사용자, t) 겹침 수"), ("inputs", "2-3. 입력 세션 겹침 수"), ("answers", "2-4. 정답 세션 겹침 수")):
        P("### " + title)
        P("")
        out += md_matrix(names, M[key_])
        P("")
    P("### 2-5. 한 단계의 정답 세션이 다른 단계의 입력으로 쓰인 수 (행 단계의 정답 세션 ∩ 열 단계의 입력 세션)")
    P("")
    out += md_matrix(names, M["ans_in"])
    P("")
    # 핵심 쌍을 역할(적합/평가)까지 나눠
    P("### 2-6. 평가 행 ↔ 다른 단계에서 쓴 행 (역할을 나눈 핵심 쌍)")
    P("")
    P("| 평가 행 집합 | 비교 집합 | 행 겹침 | 사용자 겹침 | 입력 세션 겹침 | 정답 세션 겹침 | 평가 정답 → 비교 입력 | 비교 정답 → 평가 입력 |")
    P("|---|---|---|---|---|---|---|---|")
    pairs = [("X352 (d 평가)", "X352", "T1720 (a·b·c·d·f 학습·잔차)", "T1720"), ("X352 (d 평가)", "X352", "P1531 (e 학습)", "P1531"),
             ("P442 (e 평가)", "P442", "T1720 (a·b·c·d·f 학습·잔차)", "T1720"), ("P442 (e 평가)", "P442", "P1531 (e 학습)", "P1531"),
             ("P442 (e 평가)", "P442", "X352 (d 평가)", "X352"), ("P442 중 test 사용자 78행", "P442_test_users", "T1720", "T1720"),
             ("P442 중 test 사용자 78행", "P442_test_users", "X352 (d 평가)", "X352"), ("P442 중 train 사용자 364행", "P442_train_users", "T1720", "T1720")]
    for l1, k1, l2, k2 in pairs:
        u1, i1, a1 = agg(S[k1], row)
        u2, i2, a2 = agg(S[k2], row)
        P("| %s | %s | %s | %s | %s | %s | %s | %s |" % (l1, l2, fmt(len(S[k1] & S[k2])), fmt(len(u1 & u2)), fmt(len(i1 & i2)), fmt(len(a1 & a2)), fmt(len(a1 & i2)), fmt(len(a2 & i1))))
    P("")
    P("### 2-7. personalized 시각 검사 (학습 1,531행의 정답이 그 사용자의 첫 평가 시점 이후에 관측됐는가)")
    P("")
    P("행마다 그 사용자의 첫 평가 시점(평가 행 중 가장 이른 t)과 학습 행의 정답 세션 시각을 **시각(초)으로** 비교했다(행 개수가 아니라 시각). 여유 = 첫 평가 시점 − 학습 행의 시각.")
    P("")
    P("| 비교 | 정답이 첫 평가 시점 이후인 학습 행 | 여유 시간 분포 |")
    P("|---|---|---|")
    P("| 7일 경계: (t + 7일)이 첫 평가 시점을 넘는가 | %s / %s | %s |" % (fmt(n_week), fmt(len(tm)), dist(tm.week_margin)))
    P("| 정답 세션 **종료** 시각 | %s / %s | %s |" % (fmt(n_late_end), fmt(len(tm)), dist(tm.end_margin)))
    P("| 정답 세션 시작 시각 | %s / %s | %s |" % (fmt(n_late_start), fmt(len(tm)), dist(tm.start_margin)))
    P("| 정답 T5 관측 시각(세션 시작 + T5) | %s / %s | %s |" % (fmt(n_late_obs), fmt(len(tm)), dist(tm.obs_margin)))
    P("")
    P("- 여유 시간(종료 기준)을 초로: %s. (t + 7일) 여유를 초로: %s. (t + 7일)이 첫 평가 시점과 정확히 같은 학습 행(여유 0초)은 %s개이며, 이 행들의 정답 세션은 [t, t+7일) 안에서 시작하므로 모두 첫 평가 시점 전에 시작한다(시작 여유 최소 %.2f일)." % (
        dist_sec(tm.end_margin), dist_sec(tm.week_margin), fmt((tm.week_margin == 0).sum()), tm.start_margin.min() / DAY))
    P("- 평가 행의 정답 세션이 학습 행의 입력 세션에 들어간 수: %s개. 학습 행의 정답 세션이 평가 행의 입력 세션에 들어간 수: %s개(과거 정보라 허용되는 방향). 학습·평가 정답 세션이 같은 경우: %s개." % (fmt(n_evans_in_trin), fmt(n_trans_in_evin), fmt(n_ans_same)))
    P("")
    # ---- 3. 영향 판정 (정적 문구 + 계산값)
    P("## 3. 영향 판정")
    P("")
    P("숫자는 고치지 않고 표시만 한다. 판정 기준: 그 결과를 만든 적합·선택·평가 자료와 평가 행이 겹치거나(영향 있음), 겹치지 않음을 위 표로 확인했거나(영향 없음), 이 점검에서 행 단위로 확인하지 못했다(미확인).")
    P("")
    t_x = len(S["X352"] & S["T1720"])
    p_t = len(S["P442"] & S["T1720"])
    P("| 결과 | 판정 | 근거 |")
    P("|---|---|---|")
    P("| cold-start MAE 비교(모델 − B2, `final_results_5km.md` A) | **영향 없음**(자료 겹침 기준) | 평가 test 352행·71명과 학습·선택 자료(train 1,720행·278명)의 사용자 겹침 %s, (사용자, t) 겹침 %s, 입력·정답 세션 겹침 0(2-1~2-4, 2-6). 하이퍼파라미터는 train 교차검증(f)에서만 골랐다(`40_models_cv_5km.py` 문서: test 미사용). 단 이 test 사용자들의 이전 과제 결과는 이미 열람한 자료다(`docs/results_viewed_log.md` 3절). |" % (fmt(len(u_tr & u_te)), fmt(t_x)))
    P("| personalized MAE 비교(모델 − B2, `final_results_5km.md` B) | **영향 있음** | 평가 442행 중 %s행(%.1f%%)이 train 1,720행과 같은 (사용자, t)이고, 이 행들의 정답은 (f) 모델 선택 교차검증의 평가 행으로 하이퍼파라미터(Ridge α, GBM·MLP 격자 선택, 입력 세트)를 고르는 데 쓰였다(2-6). B2의 a·b는 학습 1,531행에서만 다시 적합해(학습·평가 행 겹침 0) 이 경로의 영향은 없다. 모델 쪽 선택에만 영향이 있어 모델에 유리하게 치우쳤을 가능성이 있으나 크기는 미확인이다. 학습 행 정답의 시각 검사는 2-7(첫 평가 시점 이후에 관측된 학습 행 %s개)이다. |" % (fmt(p_t), 100 * p_t / 442, fmt(n_late_end)))
    P("| 명목 80% 범위 포함률 cold-start(75.3%) | **영향 없음**(자료 겹침 기준) | 범위(q10·q90)와 a·b는 train 1,720행(폴드 밖 잔차)에서만 정했고(검산 assert) test 352행과 사용자·세션 겹침 0. 이미 열람한 test이므로 \"탐색 결과\" 표기는 유지한다. 또 범위 규칙을 표본 내 잔차에서 폴드 밖 잔차로 바꾼 사양(`docs/interval_calibration_spec_5km.md` 배경)은 이전 범위의 test·personalized 포함률(cold 73.9%, personalized 77.8%)을 본 뒤에 만들어졌다(규칙 자체는 train 교차검증 잔차만으로 정함). |")
    P("| 명목 80%% 범위 포함률 personalized(77.8%%) | **영향 있음** | 442행 중 %s행이 범위·a·b를 만든 train 1,720행에 그대로 들어 있다(2-6). 독립 평가가 아니며 주 결과로 쓰지 않는다. |" % fmt(p_t))
    P("| 조건별 안내 4개 층의 포함률(개발 결과: 70.6%·73.1%·67.8%·39.1%) | **영향 있음**(측정 자료 = 선정 자료) | 층은 train 1,720행의 폴드 밖 잔차에서 \"CI 상한 < 80%\" 규칙으로 골랐고(`demo/make_stratum_notes.py`는 `| train 폴드 밖 |` 행만 읽음) 같은 행에서 포함률을 쟀다. 선택된 층의 값이라 새 자료에서 같은 값이 나온다고 볼 수 없다(선택 효과). 이미 \"개발 결과\"로 표기돼 있다. |")
    P("| 조건별 안내 4개 층의 test cold-start 열(탐색) | **영향 없음**(자료 겹침 기준) / 선정 과정 열람은 **미확인** | test 352행은 층 선정 자료와 겹치지 않는다(규칙은 train 행만 읽음). 다만 `docs/b2_failure_5km.md`에는 train·test가 같은 표에 나란히 있었고 그 문서를 열람한 뒤 사양(`docs/demo_stratum_note_spec.md`)을 썼으므로, 사람의 판단에 test 값이 영향을 줬는지는 파일로 확인할 수 없다(미확인). |")
    P("| 시연 a = −15.287, b = −0.7912 | **영향 없음** | train 1,720행의 LAD 적합이며(검산 assert) test·personalized 평가 행의 정답을 쓰지 않았다. 다만 a·b를 personalized 442행으로 평가한 값은 독립이 아니다(위 행). |")
    P("| 피드백 분위수(`demo/feedback_quantiles.json`) | **영향 없음**(cold 기준) / personalized 대조는 **영향 있음** | 범위와 같은 train 폴드 밖 잔차 1,720행에서 만들었다(`demo/make_feedback_quantiles.py`). test 352행과 겹침 0. 442행의 personalized 실제 결과와 비교하는 데 쓰면 364행이 겹친다. |")
    P("| 사후 분석 43·47·54(같은 사람 안 관계, 상대 심박, γ 결합) | **독립 평가 아님**(사후 분석으로 표시됨; 영향 있음) | 세 분석은 train·test 평가 행을 합친 %s행(%s행·%s행)을 쓰고, 그 안에 final 평가의 test 352행(personalized 평가 78행 포함)이 들어 있다. 이미 열람한 정답 y를 쓰는 사후 분석이므로 일반화 근거로 쓰지 않는다(`docs/results_viewed_log.md` 7~8절). |" % (fmt(len(stages["g43"][1])), fmt(len(stages["g47"][1])), fmt(len(stages["g54"][1]))))
    P("| 사후 분석 56(B2 층별 점검) | train 열 **영향 있음**(규칙 정의 자료) / test 열 **영향 없음**(자료 겹침 기준, 탐색 결과) | train 폴드 밖 1,720행으로 층 규칙을 정했고 test 352행은 병기만 했다. |")
    P("| 사후 분석 60(B2r) | train 열 **영향 있음**(선택 자료) / test 열 **영향 없음**(자료 겹침 기준, 탐색 결과) | 선택은 train 폴드 밖으로만, test는 선택에 쓰지 않았다(`docs/recent_m_5km.md`). |")
    P("| 사후 분석 44(민감도 S1~S5) | **미확인** | 정의를 바꿔 데이터셋을 다시 만들어 행 단위 집합을 이 점검에서 만들지 않았다. 분할은 주 분석과 같아 personalized의 train·test 사용자 혼합(위 364·78) 구조는 같다고 보이나 확인하지 않았다. |")
    P("")
    P("### 독립 평가가 아닌 수치 (표시만, 값은 고치지 않음)")
    P("")
    P("1. **personalized 명목 80%% 범위 포함률 77.8%%** (442행 중 %s행이 범위·a·b 학습 자료와 같은 행)." % fmt(p_t))
    P("2. **personalized MAE 비교의 모델 쪽 하이퍼파라미터**: 평가 442행 중 %s행의 정답이 모델 선택 교차검증에 쓰였다(모델 − B2 결과를 \"독립 평가\"라 부르지 않는다. 결론 \"통과한 모델 없음\"은 바뀌지 않음)." % fmt(p_t))
    P("3. **조건별 안내 4개 층의 \"개발 결과\" 포함률**(70.6%, 73.1%, 67.8%, 39.1%): 층을 고른 자료와 측정 자료가 같음.")
    P("4. **train 폴드 밖 포함률·층별 표 전체**: 범위·층 규칙을 정한 자료의 결과(개발 결과).")
    P("5. **사후 분석(43·44·47·54·56·60)의 test 열·전체 행 결과**: 이미 열람한 정답을 쓴 탐색·사후 결과.")
    P("6. cold-start MAE 비교와 cold-start 포함률 75.3%: 자료 겹침은 없으나 test는 이미 열람한 자료이므로 \"탐색 결과\" 표기를 유지한다.")
    P("")
    # ---- 4. 78건 점검
    P("## 4. 남은 78건 점검 (personalized 평가 442행 중 시연 학습 자료와 겹치지 않는 행)")
    P("")
    k78 = S["P442_test_users"]
    t78 = tt.set_index(["uid", "t"]).loc[sorted(k78)].reset_index()
    t442 = tt.set_index(["uid", "t"]).loc[sorted(S["P442"])].reset_index()
    P("### 4-1. 확인한 사실 (단계별 사용 여부)")
    P("")
    P("| 단계 | 78행이 쓰였는가 | 근거 |")
    P("|---|---|---|")
    P("| (a) 시연 a·b 적합 | 아니오 | 적합 자료 = train 1,720행. 78행과 겹침 %s행(2-6; 78행은 모두 test 사용자 행). |" % fmt(len(k78 & S["T1720"])))
    P("| (b) 범위·피드백 분위수 | 아니오 | 같은 1,720행에서만 만듦(겹침 %s행). |" % fmt(len(k78 & S["T1720"])))
    P("| (c) 조건별 안내 층 선정 | 아니오(선정 규칙은 train 행만 읽음) | `demo/make_stratum_notes.py`가 `| train 폴드 밖 |` 행만 읽음. 다만 `docs/b2_failure_5km.md`의 test 열(352행, 78행 포함)이 같은 표에 열람 가능했다. |")
    P("| (d) 최종 평가 cold-start | **예**(평가 행) | 78행은 모두 test 사용자 352행에 들어 있다(%s행). |" % fmt(len(k78 & S["X352"])))
    P("| (e) 최종 평가 personalized | **예**(평가 행) | 442행 중 78행. 학습 1,531행과 겹침 %s행. 학습 1,531행에는 같은 test 사용자들의 앞쪽 행이 들어 있다(%s행). |" % (fmt(len(k78 & S["P1531"])), fmt(len({k for k in S["P1531"] if k in S["X352"]}))))
    P("| (f) 모델 선택 | 아니오 | 교차검증 자료 = train 1,720행(test 미사용, 겹침 %s행). |" % fmt(len(k78 & S["T1720"])))
    P("| (g) 사후 분석 43·47·54 | **예** | 세 분석의 자료에 포함(43: %s행, 47: %s행, 54: %s행). |" % (fmt(len(k78 & stages["g43"][1])), fmt(len(k78 & stages["g47"][1])), fmt(len(k78 & stages["g54"][1]))))
    P("| (g) 사후 분석 56·60 | **예**(test 탐색 열) | test 352행에 포함(%s행). 층 규칙·선택에는 쓰이지 않았다(train 폴드 밖). |" % fmt(len(k78 & S["X352"])))
    P("| 사양 수정 | **있음**(범위 규칙 1건) / 그 외 확인한 범위에서 없음 | 시연 범위 규칙을 표본 내 잔차에서 train 폴드 밖 잔차로 바꾼 사양(`docs/interval_calibration_spec_5km.md`, 커밋 76b5922)의 배경에는 이전 범위의 cold-start test 포함률 73.9%와 personalized 포함률 77.8%가 적혀 있다. 이 두 값에는 78행이 포함돼 있으므로(cold 352행에 78행, personalized 442행에 78행) 열람한 결과가 규칙 변경의 계기였다. 새 규칙 자체는 train 교차검증 잔차만으로 정했고(사양 1절) 78행의 정답을 규칙 계산에 쓰지 않았다. 그 외 49c02f8 이후 사양은 \"사후 분석/탐색\"으로 표기돼 있고(`docs/results_viewed_log.md` 6~8절) 시연 규칙·결론 범위를 바꾼 기록은 파일에서 확인하지 못했다. |")
    P("")
    P("- 이 78행의 정답 y와 T5는 최종 평가 실행 시점부터 열람한 자료다(`docs/results_viewed_log.md` 6절: \"personalized 평가 대상(442개·250명, test 사용자 78개 포함)의 같은 지표\").")
    P("")
    P("### 4-2. 대표성: 78행과 442행 전체 (나란히)")
    P("")
    t364 = tt.set_index(["uid", "t"]).loc[sorted(S["P442_train_users"])].reset_index()
    cols = {"78행(시연 학습 자료와 겹치지 않음)": describe(t78), "364행(겹침)": describe(t364), "442행 전체": describe(t442)}
    out += md_side(cols)
    P("")
    y78, y442 = t78.y.to_numpy(float), t442.y.to_numpy(float)
    P("- 78행의 y는 442행보다 분포가 넓다: |y| 중앙값 %.0f초 대 %.0f초, 10~90%% 분위 폭 %.0f초 대 %.0f초(표의 분위수 참고). 같은 비교는 표본이 작아(78행·49명) 불확실하며 원인은 확인하지 않았다." % (
        np.median(np.abs(y78)), np.median(np.abs(y442)), np.percentile(y78, 90) - np.percentile(y78, 10), np.percentile(y442, 90) - np.percentile(y442, 10)))
    P("- 위는 확인한 사실의 나열이다. 78행을 \"독립 테스트로 부를 수 있는지\"는 이 문서에서 판정하지 않는다.")
    P("- 78행이 모두 49명의 test 사용자 행이며(위 표의 사용자 수), 같은 사용자의 앞쪽 행은 personalized 학습(1,531행)에 들어 있다. 표의 분포 외에 층별 포함률 등은 계산하지 않았다.")
    P("")
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("wrote", OUT)
    summ = dict(late_end=n_late_end, late_start=n_late_start, late_obs=n_late_obs, week=n_week, evans_in_trin=n_evans_in_trin, trans_in_evin=n_trans_in_evin, ans_same=n_ans_same,
                end_min=float(tm.end_margin.min()), week_min=float(tm.week_margin.min()))
    print(summ)


if __name__ == "__main__":
    main()
