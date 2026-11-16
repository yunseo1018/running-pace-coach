# -*- coding: utf-8 -*-
"""연구 파이프라인 결과 보존 점검(읽기 전용; 사양 docs/preprocess_parity_spec.md 5절). 공통 중복 판정 함수를 부르도록 바꾼 16번이 기존 결과를 그대로 내는지 확인한다.
- 114,425세션(위치 누락 0)에서 16번의 판정·묶음·남길 기록을 다시 계산한 제거 집합 = 기존 data/run_sessions_deduped.pkl과의 차집합(2,687건)
- config.load_main_sessions()의 105,709세션 assert, 주 분석 데이터셋 2,072행·349명 assert
사용법(저장소 루트): python scripts/66_research_results_check.py   (data/ 필요, 수 분)"""
import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))
import config  # noqa: E402
import preprocess_common as pc  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    m16 = _load(ROOT / "16_duplicate_dedup.py", "m16")
    rs = pd.read_pickle("data/run_sessions.pkl")
    ge = pd.read_pickle("data/session_gps_endpoints.pkl")
    pcnt = pd.read_pickle("data/session_point_counts.pkl")
    df = rs.merge(ge, on="session_id", how="inner").merge(pcnt, on="session_id", how="left")
    assert len(df) == len(rs) == 114425 and not df[["start_lat", "start_lon"]].isna().any().any(), "연구 자료에 위치 없는 세션이 있음"
    df["n_points"] = df["n_points"].fillna(0)
    assert (df["n_points"] > 0).all()
    edges = m16.find_duplicate_pairs(df)                    # 16번 함수(내부에서 공통 함수 pc.find_duplicate_pairs 호출)
    uf = pc.UnionFind({x for e in edges for x in (e[1], e[2])})
    for e in edges:
        uf.union(e[1], e[2])
    clusters = {}
    for sid in uf.parent:
        clusters.setdefault(uf.find(sid), []).append(sid)
    npts, dur = dict(zip(df.session_id, df.n_points)), dict(zip(df.session_id, df.duration_sec))
    removed = set()
    for mem in clusters.values():
        kept = pc.pick_kept([{"id": s, "n_points": npts[s], "duration": dur[s]} for s in mem])["id"]
        removed |= {s for s in mem if s != kept}
    old = pd.read_pickle("data/run_sessions_deduped.pkl")
    assert set(rs.session_id) - set(old.session_id) == removed and len(removed) == 2687, len(removed)
    assert len(config.load_main_sessions()) == 105709
    m43 = _load(ROOT / "43_within_person_5km.py", "m43")
    d, tr, te, grp, cache = m43.load_base()
    ds = m43.main_dataset(d, grp, cache)
    assert len(ds) == 2072 and ds.uid.nunique() == 349, (len(ds), ds.uid.nunique())
    print("연구 결과 보존 확인: 중복 제거 %d건(기존과 같음), 메인 세션 105,709, 평가 대상 2,072행·349명" % len(removed))


if __name__ == "__main__":
    main()
