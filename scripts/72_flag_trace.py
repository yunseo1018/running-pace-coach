# -*- coding: utf-8 -*-
"""
거리 표시 사례 추적(교수 피드백 11/22 3순위; 사양 docs/followup_1122_spec.md 3절). 읽기 전용, 날짜·좌표·세션 ID(경로 파일 이름)는 출력하지 않는다.
dist_flag 표시 기록(5km 적격 판정이 건강 앱 거리와 GPS 재계산 거리에서 다른 기록) 중 시작 시각 순서 N번째(기본 1번)를 마지막 ZIP에서 찾고,
같은 세션(경로 파일 이름 + 시작 시각)을 시간순 ZIP 여러 개에서 연결해 시점마다 한 줄을 적는다:
  원본 ZIP sha256 앞 8자리, 내보내기 날짜, GPS 점 수, 누락 구간(점 간격 60초 초과) 수, 반올림 전 건강 앱 거리·GPS 거리(km), 5km 적격 판정(건강 앱 기준·GPS 기준)
"판정이 처음 달라진 단계"(처음으로 건강 앱 기준과 GPS 기준 판정이 다르거나, 시점 사이에 어느 한쪽 판정이 바뀐 시점)를 적는다. 어느 거리가 맞는지 결론 내리지 않는다.
21개 시점 예측 변화(scripts/69)는 한 입력에 대한 민감도이며 독립 21건이 아니다.
사용법(저장소 루트): python scripts/72_flag_trace.py --zip <이전 ZIP> <새 ZIP> [<11/22 ZIP> ...] [--rank 1] [--write]
"""
import argparse
import hashlib
import io
import sys
import xml.etree.ElementTree as ET
import zipfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "distance_diff_display_results.md"
BEGIN, END = "<!-- flag-trace:begin -->", "<!-- flag-trace:end -->"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))
_spec = spec_from_file_location("distcheck67", ROOT / "scripts" / "67_distance_check.py")
dc = module_from_spec(_spec)
_spec.loader.exec_module(dc)
ia = dc.ia
KM_LO, KM_HI = ia.KM_LO, ia.KM_HI


def sha8(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def load(zip_path):
    """{(경로 파일 이름, 시작): dict(n, gap60, gps, health, start_sort)} 경로 있는 달리기만. 좌표는 읽되 저장하지 않는다."""
    mod, parse = ia.load_research()
    out = {}
    with zipfile.ZipFile(zip_path) as zf:
        main, gpx = ia.find_members(zf)
        for w in dc.workouts_with_routes(zf, main):
            member = gpx.get(w["route"])
            if not member or not w["km"] or w["km"] <= 0:
                continue
            try:
                ts, lat, lon = ia.read_gpx(io.BytesIO(zf.read(member)))
            except (ET.ParseError, ValueError):
                continue
            if len(ts) < 2:
                continue
            cum, _ = mod.feas.cum_with_skip(parse, lat, lon, ts)
            out[(w["route"], w["start"])] = dict(n=len(ts), gap60=int((np.diff(np.array(ts)) > 60).sum()), gps=float(cum[-1]), health=float(w["km"]), start=w["start"])
    return out


def judge(km):
    return KM_LO <= km <= KM_HI


def trace(zips, rank):
    data = [load(z) for z in zips]
    last = data[-1]
    flagged = sorted((k for k, v in last.items() if judge(v["gps"]) != judge(v["health"])), key=lambda k: last[k]["start"])
    if rank < 1 or rank > len(flagged):
        raise SystemExit("마지막 ZIP의 표시 기록은 %d개입니다(--rank %d 불가)." % (len(flagged), rank))
    key = flagged[rank - 1]
    lines = ["마지막 시점의 표시 기록(dist_flag = 1) %d개 중 시작 시각 순서 %d번째를 시점마다 연결했다(연결 키는 출력하지 않음).\n" % (len(flagged), rank),
             "| 시점 | 원본 ZIP sha256(앞 8자리) | 내보내기 날짜 | GPS 점 수 | 누락 구간(60초 초과) | 건강 앱 거리(km, 반올림 전) | GPS 거리(km, 반올림 전) | 건강 앱 기준 5km 적격 | GPS 기준 5km 적격 | 두 기준 판정 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    first_diff = None
    prev = None
    changed = []
    for i, (z, d) in enumerate(zip(zips, data), start=1):
        try:
            ed = ia.read_export_date(z) or "미확인"
        except Exception:
            ed = "미확인"
        v = d.get(key)
        if v is None:
            lines.append("| %d | %s | %s | (이 시점에 없음) | | | | | | |" % (i, sha8(z), ed))
            continue
        hj, gj = judge(v["health"]), judge(v["gps"])
        if first_diff is None and hj != gj:
            first_diff = i
        if prev is not None and (prev[0] != hj or prev[1] != gj):
            changed.append(i)
        prev = (hj, gj)
        lines.append("| %d | %s | %s | %d | %d | %.6f | %.6f | %s | %s | %s |" % (i, sha8(z), ed, v["n"], v["gap60"], v["health"], v["gps"], "예" if hj else "아니오", "예" if gj else "아니오", "같음" if hj == gj else "다름"))
    lines += ["", "**판정이 처음 달라진 단계**: " + (("시점 %d(첫 시점이라 이전 ZIP이 없어 처음 달라진 시점인지는 알 수 없다; 이 시점부터 두 기준 판정이 다르다)" if first_diff == 1 else "시점 %d(그 시점부터 두 기준 판정이 다르다; 앞선 시점에는 이 기록이 없었거나 같았다)") % first_diff if first_diff else "없음(모든 시점에서 두 기준의 판정이 같거나 기록이 없다)"),
              "**시점 사이에 어느 한쪽 판정이 바뀐 단계**: " + (", ".join("시점 %d" % c for c in changed) if changed else "없음(두 기준 각각의 판정이 시점 사이에 바뀌지 않았다)"),
              "", "확인한 것은 시점별 값과 판정이다. 어느 거리가 맞는지는 이 자료로 알 수 없고 결론 내리지 않는다. 21개 시점 예측 변화(`scripts/69_quality_compare.py`)는 **한 입력에 대한 민감도이며 독립 21건이 아니다**. "
              "시점 수가 적고(%d개) 한 기록의 관찰이라 일반화하지 않는다." % len(zips)]
    if len(zips) < 3:
        lines.append("11/22 ZIP을 포함한 세 번째 시점은 아직 실행하지 않았다(미실행). ZIP이 생기면 `--zip` 뒤에 이어 붙여 다시 실행한다.")
    return "\n".join(lines)


def write_block(text):
    doc = OUT.read_text(encoding="utf-8") if OUT.exists() else "# 거리 차이 표시 결과 (집계만, 날짜·좌표 없음)\n"
    block = BEGIN + "\n\n## 표시 기록 시점별 추적(`scripts/72_flag_trace.py`)\n\n" + text + "\n\n" + END
    if BEGIN in doc:
        i, j = doc.index(BEGIN), doc.index(END) + len(END)
        doc = doc[:i] + block + doc[j:]
    else:
        doc = doc.rstrip("\n") + "\n\n" + block + "\n"
    OUT.write_text(doc, encoding="utf-8", newline="\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", nargs="+", required=True, help="시간순 ZIP 경로 하나 이상(이전 → 새)")
    ap.add_argument("--rank", type=int, default=1, help="마지막 ZIP의 표시 기록을 시작 시각 순으로 센 번호(기본 1)")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    text = trace(a.zip, a.rank)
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
