# -*- coding: utf-8 -*-
"""
경로 갱신 후보 확인(교수 피드백 11/17 C-7; 사양 docs/followup_1117_spec.md). 읽기 전용, 날짜·좌표 없이 개수와 거리만 적는다.
시간순 ZIP 둘 이상에 공통인 운동(경로 파일 이름·시작 시각이 같은 달리기)에서 **차이 % 상위 2건**(마지막 ZIP 기준, 차이 % = (GPS 재계산 − 건강 앱) ÷ 건강 앱)의
GPX 점 수와 재계산 거리(소수 6자리)가 ZIP 사이에서 바뀌었는지 비교한다. 공통 운동 전체의 변화 개수도 함께 센다.
원인은 단정하지 않는다("후보 확인"). 11/22 ZIP이 생기면 --zip 뒤에 이어 붙여 세 번째 시점까지 비교한다.
사용법(저장소 루트): python scripts/70_route_update_check.py --zip <이전 ZIP> <새 ZIP> [<더 새 ZIP> ...] [--write]
"""
import argparse
import io
import sys
import xml.etree.ElementTree as ET
import zipfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "distance_diff_display_results.md"
BEGIN, END = "<!-- route-update:begin -->", "<!-- route-update:end -->"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))
_spec = spec_from_file_location("distcheck67", ROOT / "scripts" / "67_distance_check.py")
dc = module_from_spec(_spec)
_spec.loader.exec_module(dc)
ia = dc.ia


def load(zip_path):
    """{(경로 파일 이름, 시작): dict(n, km, health_km, pct)}"""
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
            km = round(float(cum[-1]), 6)
            out[(w["route"], w["start"])] = dict(n=len(ts), km=km, health=w["km"], pct=(km - w["km"]) / w["km"] * 100.0)
    return out


def compare(zips):
    data = [load(z) for z in zips]
    common = set(data[0])
    for d in data[1:]:
        common &= set(d)
    last = data[-1]
    top = sorted(common, key=lambda k: -abs(last[k]["pct"]))[:2]
    lines = ["시점 %d개(시간순 ZIP %d개), 모든 시점에 공통인 경로 있는 운동 %d개(시점별 경로 있는 운동: %s)." % (len(zips), len(zips), len(common), " / ".join(str(len(d)) for d in data)), ""]
    lines += ["| 비교 | 공통 운동 | 점 수가 바뀐 운동 | 재계산 거리가 바뀐 운동 | 상위 2건 중 점 수가 바뀐 | 상위 2건 중 재계산 거리가 바뀐 |", "|---|---|---|---|---|---|"]
    for i in range(len(data) - 1):
        a, b = data[i], data[i + 1]
        pts = sum(1 for k in common if a[k]["n"] != b[k]["n"])
        dist = sum(1 for k in common if a[k]["km"] != b[k]["km"])
        tp = sum(1 for k in top if a[k]["n"] != b[k]["n"])
        td = sum(1 for k in top if a[k]["km"] != b[k]["km"])
        lines.append("| 시점 %d → %d | %d | %d | %d | %d / %d | %d / %d |" % (i + 1, i + 2, len(common), pts, dist, tp, len(top), td, len(top)))
    lines += ["", "상위 2건(마지막 시점 기준 |차이 %|가 큰 순서; 날짜·좌표 없음):", "", "| 상위 | 건강 앱 거리(km) | " + " | ".join("시점 %d 점 수 · GPS 재계산(km) · 차이 %%" % (i + 1) for i in range(len(data))) + " |",
              "|---|---|" + "---|" * len(data)]
    for r, k in enumerate(top, start=1):
        lines.append("| %d | %.3f | " % (r, last[k]["health"]) + " | ".join("%d점 · %.6f · %+.1f%%" % (d[k]["n"], d[k]["km"], d[k]["pct"]) for d in data) + " |")
    lines += ["", "확인한 것: 위 비교는 ZIP 시점 사이에 같은 운동의 GPX 점 수와 재계산 거리(소수 6자리)가 바뀌었는지다. **후보 확인**일 뿐이며 바뀌었든 아니든 거리 차이의 원인을 알려 주지 않는다. "
              "시점 수가 적고(%d개) 상위 2건은 차이가 큰 순서로 고른 것이라 전체를 대표하지 않는다." % len(zips)]
    return "\n".join(lines)


def write_block(text):
    doc = OUT.read_text(encoding="utf-8") if OUT.exists() else "# 거리 차이 표시 결과 (집계만, 날짜·좌표 없음)\n"
    block = BEGIN + "\n\n## 경로 갱신 후보 확인(`scripts/70_route_update_check.py`)\n\n" + text + "\n\n" + END
    if BEGIN in doc:
        i, j = doc.index(BEGIN), doc.index(END) + len(END)
        doc = doc[:i] + block + doc[j:]
    else:
        doc = doc.rstrip("\n") + "\n\n" + block + "\n"
    OUT.write_text(doc, encoding="utf-8", newline="\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", nargs="+", required=True, help="시간순 ZIP 경로 둘 이상(이전 → 새)")
    ap.add_argument("--write", action="store_true", help="docs/distance_diff_display_results.md의 해당 블록을 갱신")
    a = ap.parse_args(argv)
    if len(a.zip) < 2:
        ap.error("ZIP이 둘 이상 필요합니다.")
    text = compare(a.zip)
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
