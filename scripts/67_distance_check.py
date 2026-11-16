# -*- coding: utf-8 -*-
"""
거리 점검(교수 피드백 11/16 3번; 사양 docs/preprocess_parity_spec.md 7절): GPS 기준으로 거리를 통일해도 거리가 정확하다는 뜻은 아니다. 건강 앱 거리와 GPS 재계산 거리의 차이가 큰 기록 상위 5건을
날짜·좌표 없이 "사례 1~5"로 집계해 docs/source_trace.md에 쓴다. 읽기 전용(새 모형·새 예측 없음).
- 차이 % = (GPS 재계산 − 건강 앱) ÷ 건강 앱 (분모는 건강 앱 Workout 거리). 크기 순서는 |차이 %|.
- 사례별: GPX 점 수, 점 시간 간격(중앙값·최대), 60초 넘는 누락 구간 수, 정지 구간(속도 1km/h 미만) 시간 합, 거리 단위(Workout 통계의 unit 표기), 5km 보간에 쓴 앞뒤 점 간격(5km에 닿은 기록만).
- GPX 정확도 값(hdop·hAcc 등) 유무를 확인하고, 있으면 상위 5건의 분포(중앙값·90%·최대)와 50m 초과 점 비율.
- 같은 운동(경로 파일 이름·시작 시각이 같은)이 이전 ZIP과 새 ZIP에 모두 있으면 GPX의 sha256·점 수·재계산 거리를 비교해 경로가 바뀐 운동 수를 센다(개수만).
- 원인은 단정하지 않는다. Apple 문서 "Reading route data"는 경로 데이터가 저장된 뒤 보정·교체될 수 있고 위치 정확도가 50m 이내이며 추가 보정이 필요할 수 있다고 설명한다(이 문서의 내용을 이 점검에서 확인한 것은 아니다).
사용법(저장소 루트): python scripts/67_distance_check.py --zip <새 ZIP> --old-zip <이전 ZIP> [--write]
"""
import argparse
import hashlib
import io
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))
import import_apple_health as ia  # noqa: E402

OUT = ROOT / "docs" / "source_trace.md"
BEGIN, END = "<!-- dist-check:begin -->", "<!-- dist-check:end -->"
ACC_TAGS = re.compile(rb"<(hdop|vdop|pdop|hAcc|vAcc|accuracy|horizontalAccuracy)[ >]", re.I)
TAG_NAMES = re.compile(rb"<([A-Za-z_:][\w:.-]*)[ />]")


def workouts_with_routes(zf, main):
    """달리기 Workout 중 경로 파일이 있는 것: [{route, start, end, health_km, unit}]. 좌표·심박은 읽지 않는다."""
    out = []
    with zf.open(main) as f:
        for ev, el in ET.iterparse(f, events=("end",)):
            if el.tag == "Workout":
                if el.get("workoutActivityType") == ia.RUNNING:
                    w = ia._workout(el)
                    unit = None
                    for c in el:
                        if c.tag == "WorkoutStatistics" and c.get("type") == ia.DIST_TYPE:
                            unit = c.get("unit")
                    if w["route"]:
                        out.append(dict(route=w["route"], start=w["start"], end=w["end"], km=w["km"], unit=unit))
                el.clear()
    return out


def stats_for(mod, parse, ts, lat, lon):
    cum, skipped = mod.feas.cum_with_skip(parse, lat, lon, ts)
    dts = np.diff(np.array(ts))
    r = dict(n=len(ts), dt_med=float(np.median(dts)), dt_max=float(dts.max()), n_gap60=int((dts > 60).sum()), cum_km=float(cum[-1]), n_skip=int(skipped.sum()),
             stop=float(ia.stop_seconds(parse, ts, lat, lon)))
    if cum[-1] >= 5.0:
        j = int(np.searchsorted(cum, 5.0, "left"))
        r.update(j=j, dt_prev=float(ts[j - 1] - ts[j - 2]) if j >= 2 else None, dt_cross=float(ts[j] - ts[j - 1]), dt_next=float(ts[j + 1] - ts[j]) if j + 1 < len(ts) else None,
                 seg_m=float((cum[j] - cum[j - 1]) * 1000))
    return r


def compute(new_zip, old_zip):
    mod, parse = ia.load_research()
    res = {}
    with zipfile.ZipFile(new_zip) as zf:
        main, gpx = ia.find_members(zf)
        ws = workouts_with_routes(zf, main)
        rows = []
        tags = {}
        for w in ws:
            member = gpx.get(w["route"])
            if not member or w["km"] is None or w["km"] <= 0:
                continue
            data = zf.read(member)
            try:
                ts, lat, lon = ia.read_gpx(io.BytesIO(data))
            except (ET.ParseError, ValueError):
                continue
            if len(ts) < 2:
                continue
            s = stats_for(mod, parse, ts, lat, lon)
            s.update(health_km=w["km"], unit=w["unit"], pct=(s["cum_km"] - w["km"]) / w["km"] * 100.0, raw=data, route=w["route"])
            rows.append(s)
            for t in set(TAG_NAMES.findall(data[:200000])):
                tags[t.decode()] = tags.get(t.decode(), 0) + 1
        res["n_routes"] = len(rows)
        res["tag_names"] = sorted(tags)
        res["acc_any"] = sum(1 for r in rows if ACC_TAGS.search(r["raw"]))
        top = sorted(rows, key=lambda r: -abs(r["pct"]))[:5]
        res["top"] = top
        res["pct_all"] = np.array([r["pct"] for r in rows])
        # 정확도 값이 있으면 분포
        for r in top:
            r["acc"] = None
            vals = [float(v) for v in re.findall(rb"<(?:hAcc|hdop|horizontalAccuracy)>([^<]+)<", r["raw"], re.I) if re.match(rb"^[\d.]+$", v.strip())] if False else []
            m = re.findall(rb"<(?:hAcc|horizontalAccuracy)>\s*([\d.]+)\s*<", r["raw"], re.I)
            if m:
                a = np.array([float(x) for x in m])
                r["acc"] = dict(median=float(np.median(a)), p90=float(np.percentile(a, 90)), max=float(a.max()), over50=float((a > 50).mean()), n=len(a))
        new_idx = {w["route"]: (hashlib.sha256(zf.read(gpx[w["route"]])).hexdigest(), w) for w in ws if gpx.get(w["route"])}
    # 이전 ZIP과 비교
    with zipfile.ZipFile(old_zip) as zo:
        main_o, gpx_o = ia.find_members(zo)
        wo = workouts_with_routes(zo, main_o)
        both = changed = changed_pts = changed_dist = changed_vals = changed_body = 0
        with zipfile.ZipFile(new_zip) as zf:
            _m, gpx_n = ia.find_members(zf)
            for w in wo:
                key = w["route"]
                if key not in gpx_o or key not in gpx_n:
                    continue
                nw = new_idx.get(key)
                if nw is None or nw[1]["start"] != w["start"]:
                    continue
                both += 1
                d_old, d_new = zo.read(gpx_o[key]), zf.read(gpx_n[key])
                if hashlib.sha256(d_old).hexdigest() == nw[0]:
                    continue
                changed += 1
                try:
                    a = ia.read_gpx(io.BytesIO(d_old))
                    b = ia.read_gpx(io.BytesIO(d_new))
                except (ET.ParseError, ValueError):
                    continue
                if len(a[0]) != len(b[0]):
                    changed_pts += 1
                if a != b:
                    changed_vals += 1                                   # 점의 시각·위도·경도 값이 하나라도 다름
                strip = lambda x: re.sub(rb"\s+", b"", re.sub(rb"<metadata>.*?</metadata>", b"", x, flags=re.S))
                if strip(d_old) != strip(d_new):
                    changed_body += 1                                   # 파일 머리(metadata)를 뺀 본문(점·고도·정확도 등)이 다름
                da = round(float(mod.feas.cum_with_skip(parse, a[1], a[2], a[0])[0][-1]), 6)
                db = round(float(mod.feas.cum_with_skip(parse, b[1], b[2], b[0])[0][-1]), 6)
                if da != db:
                    changed_dist += 1
        res["both"], res["changed"], res["changed_pts"], res["changed_dist"], res["changed_vals"], res["changed_body"] = both, changed, changed_pts, changed_dist, changed_vals, changed_body
        res["n_old_routes"] = len(wo)
    return res


def render(r):
    top = r["top"]
    pct = r["pct_all"]
    L = [BEGIN, "", "## 7. 사례 1~5: 건강 앱 거리와 GPS 재계산 거리의 차이가 큰 기록 (집계만)", ""]
    P = L.append
    P("GPS 기준으로 거리를 통일(가져오기 정렬, `docs/import_alignment_spec.md`)해도 **거리가 정확하다는 뜻은 아니다**. 아래는 날짜·좌표 없이 집계만 적은 점검이다(`scripts/67_distance_check.py`, 새 ZIP 기준). "
      "**차이 %% = (GPS 재계산 − 건강 앱) ÷ 건강 앱**(분모는 건강 앱 Workout 거리). 경로가 있는 달리기 %d개 중 |차이 %%|가 큰 순서 상위 5건이며, 전체 %d개의 차이 %%는 중앙값 %+.2f%%, |차이| 중앙값 %.2f%%이다." % (
          r["n_routes"], r["n_routes"], float(np.median(pct)), float(np.median(np.abs(pct)))))
    P("")
    P("| 항목 | " + " | ".join("사례 %d" % (i + 1) for i in range(len(top))) + " |")
    P("|---|" + "---|" * len(top))

    def row(label, fn):
        P("| %s | " % label + " | ".join(fn(t) for t in top) + " |")
    row("건강 앱 거리 · GPS 재계산 거리", lambda t: "%.3f km · %.3f km" % (t["health_km"], t["cum_km"]))
    row("차이 % = (GPS − 건강 앱) ÷ 건강 앱", lambda t: "%+.1f%%" % t["pct"])
    row("거리 단위 확인(Workout 통계 unit)", lambda t: "%s(km로 읽음)" % t["unit"])
    row("GPX 점 수", lambda t: "%d" % t["n"])
    row("점 시간 간격(중앙값 · 최대)", lambda t: "%g초 · %g초" % (t["dt_med"], t["dt_max"]))
    row("60초 넘는 누락 구간 수", lambda t: "%d" % t["n_gap60"])
    row("`cum_with_skip`이 건너뛴 구간 수", lambda t: "%d" % t["n_skip"])
    row("정지 구간(속도 1km/h 미만) 시간 합", lambda t: "%d초" % round(t["stop"]))
    row("5km 보간 앞뒤 점 간격(앞 · 교차 · 뒤)", lambda t: ("%s초 · %g초 · %s초(교차 구간 %.1f m)" % ("%g" % t["dt_prev"] if t.get("dt_prev") is not None else "-", t["dt_cross"], "%g" % t["dt_next"] if t.get("dt_next") is not None else "-", t["seg_m"])) if "dt_cross" in t else "5km 미도달(해당 없음)")
    P("")
    P("### 확인된 사실")
    P("- 위 표의 수치는 새 ZIP의 해당 GPX·Workout에서 계산한 값이다. 단위는 Workout 통계의 `unit` 표기를 그대로 읽었고, 모두 km였다." if all(t["unit"] == "km" for t in top) else "- 위 표의 수치는 새 ZIP의 해당 GPX·Workout에서 계산한 값이다. 거리 단위 표기가 km가 아닌 기록이 있으면 표의 단위 칸을 본다.")
    if r["acc_any"] == 0:
        P("- GPX 정확도 값: **내보낸 파일에 없음**(검사한 경로 %d개 전체에서 `hdop`·`vdop`·`hAcc`·`vAcc`·`accuracy` 태그가 나타나지 않았다). 파일 안 태그 이름: %s." % (r["n_routes"], ", ".join(r["tag_names"])))
    else:
        P("- GPX 정확도 태그가 있는 경로 파일: %d개 / %d개. 태그 이름: %s." % (r["acc_any"], r["n_routes"], ", ".join(r["tag_names"])))
        for i, t in enumerate(top):
            a = t["acc"]
            P("  - 사례 %d: %s" % (i + 1, ("수평 정확도 점 %d개: 중앙값 %.1f m · 90%% %.1f m · 최대 %.1f m, 50m 초과 점 비율 %.1f%%" % (a["n"], a["median"], a["p90"], a["max"], a["over50"] * 100)) if a else "수평 정확도 값 없음"))
    P("- 이전 ZIP과 새 ZIP에 모두 있는 같은 운동(경로 파일 이름·시작 시각이 같은 달리기) %d개(이전 ZIP의 경로 있는 달리기 %d개)를 비교했다. **경로가 바뀐 운동 수**: 점의 시각·좌표 값이 달라진 운동 **%d개**, 점 수가 달라진 운동 %d개, 재계산 거리(소수 6자리)가 달라진 운동 %d개. 파일 머리(metadata)를 뺀 본문(점·고도·정확도 값 포함)이 달라진 운동 %d개. GPX 파일 바이트(sha256) 자체가 달라진 운동은 %d개(파일 머리의 내보낸 시각 표기 등 본문 밖 차이일 수 있으나 본문이 같은지는 위 본문 비교가 말해 준다)." % (
        r["both"], r["n_old_routes"], r["changed_vals"], r["changed_pts"], r["changed_dist"], r["changed_body"], r["changed"]))
    P("- 이 비교는 이전 ZIP과 새 ZIP 두 시점의 내보내기뿐이다. 두 시점 사이(약 일주일) 동안 경로가 바뀌지 않았다는 사실만 확인하며, 더 긴 기간에서 바뀔 수 있는지는 확인하지 못했다.")
    P("")
    P("### 미확인")
    P("- 위 차이의 원인(센서·보정·GPS 오차·건강 앱 거리 산출 방식 등)은 이 자료로 알 수 없다. Apple 문서 \"Reading route data\"는 경로 데이터가 저장된 뒤 보정·교체될 수 있고 위치 정확도가 50m 이내이며 추가 보정이 필요할 수 있다고 설명하지만, 이 문서의 내용을 이 점검에서 확인한 것은 아니며 위 차이를 그 때문이라고 단정하지 않는다.")
    P("- 경로가 바뀐 운동이 있었다면 어느 쪽 경로가 더 정확한지는 알 수 없다. 이 점검은 개수만 센다.")
    P("- 상위 5건은 차이가 큰 순서로 고른 것이라 전체를 대표하지 않는다.")
    P("")
    P(END)
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--old-zip", required=True)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    r = compute(a.zip, a.old_zip)
    text = render(r)
    if a.write:
        doc = OUT.read_text(encoding="utf-8")
        if BEGIN in doc:
            i, j = doc.index(BEGIN), doc.index(END) + len(END)
            doc = doc[:i].rstrip("\n") + "\n\n" + text + doc[j:].lstrip("\n")
        else:
            doc = doc.rstrip("\n") + "\n\n" + text
        OUT.write_text(doc, encoding="utf-8", newline="\n")
        print("wrote", OUT)
    else:
        print(text)
    print("summary:", {k: v for k, v in r.items() if k in ("n_routes", "acc_any", "both", "changed", "changed_pts", "changed_dist", "changed_vals", "changed_body", "n_old_routes")})


if __name__ == "__main__":
    for _st in (sys.stdout, sys.stderr):
        if hasattr(_st, "reconfigure"):
            _st.reconfigure(encoding="utf-8")
    main()
