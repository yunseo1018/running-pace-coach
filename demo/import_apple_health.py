# -*- coding: utf-8 -*-
"""
애플 건강 내보내기 ZIP -> 시연용 CSV (demo/coach_demo.py 입력).
사용: python demo/import_apple_health.py --zip 내보내기.zip --out <저장소 밖 폴더>/runs.mine.csv

- ZIP 안 apple_health_export/의 메인 XML(내보내기.xml 또는 export.xml)을 iterparse로 스트리밍해 읽는다(약 1GB도 메모리에 올리지 않음).
- 달리기 = Workout(workoutActivityType=HKWorkoutActivityTypeRunning). 거리 = 자식 WorkoutStatistics(DistanceWalkingRunning)의 sum(km로 환산).
- 경로 = 자식 WorkoutRoute/FileReference의 path -> workout-routes/*.gpx. 경로가 있는 기록(주로 애플워치)에만 t5_sec·stop_sec를 채운다.
- t5_sec: 경로가 있고 거리가 5.0~5.5km일 때만. 연구 파이프라인(38_build_5km_dataset.py의 compute_t5 + 37의 cum_with_skip·01의 haversine/속도 임계)을 그대로 불러 쓴다
  (누적 haversine 5.000km 도달 시각의 인접 두 점 선형 보간, 세션 첫 점부터의 경과 시간). 이를 위해 numpy/pandas가 필요하다(시연 본체 coach_demo.py는 표준 라이브러리만 쓴다).
- stop_sec: 같은 GPX에서 시간차 > 0이고 속도 1km/h 미만인 점 사이 구간의 시간 합(세션 전체; docs/posthoc_spec_b2_failure_5km.md 5절 3).
- 판정 기준 정렬(docs/import_alignment_spec.md): 경로(GPX)가 있는 기록은 start_time·end_time·duration_sec를 GPX 첫·마지막 점 시각으로, distance_km를 GPX haversine 재계산(연구와 같은 함수)으로 정하고
  건강 앱 거리는 distance_km_health에 남긴다(distance_src = gpx). 경로가 없으면 end_time = start_time + Workout duration 속성, distance_km = 건강 앱 거리(distance_src = health). 5.0~5.5km 판정은 distance_km 기준.
- 시간대: start_time·end_time은 +0900 등 표기를 바꾸지 않고 현지 벽시계 시각 그대로(시간대 표기 없이) 적는다. coach_demo는 표기 없는 시각을 UTC로 두고 일관되게 쓰므로 --asof도 같은 벽시계(한국 시각)로 지정하면 된다.
- 좌표는 어디에도 저장하거나 출력하지 않는다. 출력 CSV(개인 건강 데이터)는 저장소 밖에 두며 --out이 저장소 안이면 경고하고 멈춘다.
"""
import argparse
import csv
import io
import hashlib
import os
import re
import shutil
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess_common as pc          # 연구(16번)와 같은 중복 판정 함수
RUNNING = "HKWorkoutActivityTypeRunning"
DIST_TYPE = "HKQuantityTypeIdentifierDistanceWalkingRunning"
HR_TYPE = "HKQuantityTypeIdentifierHeartRate"
KM_LO, KM_HI = 5.0, 5.5
STOP_KMH = 1.0
COLUMNS = ["start_time", "end_time", "distance_km", "duration_sec", "avg_hr", "t5_sec", "stop_sec", "source", "distance_src", "distance_km_health", "has_loc", "dist_diff_pct", "dist_flag"]
_RESEARCH = None


def load_research():
    """연구 파이프라인의 T5 함수(38_build_5km_dataset.compute_t5)와 haversine·속도 임계(37·01)를 그대로 가져온다. 반환 (모듈 38, parse)."""
    global _RESEARCH
    if _RESEARCH is None:
        old = os.getcwd()
        os.chdir(REPO)                      # 38·37이 상대 경로로 서로(와 01)를 읽는다
        sys.path.insert(0, str(REPO))
        saved = (sys.stdout, sys.stderr)    # config.py가 import 때 stdout/stderr를 감싸 바꾸므로 끝난 뒤 원래대로 되돌린다
        sys.stdout = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        sys.stderr = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
        try:
            spec = spec_from_file_location("build38", REPO / "38_build_5km_dataset.py")
            mod = module_from_spec(spec)
            spec.loader.exec_module(mod)
            _RESEARCH = (mod, mod.feas.import_parser())
        finally:
            sys.stdout, sys.stderr = saved
            os.chdir(old)
            sys.path.pop(0)
    return _RESEARCH


def inside_repo(path):
    p = Path(path).resolve()
    try:
        p.relative_to(REPO)
        return True
    except ValueError:
        return False


def parse_apple_time(text):
    """'2025-10-12 07:00:00 +0900' -> (벽시계 naive datetime, 에포크 초). 벽시계는 시간대 표기를 떼기만 하고 변환하지 않는다."""
    dt = datetime.strptime(text.strip(), "%Y-%m-%d %H:%M:%S %z")
    return dt.replace(tzinfo=None), dt.timestamp()


def find_members(zf):
    """(메인 XML 멤버 이름, {gpx 파일 이름: 멤버 이름}).
    한국어 로케일 ZIP은 파일 이름이 UTF-8 표시 없이 저장되어 파이썬이 깨진 글자로 읽을 수 있으므로(실제 ZIP에서 확인) 이름 대신
    '_cda가 아닌 XML 중 가장 큰 것'을 메인 XML로 쓴다(export.xml / 내보내기.xml 이름이면 그대로 맞는다)."""
    xmls = [i for i in zf.infolist() if i.filename.lower().endswith(".xml") and "_cda" not in i.filename.rsplit("/", 1)[-1].lower()]
    if not xmls:
        raise SystemExit("오류: ZIP 안에서 메인 XML(내보내기.xml 또는 export.xml)을 찾지 못했습니다.")
    main = max(xmls, key=lambda i: i.file_size).filename
    gpx = {n.rsplit("/", 1)[-1]: n for n in zf.namelist() if n.lower().endswith(".gpx")}
    return main, gpx


def _km(value, unit):
    v = float(value)
    return v / 1000.0 if unit == "m" else (v * 1.609344 if unit == "mi" else v)


def _workout(el):
    """Workout 요소 -> dict. 자식 요소는 이 시점에 모두 읽혀 있다."""
    d = {"start": el.get("startDate"), "end": el.get("endDate"), "src": el.get("sourceName") or "", "km": None, "hr": None, "route": None,
         "dur_s": _duration_sec(el.get("duration"), el.get("durationUnit"))}
    for ch in el:
        if ch.tag == "WorkoutStatistics":
            if ch.get("type") == DIST_TYPE and ch.get("sum") is not None:
                d["km"] = _km(ch.get("sum"), ch.get("unit") or "km")
            elif ch.get("type") == HR_TYPE and ch.get("average") is not None:
                d["hr"] = float(ch.get("average"))
        elif ch.tag == "WorkoutRoute":
            for fr in ch:
                if fr.tag == "FileReference" and fr.get("path"):
                    d["route"] = fr.get("path").rsplit("/", 1)[-1]
    if d["km"] is None and el.get("totalDistance") is not None:
        d["km"] = _km(el.get("totalDistance"), el.get("totalDistanceUnit") or "km")
    return d


def iter_workouts(stream):
    """XML 스트림을 iterparse로 읽어 달리기 Workout만 차례로 내준다(처리한 최상위 요소는 즉시 비워 메모리를 쓰지 않음)."""
    root, depth = None, 0
    for ev, el in ET.iterparse(stream, events=("start", "end")):
        if ev == "start":
            if root is None:
                root = el
            depth += 1
            continue
        depth -= 1
        if depth == 1:                                   # 최상위 자식 하나가 끝남
            if el.tag == "Workout" and el.get("workoutActivityType") == RUNNING:
                yield _workout(el)
            root.clear()


def read_gpx(stream):
    """GPX -> (epoch 초 목록, 위도 목록, 경도 목록). 좌표는 메모리 안에서만 쓰고 저장·출력하지 않는다."""
    ts, lat, lon = [], [], []
    cur = None
    for ev, el in ET.iterparse(stream, events=("start", "end")):
        tag = el.tag.rsplit("}", 1)[-1]
        if ev == "start":
            if tag == "trkpt":
                cur = [float(el.get("lat")), float(el.get("lon")), None]
            continue
        if tag == "time" and cur is not None:
            cur[2] = datetime.fromisoformat((el.text or "").strip().replace("Z", "+00:00")).timestamp()
        elif tag == "trkpt":
            if cur and cur[2] is not None:
                lat.append(cur[0])
                lon.append(cur[1])
                ts.append(cur[2])
            cur = None
            el.clear()
    return ts, lat, lon


def stop_seconds(parse, ts, lat, lon):
    """시간차 > 0이고 속도 1km/h 미만인 점 사이 구간의 시간 합(초, 세션 전체)."""
    total = 0.0
    for i in range(1, len(ts)):
        dt = ts[i] - ts[i - 1]
        if dt > 0 and parse.haversine_km(lat[i - 1], lon[i - 1], lat[i], lon[i]) / dt * 3600.0 < STOP_KMH:
            total += dt
    return total


def t5_from_points(ts, lat, lon):
    """연구 파이프라인의 compute_t5 그대로. 경로 누적 거리가 5.000km에 닿지 않으면 None."""
    mod, parse = load_research()
    cum, _ = mod.feas.cum_with_skip(parse, lat, lon, ts)
    if not (len(cum) > 1 and cum[-1] >= 5.0):
        return None
    return float(mod.compute_t5(parse, {"latitude": lat, "longitude": lon, "timestamp": ts}, ts[0]))


def _duration_sec(value, unit):
    """Workout duration 속성 -> 초. 단위 min/sec/hr(없으면 min로 보지 않고 None)."""
    if value is None:
        return None
    v = float(value)
    u = (unit or "").lower()
    if u in ("min", "minute", "minutes"):
        return v * 60.0
    if u in ("s", "sec", "second", "seconds"):
        return v
    if u in ("hr", "h", "hour", "hours"):
        return v * 3600.0
    return None


def wall_from_epoch(ep, offset_sec):
    """UTC 에포크 초 + 오프셋(초) -> 현지 벽시계 naive datetime(시간대 표기 없음)."""
    return datetime.fromtimestamp(ep + offset_sec, tz=timezone.utc).replace(tzinfo=None)


def build_rows(zip_path, end_basis="gpx", dist_src="gpx", dedup="common"):
    """ZIP -> (CSV 행 목록, 이유별 개수). 좌표·개별 값은 반환하지 않는다. 판정 기준은 docs/import_alignment_spec.md, 중복 판정은 docs/preprocess_parity_spec.md.
    end_basis/dist_src/dedup은 수정 전후 비교(scripts/65_parity_diff.py)용 선택지이며 기본값이 현재 규칙이다: end_basis 'gpx'(GPX 점 시각)|'workout'(Workout 종료−시작), dist_src 'gpx'|'health'(건강 앱 거리), dedup 'common'(공통 함수)|'time_only'(시각만)|'none'."""
    mod, parse = load_research()
    st = {"달리기 전체": 0, "CSV에 쓴 달리기": 0, "거리 정보 없어 제외": 0, "경로가 있는 기록": 0, "t5 계산됨": 0,
          "t5 비움: 거리가 5.0~5.5km 아님": 0, "t5 비움: 5km 후보인데 경로 없음": 0, "t5 비움: 경로 파일 없음·읽기 실패": 0, "t5 비움: 경로 거리 5km 미달": 0,
          "거리 출처 gpx(GPX 점 재계산)": 0, "거리 출처 health(건강 앱)": 0,
          "5km 판정이 바뀐 기록: 후보가 됨(건강 앱 거리 기준 아님 → GPX 거리 기준 5.0~5.5km)": 0, "5km 판정이 바뀐 기록: 후보에서 빠짐(건강 앱 거리 기준 5.0~5.5km → GPX 거리 기준 아님)": 0,
          "종료 시각·경과 시간을 GPX 점 시각으로 정한 기록": 0, "종료 시각을 시작+duration 속성으로 정한 기록(경로 없음)": 0, "duration 속성이 없어 종료−시작을 쓴 기록": 0,
          "기존 방식(종료−시작)과 경과 시간이 60초 넘게 다른 기록": 0,
          "거리 차이 표시(dist_flag=1: 5km 적격 판정이 건강 앱 거리와 GPS 거리에서 다름)": 0,
          "시간이 겹쳐 하나로 처리한 기록 묶음": 0, "그 묶음에 든 기록": 0, "위치 없이 시각만으로 판정한 쌍": 0, "위치(시작 좌표)까지 보고 판정을 마친 기록": 0}
    rows, recs = [], []
    with zipfile.ZipFile(zip_path) as zf:
        main, gpx = find_members(zf)
        with zf.open(main) as xml:
            for w in iter_workouts(xml):
                st["달리기 전체"] += 1
                if not w["start"]:
                    st["거리 정보 없어 제외"] += 1
                    continue
                s_wall, s_ep = parse_apple_time(w["start"])
                e_ep = parse_apple_time(w["end"])[1] if w["end"] else None
                offset = (s_wall - datetime(1970, 1, 1)).total_seconds() - s_ep        # Workout 시작 시각의 UTC 오프셋(초)
                health_km = w["km"]
                health_cand = health_km is not None and KM_LO <= health_km <= KM_HI
                pts = None
                if w["route"]:
                    st["경로가 있는 기록"] += 1
                    member = gpx.get(w["route"])
                    if member:
                        try:
                            with zf.open(member) as g:
                                pts = read_gpx(io.BytesIO(g.read()))
                        except (ET.ParseError, ValueError, KeyError):
                            pts = None
                    if not pts or len(pts[0]) < 2:
                        pts = None
                        if health_cand:
                            st["t5 비움: 경로 파일 없음·읽기 실패"] += 1
                if pts is None and health_km is None:
                    st["거리 정보 없어 제외"] += 1
                    continue
                stop = t5 = None
                loc = None
                n_pts = 0
                gps_km = None
                if pts:
                    ts, lat, lon = pts
                    cum, _skipped = mod.feas.cum_with_skip(parse, lat, lon, ts)
                    gps_km = float(cum[-1])                                            # 건강 앱 거리와의 차이 표시용(예측·제외에 쓰지 않음)
                    loc, n_pts = (lat[0], lon[0]), len(ts)                             # 시작 좌표·점 개수는 중복 판정에만 쓰고 저장하지 않는다
                    stop = stop_seconds(parse, ts, lat, lon)
                    if dist_src == "gpx" or health_km is None:
                        dist_raw = float(cum[-1])                                       # 연구와 같은 함수(haversine + 스킵 규칙), 반올림하지 않은 값으로 후보 판정
                        src_d = "gpx"
                        st["거리 출처 gpx(GPX 점 재계산)"] += 1
                    else:
                        dist_raw = health_km
                        src_d = "health"
                        st["거리 출처 health(건강 앱)"] += 1
                    if end_basis == "gpx" or e_ep is None:
                        start_wall, end_wall = wall_from_epoch(ts[0], offset), wall_from_epoch(ts[-1], offset)
                        dur = int(round(ts[-1] - ts[0]))
                        st["종료 시각·경과 시간을 GPX 점 시각으로 정한 기록"] += 1
                    else:
                        start_wall, dur = s_wall, int(round(e_ep - s_ep))
                        end_wall = s_wall + timedelta(seconds=dur)
                    dist = round(dist_raw, 6)
                else:
                    dist_raw = health_km
                    dist = round(health_km, 6)
                    src_d = "health"
                    dur_attr = w.get("dur_s")
                    if dur_attr is not None:
                        dur_f = dur_attr
                        st["종료 시각을 시작+duration 속성으로 정한 기록(경로 없음)"] += 1
                    elif e_ep is not None:
                        dur_f = e_ep - s_ep
                        st["duration 속성이 없어 종료−시작을 쓴 기록"] += 1
                    else:
                        st["거리 정보 없어 제외"] += 1
                        continue
                    start_wall = s_wall
                    dur = int(round(dur_f if end_basis == "gpx" or e_ep is None else e_ep - s_ep))
                    end_wall = s_wall + timedelta(seconds=dur)
                    st["거리 출처 health(건강 앱)"] += 1
                if e_ep is not None and abs((e_ep - s_ep) - dur) > 60:
                    st["기존 방식(종료−시작)과 경과 시간이 60초 넘게 다른 기록"] += 1
                cand = KM_LO <= dist_raw <= KM_HI
                if src_d == "gpx" and cand != health_cand:
                    st["5km 판정이 바뀐 기록: 후보가 됨(건강 앱 거리 기준 아님 → GPX 거리 기준 5.0~5.5km)" if cand else "5km 판정이 바뀐 기록: 후보에서 빠짐(건강 앱 거리 기준 5.0~5.5km → GPX 거리 기준 아님)"] += 1
                if pts and cand:
                    t5 = t5_from_points(ts, lat, lon)
                    if t5 is None:
                        st["t5 비움: 경로 거리 5km 미달"] += 1
                    else:
                        st["t5 계산됨"] += 1
                elif pts is None and cand and not w["route"]:
                    st["t5 비움: 5km 후보인데 경로 없음"] += 1
                if not cand:
                    st["t5 비움: 거리가 5.0~5.5km 아님"] += 1
                if pts:
                    del pts, ts, lat, lon
                # 거리 차이 표시(docs/followup_1117_spec.md C): 차이 % = (GPS 재계산 − 건강 앱) ÷ 건강 앱, flag = 5km 적격 판정이 두 거리에서 다름(임계값 없음)
                if gps_km is not None and health_km:
                    diff_pct, flag = round((gps_km - health_km) / health_km * 100.0, 1), int((KM_LO <= gps_km <= KM_HI) != health_cand)
                else:
                    diff_pct, flag = "", ""
                src = "애플워치" if ("Watch" in w["src"] or "워치" in w["src"]) else "기타"
                row = [start_wall.strftime("%Y-%m-%dT%H:%M:%S"), end_wall.strftime("%Y-%m-%dT%H:%M:%S"), dist, dur,
                       "" if w["hr"] is None else round(w["hr"], 1), "" if t5 is None else round(t5, 3), "" if stop is None else round(stop, 1), src,
                       src_d, "" if health_km is None else round(health_km, 3), 1 if loc else 0, diff_pct, flag]
                recs.append({"id": len(recs), "start": (start_wall - datetime(1970, 1, 1)).total_seconds(), "duration": dur,
                             "lat": loc[0] if loc else None, "lon": loc[1] if loc else None, "n_points": n_pts, "row": row})
                st["CSV에 쓴 달리기"] += 1
    recs, st = dedup_records(recs, st, dedup)
    rows = [r["row"] for r in recs]
    rows.sort(key=lambda r: r[0])
    st["거리 차이 표시(dist_flag=1: 5km 적격 판정이 건강 앱 거리와 GPS 거리에서 다름)"] = sum(1 for r in rows if r[-1] == 1)
    return rows, st


def dedup_records(recs, st, how="common"):
    """같은 운동이 겹쳐 기록된 것을 공통 함수(연구 16번 규칙)로 하나로 센다. how: 'common'(위치 있으면 위치까지) | 'time_only'(시각만) | 'none'."""
    if how == "none" or len(recs) < 2:
        return recs, st
    items = recs if how == "common" else [dict(r, lat=None, lon=None) for r in recs]
    kept, groups, n_time_only = pc.dedup(items)
    keep_ids = {k["id"] for k in kept}
    st["시간이 겹쳐 하나로 처리한 기록 묶음"] = len(groups)
    st["그 묶음에 든 기록"] = sum(len(g) for g in groups)
    st["위치 없이 시각만으로 판정한 쌍"] = n_time_only
    st["위치(시작 좌표)까지 보고 판정을 마친 기록"] = sum(1 for r in recs if r["lat"] is not None and r["id"] in keep_ids)
    st["CSV에 쓴 달리기"] = len(keep_ids)
    return [r for r in recs if r["id"] in keep_ids], st


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_export_date(zip_path):
    """XML 앞부분(1MB)의 <ExportDate value="..."/>를 읽어 ISO 형태 문자열로. 없으면 None(추측하지 않음)."""
    with zipfile.ZipFile(zip_path) as zf:
        main, _gpx = find_members(zf)
        with zf.open(main) as f:
            head = f.read(1 << 20).decode("utf-8", "ignore")
    m = re.search(r'<ExportDate\s+value="([^"]+)"', head)
    if not m:
        return None
    parts = m.group(1).split()
    return "%sT%s%s" % tuple(parts) if len(parts) == 3 else "_".join(parts)


def archive_raw(zip_path, raw_dir, export_date, today=None):
    """원본 ZIP을 <YYYYMMDD>_<sha256 앞 8자리>.zip으로 보관한다. 절대 덮어쓰지 않는다. 반환 (보관 경로, sha256, 상태, 날짜 출처).
    상태: 'copied'(새로 복사) | 'already'(같은 이름·같은 내용이 이미 있어 복사하지 않음). 같은 이름에 내용이 다르면 RuntimeError."""
    sha = sha256_file(zip_path)
    if export_date:
        ymd, src = export_date[:10].replace("-", ""), "ExportDate"
    else:
        ymd, src = (today or datetime.now(timezone.utc)).strftime("%Y%m%d"), "복사한 날(UTC; ExportDate 없음)"
    dest = Path(raw_dir) / ("%s_%s.zip" % (ymd, sha[:8]))
    if dest.exists():
        if sha256_file(dest) != sha:
            raise RuntimeError("보관 폴더에 같은 이름의 다른 파일이 있어 중단합니다(덮어쓰지 않음): %s" % dest.name)
        return dest, sha, "already", src
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(zip_path, dest)
    if sha256_file(dest) != sha:
        dest.unlink()
        raise RuntimeError("복사본의 sha256이 원본과 달라 보관하지 않았습니다.")
    return dest, sha, "copied", src


def importer_version():
    """(import 실행 시점 코드 커밋, demo/ 미커밋 변경 유무). git이 없거나 실패하면 ('unknown', None)."""
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=20, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "demo"], cwd=REPO, capture_output=True, text=True, timeout=20, check=True).stdout.strip())
        return h, dirty
    except Exception:
        return "unknown", None


def meta_line(raw_sha, raw_file, export_date, commit, dirty):
    """CSV 첫 줄 주석(버전 표식). coach_demo.read_csv_meta가 읽는다."""
    return "# raw_zip_sha256=%s raw_zip_file=%s export_date=%s importer_commit=%s importer_dirty=%s" % (
        raw_sha, raw_file, export_date or "미확인", commit, "unknown" if dirty is None else str(dirty).lower())


def main(argv=None):
    ap = argparse.ArgumentParser(description="애플 건강 내보내기 ZIP에서 시연용 CSV 만들기")
    ap.add_argument("--zip", required=True, help="애플 건강 내보내기 ZIP 경로")
    ap.add_argument("--out", required=True, help="출력 CSV 경로(저장소 밖)")
    ap.add_argument("--raw-dir", default=None, help="원본 ZIP 보관 폴더(저장소 밖; 기본 = --out 폴더 안 raw/). 같은 이름은 덮어쓰지 않는다")
    a = ap.parse_args(argv)
    if inside_repo(a.out):
        print("경고: --out이 저장소 폴더 안입니다. 개인 건강 데이터가 커밋될 수 있어 중단합니다. 저장소 밖 경로(예: <저장소 밖 폴더>/my_runs/runs.mine.csv)를 지정하세요.")
        return 2
    if not Path(a.zip).is_file():
        print("오류: ZIP 파일을 찾을 수 없습니다: %s" % a.zip)
        return 2
    raw_dir = Path(a.raw_dir) if a.raw_dir else Path(a.out).resolve().parent / "raw"
    if inside_repo(raw_dir):
        print("경고: 원본 보관 폴더가 저장소 폴더 안입니다. 개인 건강 데이터가 커밋될 수 있어 중단합니다. 저장소 밖 폴더를 지정하세요.")
        return 2
    try:
        export_date = read_export_date(a.zip)
        raw_path, raw_sha, raw_state, date_src = archive_raw(a.zip, raw_dir, export_date)
    except (RuntimeError, zipfile.BadZipFile, OSError) as e:
        print("오류: 원본 ZIP을 보관하지 못했습니다(%s). 해결: 보관 폴더의 권한·같은 이름 파일을 확인하세요." % (e if isinstance(e, RuntimeError) else type(e).__name__))
        return 2
    commit, dirty = importer_version()
    rows, st = build_rows(a.zip)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        f.write(meta_line(raw_sha, raw_path.name, export_date, commit, dirty) + "\n")
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    print("저장: %s (%d행)" % (a.out, len(rows)))
    print("원본 ZIP 보관: %s(%s; sha256 %s…; 내보내기 날짜 %s, 파일 이름의 날짜 출처 %s)" % (raw_path.name, "새로 복사" if raw_state == "copied" else "이미 보관됨, 복사하지 않음", raw_sha[:12], export_date or "미확인", date_src))
    print("CSV 첫 줄에 버전 표식(원본 sha256·내보내기 날짜·import 코드 커밋)을 적었습니다.")
    for k, v in st.items():
        print("  %s: %d" % (k, v))
    print("참고: 시각은 현지 벽시계 그대로(시간대 표기 없음)이므로 --asof도 같은 벽시계로 지정하세요. 좌표는 저장·출력하지 않았습니다.")
    return 0


if __name__ == "__main__":
    for _st in (sys.stdout, sys.stderr):
        if hasattr(_st, "reconfigure"):
            _st.reconfigure(encoding="utf-8")
    sys.exit(main())
