# -*- coding: utf-8 -*-
"""
연구 파이프라인(16_duplicate_dedup.py)과 시연(demo/import_apple_health.py, demo/coach_demo.py)이 함께 쓰는 중복 기록 판정. 표준 라이브러리만 쓴다.
사양: docs/preprocess_parity_spec.md.

연구 규칙(16_duplicate_dedup.py에서 옮김): 같은 사용자 안에서
  (a) 시작 시각 차이 <= 60초, (b) 시작 좌표 거리 <= 50m, (c) 시간 구간 [start, start + duration]이 겹침(max(start) < min(end))
을 모두 만족하는 쌍은 중복이다. 연쇄로 이어진 쌍은 한 묶음(union-find)이고, 묶음에서 남기는 기록은
  GPS 점 개수 많은 쪽 -> duration 긴 쪽 -> id 작은 쪽.
위치가 없는 기록 규칙(시연에서만 생김; 연구 데이터에는 위치 없는 세션이 0개): 한쪽이라도 시작 위치가 없으면 (b)를 건너뛰고 (a)와 (c)만으로 판정하며,
그렇게 판정한 쌍은 `time_only`로 표시한다.

항목(dict): id, start(초), duration(초), lat, lon(없으면 None), n_points(없으면 0).
"""
import math

EARTH_RADIUS_KM = 6371.0088
NEAR_SIMULTANEOUS_START_SEC = 60
NEAR_SAME_LOCATION_M = 50


def haversine_km(lat1, lon1, lat2, lon2):
    lat1_r, lon1_r, lat2_r, lon2_r = map(math.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def _has_loc(x):
    return x.get("lat") is not None and x.get("lon") is not None and not (isinstance(x["lat"], float) and math.isnan(x["lat"])) \
        and not (isinstance(x["lon"], float) and math.isnan(x["lon"]))


def is_duplicate_pair(a, b):
    """두 기록이 중복이면 (True, time_only, 시작 좌표 거리(m) 또는 None), 아니면 (False, False, None). 시작 시각 차이 조건은 호출한 쪽이 start 정렬로 먼저 걸러도 되지만 여기서도 확인한다."""
    dt = abs(b["start"] - a["start"])
    if dt > NEAR_SIMULTANEOUS_START_SEC:
        return False, False, None
    dist_m = None
    time_only = not (_has_loc(a) and _has_loc(b))
    if not time_only:
        dist_m = haversine_km(a["lat"], a["lon"], b["lat"], b["lon"]) * 1000
        if dist_m > NEAR_SAME_LOCATION_M:
            return False, False, None
    a_end = a["start"] + a["duration"]
    b_end = b["start"] + b["duration"]
    if not max(a["start"], b["start"]) < min(a_end, b_end):
        return False, False, None
    return True, time_only, dist_m


def find_duplicate_pairs(items):
    """한 사용자의 기록 목록에서 중복 쌍을 찾는다(16번과 같은 탐색: start 정렬 뒤 60초 안쪽만 비교). 반환 [(i, j, dt, dist_m, time_only)] (i, j는 items의 위치)."""
    order = sorted(range(len(items)), key=lambda i: (items[i]["start"], str(items[i]["id"])))
    edges = []
    for p, i in enumerate(order):
        for j in order[p + 1:]:
            dt = items[j]["start"] - items[i]["start"]
            if dt > NEAR_SIMULTANEOUS_START_SEC:
                break
            ok, time_only, dist_m = is_duplicate_pair(items[i], items[j])
            if ok:
                edges.append((i, j, dt, dist_m, time_only))
    return edges


class UnionFind:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, x):
        while self.parent[x] != x:
            x = self.parent[x]
        return x

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[rx] = ry


def pick_kept(members):
    """묶음(항목 목록)에서 남길 기록 한 개: 점 개수 많은 쪽 -> duration 긴 쪽 -> id 작은 쪽."""
    return sorted(members, key=lambda x: (-(x.get("n_points") or 0), -x["duration"], x["id"]))[0]


def dedup(items, skip=None):
    """한 사용자의 기록 목록을 중복 제거한다. skip(a, b)가 True인 쌍은 판정에서 뺀다(이미 위치까지 보고 별개로 판정한 쌍; 시연 CSV의 has_loc용).
    반환 (남긴 항목 목록(입력 순서), 묶음 목록(2개 이상인 것만, 항목 리스트), 시각만으로 판정한 쌍 수)."""
    edges = find_duplicate_pairs(items)
    if skip is not None:
        edges = [e for e in edges if not skip(items[e[0]], items[e[1]])]
    if not edges:
        return list(items), [], 0
    involved = set()
    for i, j, _dt, _d, _t in edges:
        involved.add(i)
        involved.add(j)
    uf = UnionFind(involved)
    for i, j, _dt, _d, _t in edges:
        uf.union(i, j)
    clusters = {}
    for x in involved:
        clusters.setdefault(uf.find(x), []).append(x)
    removed = set()
    groups = []
    for members in clusters.values():
        objs = [items[m] for m in members]
        kept = pick_kept(objs)
        groups.append(objs)
        for m in members:
            if items[m] is not kept:
                removed.add(m)
    kept_items = [x for i, x in enumerate(items) if i not in removed]
    return kept_items, groups, sum(1 for e in edges if e[4])
