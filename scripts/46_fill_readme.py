# -*- coding: utf-8 -*-
"""README 맨 위(5km 과제·데모 절)를 결과 문서와 데모 실행 출력에서 읽은 값으로 채운다. 이전 과제 부록(<!-- OLD_README_BELOW --> 아래)은 그대로 둔다.
수치 출처: docs/final_results_5km.md((c) 표, 평가 대상·사용자 수), docs/demo_interval_check.md(보정 범위의 test 포함률), docs/demo_performance.md(성능), demo/coach_demo.py 실행 출력.
사용: python scripts/46_fill_readme.py          # README.md 갱신
      python scripts/46_fill_readme.py --check  # 쓰지 않고 현재 README와 같은지만 확인(다르면 종료 코드 1)
저장소 루트의 README.md만 읽고 쓴다. 같은 입력이면 항상 같은 결과(멱등)."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rd = ROOT / "README.md"
n_tests = len(re.findall(r"^def test_", (ROOT / "demo" / "test_coach_demo.py").read_text(encoding="utf-8"), re.M))
n_tests_imp = len(re.findall(r"^def test_", (ROOT / "demo" / "test_import_apple_health.py").read_text(encoding="utf-8"), re.M))   # README 테스트 개수는 test_ 함수 수에서 읽는다
old = rd.read_text(encoding="utf-8")
MARK = "<!-- OLD_README_BELOW -->"
if MARK in old:
    old = old[old.index(MARK) + len(MARK):].lstrip("\n")
    while old.startswith("# 부록:"):     # 아래에서 다시 붙이는 부록 제목은 한 번만 남긴다(멱등)
        old = old.split("\n", 1)[1].lstrip("\n")
else:
    # 기존 README 제목 단계를 한 단계씩 낮춘다(코드 펜스 안의 # 주석은 건드리지 않음)
    out, fence = [], False
    for line in old.splitlines():
        if line.startswith("```"):
            fence = not fence
        if not fence and line.startswith("#"):
            line = "#" + line
        out.append(line)
    old = "\n".join(out) + "\n"


def txt(p):
    return (ROOT / p).read_text(encoding="utf-8")


# ---- 주 결론 수치 (final_results_5km.md (c) 표)
fin = txt("docs/final_results_5km.md")
diffs = {}
for name, a, b in [("cold", "## A.", "## B."), ("pers", "## B.", None)]:
    sec = fin[fin.index(a): fin.index(b) if b else len(fin)]
    sec = sec[sec.index("### (c)"): sec.index("### (d)")]
    for line in sec.splitlines():
        m = re.match(r"\| (Ridge|GBM|MLP) \| ([+-][\d.]+) \[([-\d.]+), ([-\d.]+)\] \|", line)
        if m:
            diffs[(name, m.group(1))] = (float(m.group(2)), float(m.group(4)), float(m.group(3)))
assert len(diffs) == 6
lo_d, hi_d = min(v[0] for v in diffs.values()), max(v[0] for v in diffs.values())
cold_lo, cold_hi = min(v[0] for k, v in diffs.items() if k[0] == "cold"), max(v[0] for k, v in diffs.items() if k[0] == "cold")
assert all(v[1] >= 0 for v in diffs.values())
assert sorted(k for k, v in diffs.items() if v[2] > 0) == [("pers", "MLP")]      # CI 하한이 0보다 큰 비교는 personalized MLP뿐(문구의 근거)      # CI 상한이 모두 0 이상 = 통계적 통과 0/6
n_cold = re.search(r"평가 기준 시점 (\d+)개, 사용자 (\d+)명", fin)
n_pers = re.search(r"평가 기준 시점 (\d+)개, 사용자 (\d+)명", fin[fin.index("## B."):])

# ---- 데모 출력
ex = [("ex1_steady", "① 꾸준히 달린 사람", None), ("ex2_slower_last", "② 직전 기록이 평소보다 느렸던 사람", None), ("ex3_no_5km", "③ 자격 미달(5km 기록 없음)", None),
      ("ex4_few_runs", "④ 자격 미달(달리기 2회, 5km 기록이 5.0~5.5km 범위 밖)", None),
      ("ex1_steady", "⑤ 목표 비교: 목표 20:00 → 명목 범위보다 빠름", "20:00"), ("ex1_steady", "⑥ 목표 비교: 목표 24:00 → 명목 범위 안", "24:00"),
      ("ex1_steady", "⑦ 목표 비교: 목표 30:00 → 명목 범위보다 느림", "30:00"),
      ("ex5_past1", "⑧ 조건별 안내: 과거 유효 5km 1개", None), ("ex6_past3", "⑨ 조건별 안내: 과거 유효 5km 2~4개", None),
      ("ex7_far_from_usual", "⑩ 조건별 안내: 직전 기록이 평소와 2분 넘게 차이", None), ("ex8_long_stop", "⑪ 조건별 안내: 직전 기록 세션 정지 300초 초과", None),
      ("ex10_multi", "⑫ 조건별 안내: 여러 층에 동시에 해당", None), ("ex9_no_note", "⑬ 조건별 안내 없음(과거 5km 5개, 평소와 차이 120초 이하, 정지 300초 이하)", None),
      ("ex11_trend_smaller_a", "⑭ 방향 문장 (다): 보정 항이 기본 변화량보다 작아 최종 예측이 직전보다 빠름", None), ("ex12_trend_larger_a", "⑮ 방향 문장 (라): 보정 항이 더 커서 최종 예측이 직전보다 느림(평소 쪽)", None),
      ("ex13_feedback_inside", "⑯ 뛴 다음의 피드백: 실제 기록이 명목 범위 안", "FB"), ("ex14_feedback_faster", "⑰ 뛴 다음의 피드백: 실제 기록이 명목 범위보다 빠름(t5 없는 5km 1개 건너뜀)", "FB")]
demo_blocks = []
for f, title, goal in ex:
    cmd = [sys.executable, "-I", "demo/coach_demo.py", f"demo/examples/{f}.csv", "--asof", "2025-03-03T00:00:00"] + (["--feedback"] if goal == "FB" else (["--goal", goal] if goal else []))
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
    out = r.stdout.strip()
    if goal == "FB":                            # 피드백 블록은 예측 출력(--feedback 없는 출력과 같음) 뒤에 이어지는 부분만 싣는다
        out = out[out.index("[뛴 다음의 피드백]"):]
    elif goal:                                  # 목표 비교는 ①의 예측 출력 뒤에 이어지는 부분만 싣는다
        out = out[out.index("[목표 비교]"):]
    demo_blocks.append((f, title, out, goal))

# ---- 포함률·성능
chk = txt("docs/demo_interval_check.md")
cov = re.findall(r"\| 보정\([^|]*\| (cold-start test) \| (\d+) \| (\d+) \| ([\d.]+)% \|", chk)   # 시연이 쓰는 보정 범위 행(cold-start만; personalized는 학습 자료와 겹쳐 독립 평가가 아님)
assert len(cov) == 1
ov = re.search(r"personalized 평가 행은 학습 자료와 겹쳐 독립 평가가 아니다\.\*\* (\d+)건 중 (\d+)건", chk)
assert ov, "분할 불일치 문구 없음"
perf = txt("docs/demo_performance.md")
prow = {}
for line in perf.splitlines():
    m = re.match(r"\| (.+?) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d,]+) \| ([\d,]+) \|", line)
    if m:
        prow[m.group(1)] = m.groups()[1:]
b2c = prow["B2 예측 계산만: 자격 판정·예측·기존 문구·숫자 검사(CSV 읽기·요약 화면 조립 제외)"]
b2s = prow["B2 + 요약 화면 조립까지(CSV 읽기 제외; 조건별 안내 JSON 읽기·요약 숫자 검사 포함)"]

L = []
A = L.append
A("# 5km 기록 변화 예측과 '정직한 기대치 코치'")
A("")
A("서강대학교 가상융합전문대학원 「AX 이론과 활용」 수업 프로젝트입니다(FitRec/Endomondo 러닝 기록 사용).")
A("")
A("**연구 질문**: 지난 4주 동안 몇 번, 얼마나 멀리, 얼마나 쉬면서 달렸는지로 다음 7일 안 5km 기록의 변화를 예측할 수 있는가(상관관계까지만 주장하며 인과가 아니다).")
A("")
A(f"**주 결론 (최종 평가 커밋 49c02f8, test 1회)**: 이번 cold-start 평가에서 B2 대비 개선을 확인하지 못했다(동등·무효 입증 아님). 지난 4주의 거리·횟수·공백 정보를 넣은 Ridge·GBM·MLP는 cold-start test(352개·{n_cold.group(2)}명)에서 '직전 기록이 평소보다 느리면 평소 쪽으로 돌아온다'는 평균 회귀 규칙(B2)와 비교했을 때 점추정은 3개 비교 모두 B2보다 컸고(모델 − B2 {cold_lo:+.1f}~{cold_hi:+.1f}초) CI 상한이 모두 0 이상이라 우열을 확정할 수 없다. 현재 자료로 B2보다 낫다는 뚜렷한 증거를 확인하지 못했다. 이 문구는 동등하거나 일반적으로 효과가 없다고 입증한 것이 아니다. personalized({n_pers.group(2)}명)는 모델 선택 자료와 겹친 개발·탐색 결과(442건 중 364건)이며 독립 성능 추정치가 아니라 우열·범위 신뢰성 결론에 쓰지 않는다.")
A("")
A("**평가 대상 수 구분**: 전체 평가 대상(5km 데이터셋) 2,072개·349명 = cold-start 학습 1,720개·278명 + cold-start test 352개·71명(`docs/dataset_counts_5km.md`). 결과 표의 cold-start 값은 **test 352개·71명**에 대한 것이고, 2,072개·349명은 학습 자료를 포함한 전체이며 평가 분모가 아니다(personalized는 별도 442개·250명, 독립 성능 추정치 아님).")
A("")
A("![사용자 평균 MAE와 95% CI](docs/figures/fig1_mae_ci.png)")
A("")
A("그림 1: 사용자 평균 MAE(초, 낮을수록 좋음)와 사용자 단위 cluster bootstrap 95% CI. 회색 = 기준치(B0 변화 없음, B1, B2 평균 회귀), 파랑 = 기본 입력 모델. 상세: [`docs/final_results_5km.md`](docs/final_results_5km.md).")
A("")
A("![공백 코호트](docs/figures/fig3_gap_cohort.png)")
A("")
A("그림 3: **사후 분석**. 연속한 두 5km 사이의 관측된 러닝 기록의 공백 구간별 기록 변화(둘째 − 첫째) 중앙값과 95% CI. 쌍 30개 미만 구간은 흐리게 표시(참고, 표본 부족). 상관만 보며 인과·처방이 아니다. 상세: [`docs/within_person_results_5km.md`](docs/within_person_results_5km.md). 그림 2(정답 분포)·4(민감도 요약)는 [`docs/figures/`](docs/figures/).")
A("")
A("![모델 − B2 평균 차이](docs/figures/fig5_baseline_diff.png)")
A("")
A("그림 5: 모델별 (모델 − B2) 사용자별 MAE 차이의 **평균(주 지표)**과 사용자 단위 bootstrap 95% CI(cold-start test 71명, personalized 250명). **personalized는 모델 선택 자료와 겹친 개발·탐색 결과(442건 중 364건) — 독립 성능 추정치 아님, 우열·범위 신뢰성 결론에 쓰지 않음(그림에서 회색)**. 0 기준선 = B2와 같음, CI가 0을 포함하면 우열 확정 불가(동등성 입증 아님), 빨강 = CI 하한 > 0. 값은 [`docs/baseline_comparison_table.md`](docs/baseline_comparison_table.md)(49c02f8 값과 일치 assert). 중앙값은 그리지 않았다.")
A("")
A("![조건별 포함률](docs/figures/fig6_coverage_by_condition.png)")
A("")
A("그림 6: 조건별 명목 80% 범위 포함률과 95% CI. train 폴드 밖(개발 결과) vs test cold-start(탐색 결과, 이미 열람), 막대 옆에 관측 수/사용자 수, 30건 미만은 흐리게 \"표본 부족\". 범위 폭은 모든 조건에서 480.0초로 같다. 조건별 안내 4개 층은 개발 결과를 보고 고른 것이며 새 자료로 확인되지 않았다. 값은 [`docs/interval_by_condition.md`](docs/interval_by_condition.md)(`b2_failure_5km.md`와 일치 assert).")
A("")
A("![표본 감소 사슬](docs/figures/fig7_sample_chain.png)")
A("")
A("그림 7: 표본 감소 사슬 4,362 → 2,127 → 2,077 → 2,072(감소 2,290 = 2,235 + 50 + 5)와 단계별 사유, ④ 변화를 과거 자격 쪽·미래 관측 쪽으로 나눈 값. 값은 [`docs/baseline_comparison_table.md`](docs/baseline_comparison_table.md) C절(`sample_reduction_5km.md`와 일치 assert). 그림 5~7 생성: `python scripts/61_report_figures_5km.py`(같은 입력이면 PNG가 바이트까지 같다).")
A("")
A("## 시연 프로토타입: 정직한 기대치 코치 (`demo/coach_demo.py`)")
A("")
A("위 결론에 따라 모델 대신 **평균 회귀 규칙(B2)만** 사용한다. 직전 28일 안 달리기 4회 이상과 유효 5km 기록 1회 이상이 있어야 예측하고, 부족하면 어떤 조건이 부족한지만 말한다. 예상 변화를 기본 변화량 a(LAD 절편, 평균이 아니라 '직전 기록이 평소와 같을 때'의 조건부 중앙값) 항과 평소 대비 보정 b×(직전 − 평소) 항으로 나눠 소수 1자리 초 값(합계만 정수 초)과 함께 보여주고, 명목 80% 범위는 train 사용자 단위 교차검증(GroupKFold) 폴드 밖 잔차의 10%·90% 분위수로 정했다(문구에 test 포함률을 탐색 결과로 함께 적고 개인에게 80%를 보장하지 않는다고 표시). 출력 문구 속 모든 숫자는 계산값과 일치하는지 자동 검사한다(불일치 시 오류). 표준 라이브러리만 쓴다.")
A("")
A("```bash")
A("python demo/coach_demo.py demo/examples/ex2_slower_last.csv --asof 2025-03-03T00:00:00")
A("python demo/coach_demo.py demo/examples/ex1_steady.csv --asof 2025-03-03T00:00:00 --goal 24:00   # 목표 비교(예측 범위와 목표를 비교)")
A(f"python demo/test_coach_demo.py          # 단위 테스트(pytest 없이 실행 가능, {n_tests}개)")
A(f"python demo/test_import_apple_health.py # 애플 건강 가져오기 테스트(합성 XML·GPX, numpy/pandas 필요, {n_tests_imp}개)")
A("python demo/test_preprocess_parity.py    # 연구·시연 전처리 일치 회귀 테스트(합성 Apple 내보내기, 중복 판정·5km 경계; 연구 자료가 있으면 연구 결과 보존 점검, 사양 docs/preprocess_parity_spec.md)")
A("python demo/test_model_preds_log.py    # 모델 예측 동시 저장(scripts/71) 테스트(합성 CSV·가상 시각, 입력 부족·결과 미관측·결과 관측·B2 줄 연결·추가만·변조 탐지; 사양 docs/followup_1122_spec.md)")
A("python demo/test_state_transitions.py    # 예측 기록 상태 전이 기능 검증(입력 부족·7일 미경과·결과 관측·미관측·정답 공유·원자료 버전 변경 재계산·저장된 기준 시점 변조 탐지·import 원본 ZIP 보관; 합성 데이터와 가상 시각, 예측 성능의 근거 아님, 사양 docs/raw_versioning_spec.md)")
A("python demo/make_examples.py            # 합성 예시 CSV 재생성(seed 고정)")
A("python demo/coach_demo.py demo/examples/ex13_feedback_inside.csv --asof 2025-03-03T00:00:00 --feedback   # 뛴 다음의 피드백(기준 시점 이후 7일 안 첫 5km와 예측 비교)")
A("python demo/coach_demo.py <CSV> --asof 2025-03-03T00:00:00 --log <저장소 밖 폴더>/predictions.mine.jsonl   # 예측 저장(JSON Lines 한 줄 추가)")
A("python demo/coach_demo.py --resolve <저장소 밖 폴더>/predictions.mine.jsonl --data <CSV>   # 저장된 예측과 실제 결과 연결 요약")
A("python demo/make_feedback_quantiles.py  # feedback_quantiles.json 재생성(로컬 data/ 필요; 다시 실행해 git diff가 비면 재생성 확인)")
A("python demo/coach_demo.py demo/examples/ex1_steady.csv --asof 2025-03-03T00:00:00 --detail   # 요약 화면 + 자세히 보기(기존 전체 출력)")
A("python demo/make_stratum_notes.py       # stratum_notes.json 재생성(docs/b2_failure_5km.md의 train 폴드 밖 행만 읽음)")
A("python demo/make_b2_params.py           # b2_params.json과 docs/demo_interval_check.md 재생성(로컬 data/ 필요)")
A("python demo/bench_demo.py               # docs/demo_performance.md 재생성")
A("```")
A("")
A("입력 CSV 열: `start_time, end_time, distance_km, duration_sec, avg_hr, t5_sec`(5km 세션만 t5_sec = 5.000km 도달 시간, 그 외 비움). 예시는 **직접 만든 합성 데이터**이며 실제 데이터와 무관하다(데이터 재배포 금지).")
A("")
for f, title, out, goal in demo_blocks:
    cmd_note = "`--feedback`, 기준 시점 2025-03-03, 예측 출력 뒤에 이어지는 피드백 블록" if goal == "FB" else (f"`--goal {goal}`, 위 ①의 예측 출력 뒤에 이어지는 부분" if goal else "기준 시점 2025-03-03")
    A(f"**{title}** (`demo/examples/{f}.csv`, {cmd_note})")
    A("")
    A("```text")
    A(out)
    A("```")
    A("")
A("- **입력·옵션 문제는 멈추지 않고 안내한다**: 파일 없음·비어 있음·열 없음, 날짜·시간 형식 오류, 미래 날짜(제외하고 안내), 같은 시각의 중복 기록(제외하고 안내), 자격 미달(무엇이 몇 개 부족한지), 5km 기록이 5.0~5.5km 범위 밖이거나 극단(T5 > 5,000초)이면 그 이전의 유효 기록을 쓰고 그 사실을 표시한다. 문제는 \"오류: 이유 / 해결: 방법\" 두 줄과 종료 코드 2로 알린다. 예측 시점에 관측 가능한 입력만 쓰고 미래 값으로 거르는 규칙은 없다.")
A("- **조건별 범위 안내**(사양 [`docs/demo_stratum_note_spec.md`](docs/demo_stratum_note_spec.md)): 사후 분석 [`docs/b2_failure_5km.md`](docs/b2_failure_5km.md)의 **train 폴드 밖** 결과에서 명목 80% 범위 포함률의 95% CI 상한이 80% 미만인 4개 층(과거 유효 5km 1개, 2~4개, 직전 기록이 평소와 120초 넘게 차이, 직전 기록 세션 정지 300초 초과)에 해당하면 그 층의 포함률(교차검증 통계, test 숫자 아님)과 함께 \"범위를 더 넓게 보셔야 합니다\" 줄을 해당하는 대로 모두 보여 준다. **범위의 위치와 폭은 바꾸지 않는다**(B2 식·파라미터 불변). 정지 시간은 선택 CSV 열 `stop_sec`(초, 세션 안 속도 1km/h 미만 구간의 시간 합)에서 읽고, 열이 없으면 \"정지 시간 정보가 없어 이 조건은 확인하지 않았습니다\"를 표시한다. 여러 층 중 우연히 걸린 것이 있을 수 있고 상관이며 원인이 아니다.")
A("- **애플워치 기록으로 해 보기**(내 건강 데이터는 저장소 밖에만 둔다; `my_runs/`·`*.mine.csv`·`apple_health_export/`·`*.zip`은 `.gitignore`에 있음):")
A("  1. 아이폰 건강 앱 > 프로필 > '모든 건강 데이터 내보내기'로 만든 ZIP을 저장소 밖 폴더(예: `<저장소 밖 폴더>/my_runs/`)에 둔다.")
A("  2. `python demo/import_apple_health.py --zip <저장소 밖 폴더>/my_runs/내보내기.zip --out <저장소 밖 폴더>/my_runs/runs.mine.csv` (경로가 있는 애플워치 기록만 `t5_sec`·`stop_sec`가 채워지고, 끝에 이유별 개수를 요약한다. `--out`이 저장소 안이면 멈춘다.)")
A("  3. `python demo/coach_demo.py <저장소 밖 폴더>/my_runs/runs.mine.csv --asof 2025-10-20T00:00:00` (+ 선택 `--goal 24:00`)")
A("  - 시각은 +0900 표기를 바꾸지 않고 현지 벽시계 그대로(시간대 표기 없이) 적으므로 `--asof`도 한국 시각으로 지정한다. `avg_hr`는 선택 열이고 예측에 쓰지 않는다. 좌표는 어디에도 저장·출력하지 않는다. t5는 연구 파이프라인 함수(`38_build_5km_dataset.compute_t5`)를 그대로 불러 쓰므로 numpy/pandas가 필요하다. 판정 기준은 연구 데이터와 맞춘다([`docs/import_alignment_spec.md`](docs/import_alignment_spec.md)): 경로(GPX)가 있는 기록은 시작·종료 시각과 경과 시간을 GPX 점 시각으로, 거리를 GPX haversine 재계산(건강 앱 거리는 `distance_km_health`, 출처는 `distance_src`)으로 정하고 5.0~5.5km 판정도 그 거리 기준이다. 경로가 없으면 종료 시각 = 시작 + Workout `duration` 속성, 거리 = 건강 앱 거리다.")
A("- **`--feedback`**(사양 [`docs/demo_feedback_spec.md`](docs/demo_feedback_spec.md)): 기준 시점(`--asof`) 이후 7일 안에 시작한 5.0~5.5km 달리기 중 `t5_sec`가 있는 가장 이른 기록(극단도 제외하지 않음)을 예측과 비교해 실제 기록, 차이(실제 − 예측, 초), 명목 범위 대비 위치(범위보다 빠름 / 범위 안 / 범위보다 느림), 학습 자료에서 그만큼 이상 빨랐거나 느렸던 경우의 비율을 보여 준다. 비율은 범위 보정과 같은 train 폴드 밖 B2 잔차의 1%~99% 분위수 표([`demo/feedback_quantiles.json`](demo/feedback_quantiles.json), 집계값만 있음)를 선형 보간한 값이며 test 자료는 쓰지 않는다. 비교할 기록이 없거나 7일이 아직 지나지 않았으면 그렇게 알려 준다. 범위 안·밖은 실력 변화의 증거가 아니고 1회 관측이며 예측 성능의 근거가 아니다(고정 문장으로 항상 표시). 처방·원인 설명·실력 변화 판정·달성 확률은 하지 않는다. `--feedback`이 없으면 출력은 기존과 같다.")
A("- **요약 화면 + 자세히 보기**(사양 [`docs/demo_screen_spec.md`](docs/demo_screen_spec.md)): 기본 출력은 10줄 안팎의 요약 화면이다 — `[결과]`(예상 기록·명목 80% 범위·조건부 예측 문구·실측 포함률·개인 보장 아님), `[상태]`(`[입력 부족]`/`[조건별 검증 부족: 개발 결과 기준 경고]`/`[결과 미관측]` 또는 특이 조건 없음), `[안내]`(조건별 안내를 포함률·관측 수·사용자 수와 함께 한 줄씩), `[근거]`(평소·직전·예상 변화), `[주의]`(원인 분석·훈련 처방이 아님). `--goal`·`--feedback` 블록도 머리표 + 핵심 2~3줄이다. `--detail`은 요약 뒤에 기존 전체 출력(두 항의 방향 문장, 통계적 현상 문구, 근거 문서, 폭 불변 안내 등)을 **그대로** 붙인다. 계산식·범위·안내 규칙·상태 판정은 바뀌지 않았다.")
A("- **모델 예측 동시 저장**(사양 [`docs/followup_1122_spec.md`](docs/followup_1122_spec.md) 1절, `scripts/71_model_preds_log.py`, 연구 `data/` 필요): 동결 설정(freeze-5km-v1) 기본 입력 11개 Ridge·GBM·MLP를 cold-start 학습 1,720개로 다시 적합하고 test 352개 예측이 저장된 final_preds와 최대 차이 0인지 확인한 뒤(0이 아니면 중단), 개인 CSV + `--asof`의 입력 11개를 평가 파이프라인 `build_dataset`으로 계산해 B2 로그와 같은 필드의 별도 로그에 추가만 한다. 입력이 없으면 결측 대체 없이 \"입력 부족(사유)\"로 기록하고 예측 범위는 만들지 않는다. 결과 연결은 `coach_demo.find_actual`을 수정 없이 재사용한다. 한 사람의 시연 사례이며 성능 근거가 아니다.")
A("- **거리 차이 표시**(사양 [`docs/followup_1117_spec.md`](docs/followup_1117_spec.md) C, 결과 [`docs/distance_diff_display_results.md`](docs/distance_diff_display_results.md)): import CSV에 `dist_diff_pct`(= (GPS 재계산 − 건강 앱) ÷ 건강 앱, 분모는 건강 앱 거리)와 `dist_flag`(5km 적격 판정 5.0~5.5km이 두 거리에서 서로 다르면 1, 숫자 임계값 없음)를 덧붙인다. 표시용이며 예측·제외에 쓰지 않고, `--resolve`는 연결된 정답 기록이 표시 대상이면 \"[거리 차이 표시]\"를 붙이되 결과에 그대로 포함한다. 제외는 측정 품질 기준(경로 누락으로 t5 계산 불가 등)만 쓰고 차이 크기만으로 제외하지 않는다. `scripts/69_quality_compare.py`(표시 기록 점검·전체 포함 vs 품질 조건 적용)와 `scripts/70_route_update_check.py`(둘 이상의 ZIP에서 상위 2건 경로 갱신 후보 확인)는 저장소 밖 개인 파일을 인자로 받는다.")
A("- **화면 상태 표시**(사양 [`docs/prospective_log_spec.md`](docs/prospective_log_spec.md) 3절): 예측 첫 줄 바로 아래에 \"다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측입니다(명목 80% 범위)\"와 실측 포함률(cold-start test, 탐색 결과)을 붙인다. 상태는 셋으로 구분한다: **[입력 부족]**(자격 미달로 예측 없음), **[조건별 검증 부족: 개발 결과 기준 경고]**(조건별 안내가 뜰 때, train 폴드 밖 개발 결과 기준이며 새 자료로 확인되지 않았음), **[결과 미관측]**(`--feedback`에서 7일이 지났는데 적격 기록이 없을 때).")
A("- **`--log`·`--resolve`**(사양 [`docs/prospective_log_spec.md`](docs/prospective_log_spec.md)): `--log <파일>`은 실행할 때마다 한 줄(JSON Lines: 저장 시각, asof, 입력 CSV·`b2_params.json`·`stratum_notes.json`의 sha256, 코드 커밋, 상태, 점예측·명목 범위, 뜬 안내 종류, 전향/후향 점검)을 추가한다. 좌표와 개별 기록 값은 저장하지 않고, 저장소 안 경로는 거부한다. `--resolve <파일> --data <CSV>`는 저장된 예측마다 [asof, asof+7일)의 첫 적격 5km를 피드백과 같은 규칙으로 연결해 결과 관측(범위 안/빠름/느림)·결과 미관측·7일 미경과·입력 부족으로 센다. 결과 미관측은 실패나 적중으로 세지 않고, 같은 미래 세션을 공유한 예측은 표시하며 독립 결과 수를 따로 센다. 1인 기록은 입력 연결·계산·표시 확인 사례이며 일반화 성능의 근거가 아니다. **원자료 버전 고정**(사양 [`docs/raw_versioning_spec.md`](docs/raw_versioning_spec.md)): import는 원본 ZIP을 `<YYYYMMDD>_<sha256 앞 8자리>.zip`으로 보관 폴더(기본 `--out` 폴더 안 `raw/`)에 덮어쓰지 않고 복사하고 CSV 첫 줄에 버전 표식(원본 sha256·내보내기 날짜·import 코드 커밋)을 적는다. `--log` 줄에는 원본 ZIP sha256·내보내기 날짜·CSV sha256·실제 생성 시각·관찰 종료 시각(asof+7일)·줄 해시가 추가되고, 입력이나 원본 버전이 바뀐 재계산은 이전 줄을 가리키는 새 줄로만 추가한다(이전 줄 보존, `--resolve` 집계에서만 제외). `--resolve` 요약은 [기능 검증]과 [예측 성능(실제 관측 사례)]을 다른 절로 나누고 성능 절에 전체 예측 수·관측 수·관측 비율·관측 사례 기준 포함률을 함께 적는다.")
A("- **`--goal mm:ss`**: 목표(10:00~83:20)를 명목 범위와 비교해 \"명목 범위보다 빠름 / 명목 범위 안 / 명목 범위보다 느림\" 중 하나와 예측−목표 차이(초)를 보여 준다. 범위 안·밖은 달성 확률이나 달성 가능 여부를 뜻하지 않으며 훈련 처방을 제공하지 않는다. 목표를 넣지 않으면 출력은 기존과 같다.")
A(f"- **명목 80% 범위 점검(탐색 결과)**(범위 규칙은 train 폴드 밖 잔차로만 정했고 test 결과로 바꾸지 않음, [`docs/interval_calibration_5km.md`](docs/interval_calibration_5km.md), [`docs/demo_interval_check.md`](docs/demo_interval_check.md)): test 포함률 cold-start {cov[0][3]}%({cov[0][1]}개). personalized 포함률은 학습 자료와 겹쳐 독립 평가가 아니므로(전체 {ov.group(1)}건 중 {ov.group(2)}건 중복, [`docs/interval_by_condition.md`](docs/interval_by_condition.md) 4절) 주 결과로 쓰지 않는다. cold-start 점추정은 명목 80%보다 낮고(사용자 단위 95% CI와 기존 범위 비교는 보정 문서), 개인에게 80%를 보장하지 않으며 원인은 미확인이다.")
A(f"- **성능(PC CPU 한 대, 모바일 아님)**: B2 예측 계산만(CSV 읽기·요약 화면 조립 제외) 중앙값 {b2c[0]} ms(tracemalloc 최대 {b2c[3]}바이트), 요약 화면 조립까지(CSV 읽기 제외) 중앙값 {b2s[0]} ms(tracemalloc 최대 {b2s[3]}바이트), 파라미터 파일 {b2c[4]}바이트. GBM·MLP 비교와 환경은 [`docs/demo_performance.md`](docs/demo_performance.md).")
A("- 이 데모는 원인 분석이나 훈련 처방이 아니며, 모델 정확도의 이점을 주장하지 않는다(현재 자료로 모델과 B2의 우열을 확정할 수 없어 가장 단순한 규칙을 택했다).")
A("")
A("## 실행 방법")
A("")
A("```bash")
A("pip install -r requirements.txt        # numpy, pandas, scipy, torch(CPU), matplotlib (Python 3.14.7에서 검증)")
A("# endomondoHR.json을 프로젝트 루트에 둔다(저장소에 포함되지 않음). 이후 단계는 data/ 파생 캐시가 필요하다.")
A("python 01_parse_run_sessions.py        # 러닝 세션 추출")
A("# 데이터 준비는 번호순이 아니라 아래 순서(01 → 03 → 08 → 16 → 17 → 02 → 04 → 06 → 10 → 18b → 18c → 24 → 21 → 23)이며 한 번에 실행할 수 있다. 다른 입력 파일은 필요 없다(분할 ID는 03, 이동 시간 열은 18c가 코드로 만든다). 입출력 표: docs/pipeline_order.md")
A("python run_all.py --prep               # 데이터 준비(원본 JSON에서 data/ 파생 파일 생성; 기존 파일을 덮어쓴다)")
A("python run_all.py --through42         # 기본 5단계 + 42의 선행(25, 30, 33~41) + 42까지 한 번에(42는 flag가 없을 때만 1회); 실행 순서만 보려면 --list를 덧붙인다")
A("python run_all.py --all                # 25~34(이전 과제), 35~41(5km 데이터 점검·train 내부 비교), 42(최종 평가: flag가 없을 때만 1회), 43·44(사후 분석·민감도), 45(그래프)")
A("python run_all.py --only 43,44,45     # 5km 사후 분석·민감도·그래프만")
A("```")
A("")
A("- `42_final_eval_5km.py`(test 1회 최종 평가)는 `run_all`의 단계이지만 `data/final_eval_done.flag`가 있으면 건너뛴다(결과 고정; 최종 평가는 한 번만 실행했고 결과는 [`docs/final_results_5km.md`](docs/final_results_5km.md)). 새 폴더에서는 flag가 없으므로 한 번 실행되고 이어서 43~45가 실행된다.")
A("- 소요 시간(재현 점검, Windows 11 PC 한 대, 새 폴더에서 처음부터): 데이터 준비 약 31분 + `run_all` 기본 약 111분(31번이 수정 전 오류로 약 90분 뒤 실패한 시간 포함) + 나머지 단계 등으로 **전체 약 3시간 31분**. 31번 수정 뒤 원본 저장소에서 31→32는 13.8분(31번 11.3분, 32번 2.5분)이었다. 자세한 내용은 [`docs/repro_check_5km.md`](docs/repro_check_5km.md), 순서와 의존 관계는 [`docs/pipeline_order.md`](docs/pipeline_order.md). 그래프 45번은 결과 문서와 로컬 예측값을 읽기만 한다.")
A("- 데이터 캐시 `data/`와 행별 예측값은 커밋하지 않는다.")
A("")
A("## 데이터 안내")
A("")
A("- **FitRec/Endomondo 데이터셋** (UCSD McAuley Lab), `endomondoHR.json`(raw). 링크: https://cseweb.ucsd.edu/~jmcauley/datasets/fitrec.html")
A("- 인용: Jianmo Ni, Larry Muhlstein, Julian McAuley, \"Modeling heart rate and activity data for personalized fitness recommendation\", The Web Conference (WWW), 2019.")
A("- **학술 용도 한정(academic use only), 재배포 금지.** 이 저장소에는 데이터 파일과 파생 사용자·세션 단위 표를 포함하지 않는다. 그래프·문서에는 집계 값만 있고, 데모 예시는 합성 데이터다. 사용하려면 출처에서 직접 내려받아야 한다.")
A("- 원본에는 날씨와 러닝 전 사용자가 입력한 계획 거리가 없다. `start_time`의 시각 기준(UTC 여부)은 판정 불가이며 기준 시점 격자의 가정으로만 쓴다.")
A("")
A("## 결과 문서와 커밋 순서")
A("")
A("저장소: https://github.com/yunseo1018/running-pace-coach. 아래 순서로 결과를 보기 전에 정의를 먼저 고정했다.")
A("")
A("| 순서 | 커밋 | 내용 | 문서 · 스크립트 |")
A("|---|---|---|---|")
A("| 1 | 3fad402 | 사전 선언 확정(타깃 T5, 기준치 B0/B1/B2, 통과 기준, 분할, 민감도 S1~S5 18항) | [`predeclaration_5km_final.md`](docs/predeclaration_5km_final.md), 초안 [`week4_predeclaration_5km.md`](docs/week4_predeclaration_5km.md) |")
A("| 2 | 337e6d9 | 5km 데이터셋 구축·개수·train 내부 기준치(test 정답 미계산) | [`dataset_counts_5km.md`](docs/dataset_counts_5km.md), [`baseline_results_train.md`](docs/baseline_results_train.md) · `38`, `39` |")
A("| 3 | 9fb0d8f | 사전 선언 보충 | [`predeclaration_5km_addendum.md`](docs/predeclaration_5km_addendum.md) |")
A("| 4 | 84670d6 | train 내부 모델 비교(Ridge/GBM/MLP, 하이퍼파라미터 선택) | [`model_cv_results_5km.md`](docs/model_cv_results_5km.md) · `40` |")
A("| 5 | f1857fb (태그 `freeze-5km-v1`) | **평가 동결**(방법·결론의 위계를 test 평가 전에 고정) | [`evaluation_freeze_5km.md`](docs/evaluation_freeze_5km.md) |")
A("| 6 | 70f10fe | 탐색적 E-MLP(train 내부, 주 결론에 쓰지 않음) | `41` |")
A("| 7 | **49c02f8** | **최종 평가**: cold-start test·personalized 각 1회 | [`final_results_5km.md`](docs/final_results_5km.md) · `42` |")
A("| 8 | 2e13216 | 결과 열람 기록 | [`results_viewed_log.md`](docs/results_viewed_log.md) |")
A("| 9 | 49b5f2b | 사후 분석·민감도 실행 사양 고정(분석 전) | [`posthoc_spec_5km.md`](docs/posthoc_spec_5km.md) |")
A("| 10 | 1174cec | **사후 분석**: 같은 사람 안 관계, 공백 코호트 | [`within_person_results_5km.md`](docs/within_person_results_5km.md) · `43` |")
A("| 11 | 106c0ce | **사전 지정 민감도** S1~S5(주 결론은 바뀌지 않음) | [`sensitivity_results_5km.md`](docs/sensitivity_results_5km.md) · `44` |")
A("| 12 | fd228c5 | 결과 그래프 4개 | [`docs/figures/`](docs/figures/) · `45` |")
A("| 13 | fa15c82 | 시연 프로토타입 | [`demo/`](demo/), [`demo_interval_check.md`](docs/demo_interval_check.md) |")
A("| 14 | b91bbd7 | 데모 성능 측정 | [`demo_performance.md`](docs/demo_performance.md) · `demo/bench_demo.py` |")
A("")
A("그 밖의 5km 과제 문서: [`week4_data_audit.md`](docs/week4_data_audit.md)(데이터 점검), [`week5_target_check.md`](docs/week5_target_check.md)(타깃 단위·포함/제외 단계). 이전 과제(다음 러닝 페이스 예측) 문서는 아래 부록과 [`docs/`](docs/)에 있다.")
A("")
A("## 외부 코드·라이브러리 출처")
A("")
A("- 이 저장소의 Ridge(`ridge_lib.py`), GBM(`gbt_lib.py`), haversine 거리, 5km 보간, 평가·bootstrap 코드는 직접 작성했다. 다른 저장소에서 복사·수정한 코드는 없다(저장소 안 검색으로 출처 표기가 없음을 확인).")
A("- 라이브러리: numpy, pandas, scipy(LAD는 `scipy.optimize.linprog`의 HiGHS), torch(MLP), matplotlib(그래프). 버전은 [`requirements.txt`](requirements.txt)와 [`docs/environment.md`](docs/environment.md). scikit-learn은 사용하지 않는다.")
A("- 데이터와 인용은 위 '데이터 안내'를 따른다.")
A("")
A("## 주요 한계 (5km 과제)")
A("")
A("- 비유의는 동등성의 증명이 아니다. 평가 대상은 cold-start test 352개, personalized 442개로 CI가 넓다.")
A("- 같은 사람 안 분석·공백 코호트는 사후 분석이며 상관만 보인다. 표본이 작은 공백 구간은 참고용이다.")
A("- `start_time`의 시각 기준은 미확인이고, T5는 경과 시간 기준이다. 휴식·신호 대기가 포함된다.")
A("- 명목 80% 범위의 포함률은 이미 열람한 test에서의 탐색 결과이며 '검증됐다'고 쓰지 않는다. 데모는 연구 결과의 시연일 뿐 코칭 효과 검증이 아니다. 실제 사용자 반응은 관찰하지 않았다.")
A("")
A("---")
A("")
A(MARK)
A("")
A("# 부록: 이전 과제 — 다음 러닝 페이스 예측과 목표 기반 코칭 (3주차까지)")
A("")
text = "\n".join(L) + "\n" + old
new = text.replace("\r\n", "\n").encode("utf-8")
cur = rd.read_bytes().replace(b"\r\n", b"\n")
if "--check" in sys.argv:
    print("README 일치" if cur == new else "README 불일치")
    sys.exit(0 if cur == new else 1)
rd.write_bytes(new)
print("README written", len(new), "bytes")
