# 5km 기록 변화 예측과 '정직한 기대치 코치'

서강대학교 가상융합전문대학원 「AX 이론과 활용」 수업 프로젝트입니다(FitRec/Endomondo 러닝 기록 사용).

**연구 질문**: 지난 4주 동안 몇 번, 얼마나 멀리, 얼마나 쉬면서 달렸는지로 다음 7일 안 5km 기록의 변화를 예측할 수 있는가(상관관계까지만 주장하며 인과가 아니다).

**주 결론 (최종 평가 커밋 49c02f8, test 1회)**: 이번 cold-start 평가에서 B2 대비 개선을 확인하지 못했다(동등·무효 입증 아님). 지난 4주의 거리·횟수·공백 정보를 넣은 Ridge·GBM·MLP는 cold-start test(352개·71명)에서 '직전 기록이 평소보다 느리면 평소 쪽으로 돌아온다'는 평균 회귀 규칙(B2)와 비교했을 때 점추정은 3개 비교 모두 B2보다 컸고(모델 − B2 +6.2~+9.4초) CI 상한이 모두 0 이상이라 우열을 확정할 수 없다. 현재 자료로 B2보다 낫다는 뚜렷한 증거를 확인하지 못했다. 이 문구는 동등하거나 일반적으로 효과가 없다고 입증한 것이 아니다. personalized(250명)는 모델 선택 자료와 겹친 개발·탐색 결과(442건 중 364건)이며 독립 성능 추정치가 아니라 우열·범위 신뢰성 결론에 쓰지 않는다.

**평가 대상 수 구분**: 전체 평가 대상(5km 데이터셋) 2,072개·349명 = cold-start 학습 1,720개·278명 + cold-start test 352개·71명(`docs/dataset_counts_5km.md`). 결과 표의 cold-start 값은 **test 352개·71명**에 대한 것이고, 2,072개·349명은 학습 자료를 포함한 전체이며 평가 분모가 아니다(personalized는 별도 442개·250명, 독립 성능 추정치 아님).

![사용자 평균 MAE와 95% CI](docs/figures/fig1_mae_ci.png)

그림 1: 사용자 평균 MAE(초, 낮을수록 좋음)와 사용자 단위 cluster bootstrap 95% CI. 회색 = 기준치(B0 변화 없음, B1, B2 평균 회귀), 파랑 = 기본 입력 모델. 상세: [`docs/final_results_5km.md`](docs/final_results_5km.md).

![공백 코호트](docs/figures/fig3_gap_cohort.png)

그림 3: **사후 분석**. 연속한 두 5km 사이의 관측된 러닝 기록의 공백 구간별 기록 변화(둘째 − 첫째) 중앙값과 95% CI. 쌍 30개 미만 구간은 흐리게 표시(참고, 표본 부족). 상관만 보며 인과·처방이 아니다. 상세: [`docs/within_person_results_5km.md`](docs/within_person_results_5km.md). 그림 2(정답 분포)·4(민감도 요약)는 [`docs/figures/`](docs/figures/).

![모델 − B2 평균 차이](docs/figures/fig5_baseline_diff.png)

그림 5: 모델별 (모델 − B2) 사용자별 MAE 차이의 **평균(주 지표)**과 사용자 단위 bootstrap 95% CI(cold-start test 71명, personalized 250명). **personalized는 모델 선택 자료와 겹친 개발·탐색 결과(442건 중 364건) — 독립 성능 추정치 아님, 우열·범위 신뢰성 결론에 쓰지 않음(그림에서 회색)**. 0 기준선 = B2와 같음, CI가 0을 포함하면 우열 확정 불가(동등성 입증 아님), 빨강 = CI 하한 > 0. 값은 [`docs/baseline_comparison_table.md`](docs/baseline_comparison_table.md)(49c02f8 값과 일치 assert). 중앙값은 그리지 않았다.

![조건별 포함률](docs/figures/fig6_coverage_by_condition.png)

그림 6: 조건별 명목 80% 범위 포함률과 95% CI. train 폴드 밖(개발 결과) vs test cold-start(탐색 결과, 이미 열람), 막대 옆에 관측 수/사용자 수, 30건 미만은 흐리게 "표본 부족". 범위 폭은 모든 조건에서 480.0초로 같다. 조건별 안내 4개 층은 개발 결과를 보고 고른 것이며 새 자료로 확인되지 않았다. 값은 [`docs/interval_by_condition.md`](docs/interval_by_condition.md)(`b2_failure_5km.md`와 일치 assert).

![표본 감소 사슬](docs/figures/fig7_sample_chain.png)

그림 7: 표본 감소 사슬 4,362 → 2,127 → 2,077 → 2,072(감소 2,290 = 2,235 + 50 + 5)와 단계별 사유, ④ 변화를 과거 자격 쪽·미래 관측 쪽으로 나눈 값. 값은 [`docs/baseline_comparison_table.md`](docs/baseline_comparison_table.md) C절(`sample_reduction_5km.md`와 일치 assert). 그림 5~7 생성: `python scripts/61_report_figures_5km.py`(같은 입력이면 PNG가 바이트까지 같다).

## 시연 프로토타입: 정직한 기대치 코치 (`demo/coach_demo.py`)

위 결론에 따라 모델 대신 **평균 회귀 규칙(B2)만** 사용한다. 직전 28일 안 달리기 4회 이상과 유효 5km 기록 1회 이상이 있어야 예측하고, 부족하면 어떤 조건이 부족한지만 말한다. 예상 변화를 기본 변화량 a(LAD 절편, 평균이 아니라 '직전 기록이 평소와 같을 때'의 조건부 중앙값) 항과 평소 대비 보정 b×(직전 − 평소) 항으로 나눠 소수 1자리 초 값(합계만 정수 초)과 함께 보여주고, 명목 80% 범위는 train 사용자 단위 교차검증(GroupKFold) 폴드 밖 잔차의 10%·90% 분위수로 정했다(문구에 test 포함률을 탐색 결과로 함께 적고 개인에게 80%를 보장하지 않는다고 표시). 출력 문구 속 모든 숫자는 계산값과 일치하는지 자동 검사한다(불일치 시 오류). 표준 라이브러리만 쓴다.

```bash
python demo/coach_demo.py demo/examples/ex2_slower_last.csv --asof 2025-03-03T00:00:00
python demo/coach_demo.py demo/examples/ex1_steady.csv --asof 2025-03-03T00:00:00 --goal 24:00   # 목표 비교(예측 범위와 목표를 비교)
python demo/test_coach_demo.py          # 단위 테스트(pytest 없이 실행 가능, 84개)
python demo/test_import_apple_health.py # 애플 건강 가져오기 테스트(합성 XML·GPX, numpy/pandas 필요, 11개)
python demo/test_preprocess_parity.py    # 연구·시연 전처리 일치 회귀 테스트(합성 Apple 내보내기, 중복 판정·5km 경계; 연구 자료가 있으면 연구 결과 보존 점검, 사양 docs/preprocess_parity_spec.md)
python demo/test_model_preds_log.py    # 모델 예측 동시 저장(scripts/71) 테스트(합성 CSV·가상 시각, 입력 부족·결과 미관측·결과 관측·B2 줄 연결·추가만·변조 탐지; 사양 docs/followup_1122_spec.md)
python demo/test_state_transitions.py    # 예측 기록 상태 전이 기능 검증(입력 부족·7일 미경과·결과 관측·미관측·정답 공유·원자료 버전 변경 재계산·저장된 기준 시점 변조 탐지·import 원본 ZIP 보관; 합성 데이터와 가상 시각, 예측 성능의 근거 아님, 사양 docs/raw_versioning_spec.md)
python demo/make_examples.py            # 합성 예시 CSV 재생성(seed 고정)
python demo/coach_demo.py demo/examples/ex13_feedback_inside.csv --asof 2025-03-03T00:00:00 --feedback   # 뛴 다음의 피드백(기준 시점 이후 7일 안 첫 5km와 예측 비교)
python demo/coach_demo.py <CSV> --asof 2025-03-03T00:00:00 --log <저장소 밖 폴더>/predictions.mine.jsonl   # 예측 저장(JSON Lines 한 줄 추가)
python demo/coach_demo.py --resolve <저장소 밖 폴더>/predictions.mine.jsonl --data <CSV>   # 저장된 예측과 실제 결과 연결 요약
python demo/make_feedback_quantiles.py  # feedback_quantiles.json 재생성(로컬 data/ 필요; 다시 실행해 git diff가 비면 재생성 확인)
python demo/coach_demo.py demo/examples/ex1_steady.csv --asof 2025-03-03T00:00:00 --detail   # 요약 화면 + 자세히 보기(기존 전체 출력)
python demo/make_stratum_notes.py       # stratum_notes.json 재생성(docs/b2_failure_5km.md의 train 폴드 밖 행만 읽음)
python demo/make_b2_params.py           # b2_params.json과 docs/demo_interval_check.md 재생성(로컬 data/ 필요)
python demo/bench_demo.py               # docs/demo_performance.md 재생성
```

입력 CSV 열: `start_time, end_time, distance_km, duration_sec, avg_hr, t5_sec`(5km 세션만 t5_sec = 5.000km 도달 시간, 그 외 비움). 예시는 **직접 만든 합성 데이터**이며 실제 데이터와 무관하다(데이터 재배포 금지).

**① 꾸준히 달린 사람** (`demo/examples/ex1_steady.csv`, 기준 시점 2025-03-03)

```text
[결과] 다음 7일 안 5km 예상 기록: 24:41(km당 4:56) / 명목 80% 범위 21:19(km당 4:16) ~ 29:19(km당 5:52)
       다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측입니다(명목 80% 범위)
       실측 포함률 75.3%(cold-start 평가 자료 352건·71명, 이미 열람한 탐색 결과), 개인에게 80%를 보장하지 않음
       이 시연은 학습에 없던 사용자에게 cold-start 규칙을 적용합니다. 개인화 성능은 독립 검증 전입니다.
[상태] [조건별 검증 부족: 개발 결과 기준 경고]
[안내] 과거 유효 5km가 2~4개뿐: 학습 자료 교차검증 포함률 73.1%(308건/209명, 개발 결과)
       정지 시간 정보가 없어 이 조건은 확인하지 않았습니다
[근거] 평소 24:56(km당 4:59), 직전 24:59(km당 5:00) → 예상 변화 약 −18초(기본 변화량 −15.3초 + 평소 대비 보정 −2.5초)
[주의] 원인 분석·훈련 처방이 아닙니다. --detail로 계산 과정과 근거 문서를 볼 수 있습니다.
```

**② 직전 기록이 평소보다 느렸던 사람** (`demo/examples/ex2_slower_last.csv`, 기준 시점 2025-03-03)

```text
[결과] 다음 7일 안 5km 예상 기록: 25:22(km당 5:04) / 명목 80% 범위 22:00(km당 4:24) ~ 30:00(km당 6:00)
       다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측입니다(명목 80% 범위)
       실측 포함률 75.3%(cold-start 평가 자료 352건·71명, 이미 열람한 탐색 결과), 개인에게 80%를 보장하지 않음
       이 시연은 학습에 없던 사용자에게 cold-start 규칙을 적용합니다. 개인화 성능은 독립 검증 전입니다.
[상태] [조건별 검증 부족: 개발 결과 기준 경고]
[안내] 과거 유효 5km가 2~4개뿐: 학습 자료 교차검증 포함률 73.1%(308건/209명, 개발 결과)
       직전 기록이 평소와 2분 넘게 차이: 학습 자료 교차검증 포함률 67.8%(556건/180명, 개발 결과)
       정지 시간 정보가 없어 이 조건은 확인하지 않았습니다
[근거] 평소 25:07(km당 5:01), 직전 27:30(km당 5:30) → 예상 변화 약 −128초(기본 변화량 −15.3초 + 평소 대비 보정 −112.5초)
[주의] 원인 분석·훈련 처방이 아닙니다. --detail로 계산 과정과 근거 문서를 볼 수 있습니다.
```

**③ 자격 미달(5km 기록 없음)** (`demo/examples/ex3_no_5km.csv`, 기준 시점 2025-03-03)

```text
[결과] 예측할 수 없습니다(자격 미달).
[상태] [입력 부족]
[안내] 부족한 조건: 직전 28일 안에 유효한 5km 기록이 없습니다(1회 이상 필요, 1회 부족).
[해결] 직전 28일 안의 달리기 기록(4회 이상)과 5.0~5.5km의 5km 기록 1회 이상(t5_sec 포함)을 CSV에 추가하거나 기록이 충분한 기준 시점(--asof)을 지정하면 예측할 수 있습니다.
[주의] 원인 분석·훈련 처방이 아닙니다. --detail로 계산 과정과 근거 문서를 볼 수 있습니다.
```

**④ 자격 미달(달리기 2회, 5km 기록이 5.0~5.5km 범위 밖)** (`demo/examples/ex4_few_runs.csv`, 기준 시점 2025-03-03)

```text
[결과] 예측할 수 없습니다(자격 미달).
[상태] [입력 부족]
[안내] 부족한 조건: 직전 28일 안에 끝난 달리기가 2회입니다(4회 이상 필요, 2회 부족).
       부족한 조건: 직전 28일 안에 유효한 5km 기록이 없습니다(1회 이상 필요, 1회 부족). 5km 기록 1개가 있으나 5.0~5.5km 범위 밖 1개라 제외했습니다.
[해결] 직전 28일 안의 달리기 기록(4회 이상)과 5.0~5.5km의 5km 기록 1회 이상(t5_sec 포함)을 CSV에 추가하거나 기록이 충분한 기준 시점(--asof)을 지정하면 예측할 수 있습니다.
[주의] 원인 분석·훈련 처방이 아닙니다. --detail로 계산 과정과 근거 문서를 볼 수 있습니다.
```

**⑤ 목표 비교: 목표 20:00 → 명목 범위보다 빠름** (`demo/examples/ex1_steady.csv`, `--goal 20:00`, 위 ①의 예측 출력 뒤에 이어지는 부분)

```text
[목표 비교] 목표 20:00(km당 4:00): 명목 범위보다 빠름
       예측값과 목표의 차이(예측 − 목표): +281초 (목표가 예측보다 281초 빠름)
       범위 안·밖은 달성 확률이나 달성 가능 여부를 뜻하지 않으며, 훈련 처방을 제공하지 않습니다.
```

**⑥ 목표 비교: 목표 24:00 → 명목 범위 안** (`demo/examples/ex1_steady.csv`, `--goal 24:00`, 위 ①의 예측 출력 뒤에 이어지는 부분)

```text
[목표 비교] 목표 24:00(km당 4:48): 명목 범위 안
       예측값과 목표의 차이(예측 − 목표): +41초 (목표가 예측보다 41초 빠름)
       범위 안·밖은 달성 확률이나 달성 가능 여부를 뜻하지 않으며, 훈련 처방을 제공하지 않습니다.
```

**⑦ 목표 비교: 목표 30:00 → 명목 범위보다 느림** (`demo/examples/ex1_steady.csv`, `--goal 30:00`, 위 ①의 예측 출력 뒤에 이어지는 부분)

```text
[목표 비교] 목표 30:00(km당 6:00): 명목 범위보다 느림
       예측값과 목표의 차이(예측 − 목표): −319초 (목표가 예측보다 319초 느림)
       범위 안·밖은 달성 확률이나 달성 가능 여부를 뜻하지 않으며, 훈련 처방을 제공하지 않습니다.
```

**⑧ 조건별 안내: 과거 유효 5km 1개** (`demo/examples/ex5_past1.csv`, 기준 시점 2025-03-03)

```text
[결과] 다음 7일 안 5km 예상 기록: 24:45(km당 4:57) / 명목 80% 범위 21:23(km당 4:17) ~ 29:23(km당 5:53)
       다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측입니다(명목 80% 범위)
       실측 포함률 75.3%(cold-start 평가 자료 352건·71명, 이미 열람한 탐색 결과), 개인에게 80%를 보장하지 않음
       이 시연은 학습에 없던 사용자에게 cold-start 규칙을 적용합니다. 개인화 성능은 독립 검증 전입니다.
[상태] [조건별 검증 부족: 개발 결과 기준 경고]
[안내] 과거 유효 5km가 직전 기록 1개뿐: 학습 자료 교차검증 포함률 70.6%(109건/109명, 개발 결과)
[근거] 평소 25:00(km당 5:00), 직전 25:00(km당 5:00) → 예상 변화 약 −15초(기본 변화량 −15.3초 + 평소 대비 보정 0.0초)
[주의] 원인 분석·훈련 처방이 아닙니다. --detail로 계산 과정과 근거 문서를 볼 수 있습니다.
```

**⑨ 조건별 안내: 과거 유효 5km 2~4개** (`demo/examples/ex6_past3.csv`, 기준 시점 2025-03-03)

```text
[결과] 다음 7일 안 5km 예상 기록: 24:45(km당 4:57) / 명목 80% 범위 21:23(km당 4:17) ~ 29:23(km당 5:53)
       다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측입니다(명목 80% 범위)
       실측 포함률 75.3%(cold-start 평가 자료 352건·71명, 이미 열람한 탐색 결과), 개인에게 80%를 보장하지 않음
       이 시연은 학습에 없던 사용자에게 cold-start 규칙을 적용합니다. 개인화 성능은 독립 검증 전입니다.
[상태] [조건별 검증 부족: 개발 결과 기준 경고]
[안내] 과거 유효 5km가 2~4개뿐: 학습 자료 교차검증 포함률 73.1%(308건/209명, 개발 결과)
[근거] 평소 25:00(km당 5:00), 직전 25:00(km당 5:00) → 예상 변화 약 −15초(기본 변화량 −15.3초 + 평소 대비 보정 0.0초)
[주의] 원인 분석·훈련 처방이 아닙니다. --detail로 계산 과정과 근거 문서를 볼 수 있습니다.
```

**⑩ 조건별 안내: 직전 기록이 평소와 2분 넘게 차이** (`demo/examples/ex7_far_from_usual.csv`, 기준 시점 2025-03-03)

```text
[결과] 다음 7일 안 5km 예상 기록: 25:22(km당 5:04) / 명목 80% 범위 22:00(km당 4:24) ~ 30:00(km당 6:00)
       다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측입니다(명목 80% 범위)
       실측 포함률 75.3%(cold-start 평가 자료 352건·71명, 이미 열람한 탐색 결과), 개인에게 80%를 보장하지 않음
       이 시연은 학습에 없던 사용자에게 cold-start 규칙을 적용합니다. 개인화 성능은 독립 검증 전입니다.
[상태] [조건별 검증 부족: 개발 결과 기준 경고]
[안내] 직전 기록이 평소와 2분 넘게 차이: 학습 자료 교차검증 포함률 67.8%(556건/180명, 개발 결과)
[근거] 평소 25:00(km당 5:00), 직전 28:00(km당 5:36) → 예상 변화 약 −158초(기본 변화량 −15.3초 + 평소 대비 보정 −142.4초)
[주의] 원인 분석·훈련 처방이 아닙니다. --detail로 계산 과정과 근거 문서를 볼 수 있습니다.
```

**⑪ 조건별 안내: 직전 기록 세션 정지 300초 초과** (`demo/examples/ex8_long_stop.csv`, 기준 시점 2025-03-03)

```text
[결과] 다음 7일 안 5km 예상 기록: 24:45(km당 4:57) / 명목 80% 범위 21:23(km당 4:17) ~ 29:23(km당 5:53)
       다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측입니다(명목 80% 범위)
       실측 포함률 75.3%(cold-start 평가 자료 352건·71명, 이미 열람한 탐색 결과), 개인에게 80%를 보장하지 않음
       이 시연은 학습에 없던 사용자에게 cold-start 규칙을 적용합니다. 개인화 성능은 독립 검증 전입니다.
[상태] [조건별 검증 부족: 개발 결과 기준 경고]
[안내] 직전 기록 세션에 5분 넘는 정지가 있음: 학습 자료 교차검증 포함률 39.1%(87건/45명, 개발 결과)
[근거] 평소 25:00(km당 5:00), 직전 25:00(km당 5:00) → 예상 변화 약 −15초(기본 변화량 −15.3초 + 평소 대비 보정 0.0초)
[주의] 원인 분석·훈련 처방이 아닙니다. --detail로 계산 과정과 근거 문서를 볼 수 있습니다.
```

**⑫ 조건별 안내: 여러 층에 동시에 해당** (`demo/examples/ex10_multi.csv`, 기준 시점 2025-03-03)

```text
[결과] 다음 7일 안 5km 예상 기록: 25:47(km당 5:09) / 명목 80% 범위 22:25(km당 4:29) ~ 30:25(km당 6:05)
       다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측입니다(명목 80% 범위)
       실측 포함률 75.3%(cold-start 평가 자료 352건·71명, 이미 열람한 탐색 결과), 개인에게 80%를 보장하지 않음
       이 시연은 학습에 없던 사용자에게 cold-start 규칙을 적용합니다. 개인화 성능은 독립 검증 전입니다.
[상태] [조건별 검증 부족: 개발 결과 기준 경고]
[안내] 과거 유효 5km가 2~4개뿐: 학습 자료 교차검증 포함률 73.1%(308건/209명, 개발 결과)
       직전 기록이 평소와 2분 넘게 차이: 학습 자료 교차검증 포함률 67.8%(556건/180명, 개발 결과)
       직전 기록 세션에 5분 넘는 정지가 있음: 학습 자료 교차검증 포함률 39.1%(87건/45명, 개발 결과)
[근거] 평소 25:00(km당 5:00), 직전 30:00(km당 6:00) → 예상 변화 약 −253초(기본 변화량 −15.3초 + 평소 대비 보정 −237.4초)
[주의] 원인 분석·훈련 처방이 아닙니다. --detail로 계산 과정과 근거 문서를 볼 수 있습니다.
```

**⑬ 조건별 안내 없음(과거 5km 5개, 평소와 차이 120초 이하, 정지 300초 이하)** (`demo/examples/ex9_no_note.csv`, 기준 시점 2025-03-03)

```text
[결과] 다음 7일 안 5km 예상 기록: 24:45(km당 4:57) / 명목 80% 범위 21:23(km당 4:17) ~ 29:23(km당 5:53)
       다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측입니다(명목 80% 범위)
       실측 포함률 75.3%(cold-start 평가 자료 352건·71명, 이미 열람한 탐색 결과), 개인에게 80%를 보장하지 않음
       이 시연은 학습에 없던 사용자에게 cold-start 규칙을 적용합니다. 개인화 성능은 독립 검증 전입니다.
[상태] 특이 조건 없음
[안내] 조건별 안내 없음
[근거] 평소 25:00(km당 5:00), 직전 25:00(km당 5:00) → 예상 변화 약 −15초(기본 변화량 −15.3초 + 평소 대비 보정 0.0초)
[주의] 원인 분석·훈련 처방이 아닙니다. --detail로 계산 과정과 근거 문서를 볼 수 있습니다.
```

**⑭ 방향 문장 (다): 보정 항이 기본 변화량보다 작아 최종 예측이 직전보다 빠름** (`demo/examples/ex11_trend_smaller_a.csv`, 기준 시점 2025-03-03)

```text
[결과] 다음 7일 안 5km 예상 기록: 24:38(km당 4:56) / 명목 80% 범위 21:16(km당 4:15) ~ 29:16(km당 5:51)
       다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측입니다(명목 80% 범위)
       실측 포함률 75.3%(cold-start 평가 자료 352건·71명, 이미 열람한 탐색 결과), 개인에게 80%를 보장하지 않음
       이 시연은 학습에 없던 사용자에게 cold-start 규칙을 적용합니다. 개인화 성능은 독립 검증 전입니다.
[상태] [조건별 검증 부족: 개발 결과 기준 경고]
[안내] 과거 유효 5km가 2~4개뿐: 학습 자료 교차검증 포함률 73.1%(308건/209명, 개발 결과)
       정지 시간 정보가 없어 이 조건은 확인하지 않았습니다
[근거] 평소 24:55(km당 4:59), 직전 24:48(km당 4:58) → 예상 변화 약 −10초(기본 변화량 −15.3초 + 평소 대비 보정 +5.5초)
[주의] 원인 분석·훈련 처방이 아닙니다. --detail로 계산 과정과 근거 문서를 볼 수 있습니다.
```

**⑮ 방향 문장 (라): 보정 항이 더 커서 최종 예측이 직전보다 느림(평소 쪽)** (`demo/examples/ex12_trend_larger_a.csv`, 기준 시점 2025-03-03)

```text
[결과] 다음 7일 안 5km 예상 기록: 24:31(km당 4:54) / 명목 80% 범위 21:09(km당 4:14) ~ 29:09(km당 5:50)
       다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측입니다(명목 80% 범위)
       실측 포함률 75.3%(cold-start 평가 자료 352건·71명, 이미 열람한 탐색 결과), 개인에게 80%를 보장하지 않음
       이 시연은 학습에 없던 사용자에게 cold-start 규칙을 적용합니다. 개인화 성능은 독립 검증 전입니다.
[상태] [조건별 검증 부족: 개발 결과 기준 경고]
[안내] 과거 유효 5km가 2~4개뿐: 학습 자료 교차검증 포함률 73.1%(308건/209명, 개발 결과)
       정지 시간 정보가 없어 이 조건은 확인하지 않았습니다
[근거] 평소 24:55(km당 4:59), 직전 24:15(km당 4:51) → 예상 변화 약 +16초(기본 변화량 −15.3초 + 평소 대비 보정 +31.6초)
[주의] 원인 분석·훈련 처방이 아닙니다. --detail로 계산 과정과 근거 문서를 볼 수 있습니다.
```

**⑯ 뛴 다음의 피드백: 실제 기록이 명목 범위 안** (`demo/examples/ex13_feedback_inside.csv`, `--feedback`, 기준 시점 2025-03-03, 예측 출력 뒤에 이어지는 피드백 블록)

```text
[뛴 다음의 피드백] 기준 시점 이후 첫 5km와 예측의 비교(다음 7일 안에 5km가 관측된 경우에 한함)
       실제 2025-03-05 5km 24:30(km당 4:54)(예측 24:45(km당 4:57), 차이 −15초) · 명목 범위 대비: 범위 안
       학습 자료에서 예측보다 15초 이상 빨랐던 경우: 46.0% (train 폴드 밖 B2 잔차 기준)
       범위 안·밖은 실력 변화의 증거가 아니며, 한 번의 기록에는 일상적인 흔들림이 포함됩니다. 이 비교는 1회 관측이며 예측 성능의 근거가 아닙니다.
```

**⑰ 뛴 다음의 피드백: 실제 기록이 명목 범위보다 빠름(t5 없는 5km 1개 건너뜀)** (`demo/examples/ex14_feedback_faster.csv`, `--feedback`, 기준 시점 2025-03-03, 예측 출력 뒤에 이어지는 피드백 블록)

```text
[뛴 다음의 피드백] 기준 시점 이후 첫 5km와 예측의 비교(다음 7일 안에 5km가 관측된 경우에 한함)
       실제 2025-03-06 5km 20:30(km당 4:06)(예측 24:45(km당 4:57), 차이 −255초) · 명목 범위 대비: 범위보다 빠름
       이보다 먼저 뛴 5.0~5.5km 기록 1개는 t5_sec가 없어 건너뛰었습니다
       학습 자료에서 예측보다 255초 이상 빨랐던 경우: 7.3% (train 폴드 밖 B2 잔차 기준)
       범위 안·밖은 실력 변화의 증거가 아니며, 한 번의 기록에는 일상적인 흔들림이 포함됩니다. 이 비교는 1회 관측이며 예측 성능의 근거가 아닙니다.
```

- **입력·옵션 문제는 멈추지 않고 안내한다**: 파일 없음·비어 있음·열 없음, 날짜·시간 형식 오류, 미래 날짜(제외하고 안내), 같은 시각의 중복 기록(제외하고 안내), 자격 미달(무엇이 몇 개 부족한지), 5km 기록이 5.0~5.5km 범위 밖이거나 극단(T5 > 5,000초)이면 그 이전의 유효 기록을 쓰고 그 사실을 표시한다. 문제는 "오류: 이유 / 해결: 방법" 두 줄과 종료 코드 2로 알린다. 예측 시점에 관측 가능한 입력만 쓰고 미래 값으로 거르는 규칙은 없다.
- **조건별 범위 안내**(사양 [`docs/demo_stratum_note_spec.md`](docs/demo_stratum_note_spec.md)): 사후 분석 [`docs/b2_failure_5km.md`](docs/b2_failure_5km.md)의 **train 폴드 밖** 결과에서 명목 80% 범위 포함률의 95% CI 상한이 80% 미만인 4개 층(과거 유효 5km 1개, 2~4개, 직전 기록이 평소와 120초 넘게 차이, 직전 기록 세션 정지 300초 초과)에 해당하면 그 층의 포함률(교차검증 통계, test 숫자 아님)과 함께 "범위를 더 넓게 보셔야 합니다" 줄을 해당하는 대로 모두 보여 준다. **범위의 위치와 폭은 바꾸지 않는다**(B2 식·파라미터 불변). 정지 시간은 선택 CSV 열 `stop_sec`(초, 세션 안 속도 1km/h 미만 구간의 시간 합)에서 읽고, 열이 없으면 "정지 시간 정보가 없어 이 조건은 확인하지 않았습니다"를 표시한다. 여러 층 중 우연히 걸린 것이 있을 수 있고 상관이며 원인이 아니다.
- **애플워치 기록으로 해 보기**(내 건강 데이터는 저장소 밖에만 둔다; `my_runs/`·`*.mine.csv`·`apple_health_export/`·`*.zip`은 `.gitignore`에 있음):
  1. 아이폰 건강 앱 > 프로필 > '모든 건강 데이터 내보내기'로 만든 ZIP을 저장소 밖 폴더(예: `<저장소 밖 폴더>/my_runs/`)에 둔다.
  2. `python demo/import_apple_health.py --zip <저장소 밖 폴더>/my_runs/내보내기.zip --out <저장소 밖 폴더>/my_runs/runs.mine.csv` (경로가 있는 애플워치 기록만 `t5_sec`·`stop_sec`가 채워지고, 끝에 이유별 개수를 요약한다. `--out`이 저장소 안이면 멈춘다.)
  3. `python demo/coach_demo.py <저장소 밖 폴더>/my_runs/runs.mine.csv --asof 2025-10-20T00:00:00` (+ 선택 `--goal 24:00`)
  - 시각은 +0900 표기를 바꾸지 않고 현지 벽시계 그대로(시간대 표기 없이) 적으므로 `--asof`도 한국 시각으로 지정한다. `avg_hr`는 선택 열이고 예측에 쓰지 않는다. 좌표는 어디에도 저장·출력하지 않는다. t5는 연구 파이프라인 함수(`38_build_5km_dataset.compute_t5`)를 그대로 불러 쓰므로 numpy/pandas가 필요하다. 판정 기준은 연구 데이터와 맞춘다([`docs/import_alignment_spec.md`](docs/import_alignment_spec.md)): 경로(GPX)가 있는 기록은 시작·종료 시각과 경과 시간을 GPX 점 시각으로, 거리를 GPX haversine 재계산(건강 앱 거리는 `distance_km_health`, 출처는 `distance_src`)으로 정하고 5.0~5.5km 판정도 그 거리 기준이다. 경로가 없으면 종료 시각 = 시작 + Workout `duration` 속성, 거리 = 건강 앱 거리다.
- **`--feedback`**(사양 [`docs/demo_feedback_spec.md`](docs/demo_feedback_spec.md)): 기준 시점(`--asof`) 이후 7일 안에 시작한 5.0~5.5km 달리기 중 `t5_sec`가 있는 가장 이른 기록(극단도 제외하지 않음)을 예측과 비교해 실제 기록, 차이(실제 − 예측, 초), 명목 범위 대비 위치(범위보다 빠름 / 범위 안 / 범위보다 느림), 학습 자료에서 그만큼 이상 빨랐거나 느렸던 경우의 비율을 보여 준다. 비율은 범위 보정과 같은 train 폴드 밖 B2 잔차의 1%~99% 분위수 표([`demo/feedback_quantiles.json`](demo/feedback_quantiles.json), 집계값만 있음)를 선형 보간한 값이며 test 자료는 쓰지 않는다. 비교할 기록이 없거나 7일이 아직 지나지 않았으면 그렇게 알려 준다. 범위 안·밖은 실력 변화의 증거가 아니고 1회 관측이며 예측 성능의 근거가 아니다(고정 문장으로 항상 표시). 처방·원인 설명·실력 변화 판정·달성 확률은 하지 않는다. `--feedback`이 없으면 출력은 기존과 같다.
- **요약 화면 + 자세히 보기**(사양 [`docs/demo_screen_spec.md`](docs/demo_screen_spec.md)): 기본 출력은 10줄 안팎의 요약 화면이다 — `[결과]`(예상 기록·명목 80% 범위·조건부 예측 문구·실측 포함률·개인 보장 아님), `[상태]`(`[입력 부족]`/`[조건별 검증 부족: 개발 결과 기준 경고]`/`[결과 미관측]` 또는 특이 조건 없음), `[안내]`(조건별 안내를 포함률·관측 수·사용자 수와 함께 한 줄씩), `[근거]`(평소·직전·예상 변화), `[주의]`(원인 분석·훈련 처방이 아님). `--goal`·`--feedback` 블록도 머리표 + 핵심 2~3줄이다. `--detail`은 요약 뒤에 기존 전체 출력(두 항의 방향 문장, 통계적 현상 문구, 근거 문서, 폭 불변 안내 등)을 **그대로** 붙인다. 계산식·범위·안내 규칙·상태 판정은 바뀌지 않았다.
- **모델 예측 동시 저장**(사양 [`docs/followup_1122_spec.md`](docs/followup_1122_spec.md) 1절, `scripts/71_model_preds_log.py`, 연구 `data/` 필요): 동결 설정(freeze-5km-v1) 기본 입력 11개 Ridge·GBM·MLP를 cold-start 학습 1,720개로 다시 적합하고 test 352개 예측이 저장된 final_preds와 최대 차이 0인지 확인한 뒤(0이 아니면 중단), 개인 CSV + `--asof`의 입력 11개를 평가 파이프라인 `build_dataset`으로 계산해 B2 로그와 같은 필드의 별도 로그에 추가만 한다. 입력이 없으면 결측 대체 없이 "입력 부족(사유)"로 기록하고 예측 범위는 만들지 않는다. 결과 연결은 `coach_demo.find_actual`을 수정 없이 재사용한다. 한 사람의 시연 사례이며 성능 근거가 아니다.
- **거리 차이 표시**(사양 [`docs/followup_1117_spec.md`](docs/followup_1117_spec.md) C, 결과 [`docs/distance_diff_display_results.md`](docs/distance_diff_display_results.md)): import CSV에 `dist_diff_pct`(= (GPS 재계산 − 건강 앱) ÷ 건강 앱, 분모는 건강 앱 거리)와 `dist_flag`(5km 적격 판정 5.0~5.5km이 두 거리에서 서로 다르면 1, 숫자 임계값 없음)를 덧붙인다. 표시용이며 예측·제외에 쓰지 않고, `--resolve`는 연결된 정답 기록이 표시 대상이면 "[거리 차이 표시]"를 붙이되 결과에 그대로 포함한다. 제외는 측정 품질 기준(경로 누락으로 t5 계산 불가 등)만 쓰고 차이 크기만으로 제외하지 않는다. `scripts/69_quality_compare.py`(표시 기록 점검·전체 포함 vs 품질 조건 적용)와 `scripts/70_route_update_check.py`(둘 이상의 ZIP에서 상위 2건 경로 갱신 후보 확인)는 저장소 밖 개인 파일을 인자로 받는다.
- **화면 상태 표시**(사양 [`docs/prospective_log_spec.md`](docs/prospective_log_spec.md) 3절): 예측 첫 줄 바로 아래에 "다음 7일 안 적격 5km 기록이 관측되는 경우에 대한 예측입니다(명목 80% 범위)"와 실측 포함률(cold-start test, 탐색 결과)을 붙인다. 상태는 셋으로 구분한다: **[입력 부족]**(자격 미달로 예측 없음), **[조건별 검증 부족: 개발 결과 기준 경고]**(조건별 안내가 뜰 때, train 폴드 밖 개발 결과 기준이며 새 자료로 확인되지 않았음), **[결과 미관측]**(`--feedback`에서 7일이 지났는데 적격 기록이 없을 때).
- **`--log`·`--resolve`**(사양 [`docs/prospective_log_spec.md`](docs/prospective_log_spec.md)): `--log <파일>`은 실행할 때마다 한 줄(JSON Lines: 저장 시각, asof, 입력 CSV·`b2_params.json`·`stratum_notes.json`의 sha256, 코드 커밋, 상태, 점예측·명목 범위, 뜬 안내 종류, 전향/후향 점검)을 추가한다. 좌표와 개별 기록 값은 저장하지 않고, 저장소 안 경로는 거부한다. `--resolve <파일> --data <CSV>`는 저장된 예측마다 [asof, asof+7일)의 첫 적격 5km를 피드백과 같은 규칙으로 연결해 결과 관측(범위 안/빠름/느림)·결과 미관측·7일 미경과·입력 부족으로 센다. 결과 미관측은 실패나 적중으로 세지 않고, 같은 미래 세션을 공유한 예측은 표시하며 독립 결과 수를 따로 센다. 1인 기록은 입력 연결·계산·표시 확인 사례이며 일반화 성능의 근거가 아니다. **원자료 버전 고정**(사양 [`docs/raw_versioning_spec.md`](docs/raw_versioning_spec.md)): import는 원본 ZIP을 `<YYYYMMDD>_<sha256 앞 8자리>.zip`으로 보관 폴더(기본 `--out` 폴더 안 `raw/`)에 덮어쓰지 않고 복사하고 CSV 첫 줄에 버전 표식(원본 sha256·내보내기 날짜·import 코드 커밋)을 적는다. `--log` 줄에는 원본 ZIP sha256·내보내기 날짜·CSV sha256·실제 생성 시각·관찰 종료 시각(asof+7일)·줄 해시가 추가되고, 입력이나 원본 버전이 바뀐 재계산은 이전 줄을 가리키는 새 줄로만 추가한다(이전 줄 보존, `--resolve` 집계에서만 제외). `--resolve` 요약은 [기능 검증]과 [예측 성능(실제 관측 사례)]을 다른 절로 나누고 성능 절에 전체 예측 수·관측 수·관측 비율·관측 사례 기준 포함률을 함께 적는다.
- **`--goal mm:ss`**: 목표(10:00~83:20)를 명목 범위와 비교해 "명목 범위보다 빠름 / 명목 범위 안 / 명목 범위보다 느림" 중 하나와 예측−목표 차이(초)를 보여 준다. 범위 안·밖은 달성 확률이나 달성 가능 여부를 뜻하지 않으며 훈련 처방을 제공하지 않는다. 목표를 넣지 않으면 출력은 기존과 같다.
- **명목 80% 범위 점검(탐색 결과)**(범위 규칙은 train 폴드 밖 잔차로만 정했고 test 결과로 바꾸지 않음, [`docs/interval_calibration_5km.md`](docs/interval_calibration_5km.md), [`docs/demo_interval_check.md`](docs/demo_interval_check.md)): test 포함률 cold-start 75.3%(352개). personalized 포함률은 학습 자료와 겹쳐 독립 평가가 아니므로(전체 442건 중 364건 중복, [`docs/interval_by_condition.md`](docs/interval_by_condition.md) 4절) 주 결과로 쓰지 않는다. cold-start 점추정은 명목 80%보다 낮고(사용자 단위 95% CI와 기존 범위 비교는 보정 문서), 개인에게 80%를 보장하지 않으며 원인은 미확인이다.
- **성능(PC CPU 한 대, 모바일 아님)**: B2 예측 계산만(CSV 읽기·요약 화면 조립 제외) 중앙값 0.0347 ms(tracemalloc 최대 5,735바이트), 요약 화면 조립까지(CSV 읽기 제외) 중앙값 0.2823 ms(tracemalloc 최대 145,076바이트), 파라미터 파일 632바이트. GBM·MLP 비교와 환경은 [`docs/demo_performance.md`](docs/demo_performance.md).
- 이 데모는 원인 분석이나 훈련 처방이 아니며, 모델 정확도의 이점을 주장하지 않는다(현재 자료로 모델과 B2의 우열을 확정할 수 없어 가장 단순한 규칙을 택했다).

## 실행 방법

```bash
pip install -r requirements.txt        # numpy, pandas, scipy, torch(CPU), matplotlib (Python 3.14.7에서 검증)
# endomondoHR.json을 프로젝트 루트에 둔다(저장소에 포함되지 않음). 이후 단계는 data/ 파생 캐시가 필요하다.
python 01_parse_run_sessions.py        # 러닝 세션 추출
# 데이터 준비는 번호순이 아니라 아래 순서(01 → 03 → 08 → 16 → 17 → 02 → 04 → 06 → 10 → 18b → 18c → 24 → 21 → 23)이며 한 번에 실행할 수 있다. 다른 입력 파일은 필요 없다(분할 ID는 03, 이동 시간 열은 18c가 코드로 만든다). 입출력 표: docs/pipeline_order.md
python run_all.py --prep               # 데이터 준비(원본 JSON에서 data/ 파생 파일 생성; 기존 파일을 덮어쓴다)
python run_all.py --through42         # 기본 5단계 + 42의 선행(25, 30, 33~41) + 42까지 한 번에(42는 flag가 없을 때만 1회); 실행 순서만 보려면 --list를 덧붙인다
python run_all.py --all                # 25~34(이전 과제), 35~41(5km 데이터 점검·train 내부 비교), 42(최종 평가: flag가 없을 때만 1회), 43·44(사후 분석·민감도), 45(그래프)
python run_all.py --only 43,44,45     # 5km 사후 분석·민감도·그래프만
```

- `42_final_eval_5km.py`(test 1회 최종 평가)는 `run_all`의 단계이지만 `data/final_eval_done.flag`가 있으면 건너뛴다(결과 고정; 최종 평가는 한 번만 실행했고 결과는 [`docs/final_results_5km.md`](docs/final_results_5km.md)). 새 폴더에서는 flag가 없으므로 한 번 실행되고 이어서 43~45가 실행된다.
- 소요 시간(재현 점검, Windows 11 PC 한 대, 새 폴더에서 처음부터): 데이터 준비 약 31분 + `run_all` 기본 약 111분(31번이 수정 전 오류로 약 90분 뒤 실패한 시간 포함) + 나머지 단계 등으로 **전체 약 3시간 31분**. 31번 수정 뒤 원본 저장소에서 31→32는 13.8분(31번 11.3분, 32번 2.5분)이었다. 자세한 내용은 [`docs/repro_check_5km.md`](docs/repro_check_5km.md), 순서와 의존 관계는 [`docs/pipeline_order.md`](docs/pipeline_order.md). 그래프 45번은 결과 문서와 로컬 예측값을 읽기만 한다.
- 데이터 캐시 `data/`와 행별 예측값은 커밋하지 않는다.

## 데이터 안내

- **FitRec/Endomondo 데이터셋** (UCSD McAuley Lab), `endomondoHR.json`(raw). 링크: https://cseweb.ucsd.edu/~jmcauley/datasets/fitrec.html
- 인용: Jianmo Ni, Larry Muhlstein, Julian McAuley, "Modeling heart rate and activity data for personalized fitness recommendation", The Web Conference (WWW), 2019.
- **학술 용도 한정(academic use only), 재배포 금지.** 이 저장소에는 데이터 파일과 파생 사용자·세션 단위 표를 포함하지 않는다. 그래프·문서에는 집계 값만 있고, 데모 예시는 합성 데이터다. 사용하려면 출처에서 직접 내려받아야 한다.
- 원본에는 날씨와 러닝 전 사용자가 입력한 계획 거리가 없다. `start_time`의 시각 기준(UTC 여부)은 판정 불가이며 기준 시점 격자의 가정으로만 쓴다.

## 결과 문서와 커밋 순서

저장소: https://github.com/yunseo1018/running-pace-coach. 아래 순서로 결과를 보기 전에 정의를 먼저 고정했다.

| 순서 | 커밋 | 내용 | 문서 · 스크립트 |
|---|---|---|---|
| 1 | 3fad402 | 사전 선언 확정(타깃 T5, 기준치 B0/B1/B2, 통과 기준, 분할, 민감도 S1~S5 18항) | [`predeclaration_5km_final.md`](docs/predeclaration_5km_final.md), 초안 [`week4_predeclaration_5km.md`](docs/week4_predeclaration_5km.md) |
| 2 | 337e6d9 | 5km 데이터셋 구축·개수·train 내부 기준치(test 정답 미계산) | [`dataset_counts_5km.md`](docs/dataset_counts_5km.md), [`baseline_results_train.md`](docs/baseline_results_train.md) · `38`, `39` |
| 3 | 9fb0d8f | 사전 선언 보충 | [`predeclaration_5km_addendum.md`](docs/predeclaration_5km_addendum.md) |
| 4 | 84670d6 | train 내부 모델 비교(Ridge/GBM/MLP, 하이퍼파라미터 선택) | [`model_cv_results_5km.md`](docs/model_cv_results_5km.md) · `40` |
| 5 | f1857fb (태그 `freeze-5km-v1`) | **평가 동결**(방법·결론의 위계를 test 평가 전에 고정) | [`evaluation_freeze_5km.md`](docs/evaluation_freeze_5km.md) |
| 6 | 70f10fe | 탐색적 E-MLP(train 내부, 주 결론에 쓰지 않음) | `41` |
| 7 | **49c02f8** | **최종 평가**: cold-start test·personalized 각 1회 | [`final_results_5km.md`](docs/final_results_5km.md) · `42` |
| 8 | 2e13216 | 결과 열람 기록 | [`results_viewed_log.md`](docs/results_viewed_log.md) |
| 9 | 49b5f2b | 사후 분석·민감도 실행 사양 고정(분석 전) | [`posthoc_spec_5km.md`](docs/posthoc_spec_5km.md) |
| 10 | 1174cec | **사후 분석**: 같은 사람 안 관계, 공백 코호트 | [`within_person_results_5km.md`](docs/within_person_results_5km.md) · `43` |
| 11 | 106c0ce | **사전 지정 민감도** S1~S5(주 결론은 바뀌지 않음) | [`sensitivity_results_5km.md`](docs/sensitivity_results_5km.md) · `44` |
| 12 | fd228c5 | 결과 그래프 4개 | [`docs/figures/`](docs/figures/) · `45` |
| 13 | fa15c82 | 시연 프로토타입 | [`demo/`](demo/), [`demo_interval_check.md`](docs/demo_interval_check.md) |
| 14 | b91bbd7 | 데모 성능 측정 | [`demo_performance.md`](docs/demo_performance.md) · `demo/bench_demo.py` |

그 밖의 5km 과제 문서: [`week4_data_audit.md`](docs/week4_data_audit.md)(데이터 점검), [`week5_target_check.md`](docs/week5_target_check.md)(타깃 단위·포함/제외 단계). 이전 과제(다음 러닝 페이스 예측) 문서는 아래 부록과 [`docs/`](docs/)에 있다.

## 외부 코드·라이브러리 출처

- 이 저장소의 Ridge(`ridge_lib.py`), GBM(`gbt_lib.py`), haversine 거리, 5km 보간, 평가·bootstrap 코드는 직접 작성했다. 다른 저장소에서 복사·수정한 코드는 없다(저장소 안 검색으로 출처 표기가 없음을 확인).
- 라이브러리: numpy, pandas, scipy(LAD는 `scipy.optimize.linprog`의 HiGHS), torch(MLP), matplotlib(그래프). 버전은 [`requirements.txt`](requirements.txt)와 [`docs/environment.md`](docs/environment.md). scikit-learn은 사용하지 않는다.
- 데이터와 인용은 위 '데이터 안내'를 따른다.

## 주요 한계 (5km 과제)

- 비유의는 동등성의 증명이 아니다. 평가 대상은 cold-start test 352개, personalized 442개로 CI가 넓다.
- 같은 사람 안 분석·공백 코호트는 사후 분석이며 상관만 보인다. 표본이 작은 공백 구간은 참고용이다.
- `start_time`의 시각 기준은 미확인이고, T5는 경과 시간 기준이다. 휴식·신호 대기가 포함된다.
- 명목 80% 범위의 포함률은 이미 열람한 test에서의 탐색 결과이며 '검증됐다'고 쓰지 않는다. 데모는 연구 결과의 시연일 뿐 코칭 효과 검증이 아니다. 실제 사용자 반응은 관찰하지 않았다.

---

<!-- OLD_README_BELOW -->

# 부록: 이전 과제 — 다음 러닝 페이스 예측과 목표 기반 코칭 (3주차까지)

## 러닝 페이스 예측 및 목표 기반 코칭 (연구 프로젝트)

서강대학교 가상융합전문대학원 「AX 이론과 활용」 수업 프로젝트입니다. 러닝 기록 시계열로 **다음 러닝 세션의 평균 페이스를 예측**하고, 예측 오차가 **목표 기반 코칭 판정**을 얼마나 흔드는지 평가합니다.

> 이 README의 모든 수치는 `docs/` 문서에서 확인된 값만 옮긴 것입니다. 확인하지 못한 것은 "미확인/추정"으로 표기했습니다.

### 프로젝트 목적

1. **페이스 예측**: 한 사용자의 과거 러닝 기록만으로 다음(6번째) 러닝의 평균 페이스를 예측하고, 단순 규칙(baseline) 대비 개선이 있는지 통계적으로 검증
2. **코칭 판정**: 목표 대비 진행 상황을 계산해 고정 템플릿 문구로 코칭 (LLM/RAG 없음). 예측기와 코칭 모듈은 분리해 평가

### 데이터 출처와 라이선스

- **FitRec/Endomondo 데이터셋** (UCSD McAuley Lab), 파일 `endomondoHR.json` (raw 버전)
  - 링크: https://cseweb.ucsd.edu/~jmcauley/datasets/fitrec.html
  - Ni, Muhlstein, McAuley, "Modeling heart rate and activity data for personalized fitness recommendation" (WWW, 2019)
- **라이선스: academic use only, 재배포 금지.** 데이터 파일(`endomondoHR.json`, `data/`의 파생 캐시)은 이 저장소에 포함하지 않으며 `.gitignore`로 제외했습니다. 직접 다운로드해 프로젝트 루트에 `endomondoHR.json`으로 두어야 합니다.
- 원본에 **날씨, 사용자가 러닝 전에 입력한 계획 거리는 없습니다**(`docs/feature_availability.md`에서 필드 목록으로 확인). 따라서 모든 모델이 이 정보 없이 학습되었습니다.
- 러닝(run) 종류만 사용합니다. 파일이 2GB 이상이라 스트리밍으로 파싱합니다.

### 메인 태스크 정의

- **입력**: 한 사용자의 과거 5개 러닝 세션 각각의 (실제 완주 거리, 평균 페이스, 평균 심박) 시퀀스(N=5 고정). 7단계부터는 과거 이력 요약 피처 7개를 추가(총 22개). **예측 대상 세션의 거리·시간·심박·페이스는 어떤 형태로도 입력하지 않습니다.**
- **타깃**: 6번째 러닝 세션 전체의 평균 페이스(경과 시간 기준, 초/km). 이동 시간 기준 페이스는 민감도 확인용(`docs/target_pace_definition.md`).
- **입력 가용성 원칙**: 모든 피처는 "예측 시점에 앱이 이미 가진 값인가"로 판단하며 `docs/feature_availability.md`에 표로 관리합니다. 모든 윈도우에서 `last_input_session_time < 타깃 시작 시각`을 assert로 검증합니다.
- **평가 두 가지**(따로 계산·보고):
  - **cold-start**: 사용자 단위 80/20 분할 (허용 학습 자료 = train 사용자 기록). 정의: **학습에 없던 사용자이지만 타깃 이전 기록이 5회 이상 있는 조건**(전체 이력 중앙값 피처는 5회보다 더 먼 과거까지 사용). 기록이 전혀 없는 신규 사용자는 평가에 없음
  - **personalized**: 사용자 내 시간순 분할 (허용 학습 자료 = 각 사용자의 history 구간)
- 세션이 6개 미만인 사용자는 제외합니다.

### 파이프라인 단계 요약 (1~11)

| 단계 | 내용 | 주요 문서 |
|---|---|---|
| 1 | 원본 필드 확인, 거리 컬럼 분리(planned 사용 불가 / actual), 메인 태스크를 과거 기록만 입력으로 복원, v2(타깃 거리 입력)는 사후 분석으로만 보존 | `docs/feature_availability.md` |
| 2 | 과거 정보 감사(`last_input_session_time`), baseline 5종 재실행 | `docs/temporal_audit.md` |
| 3 | 세션 병합 감사 + 중복 기록 제거(중복 제거 → 병합 순서, 사전 고정 임계값) | `docs/session_merge_audit.md`, `docs/duplicate_audit.md` |
| 4 | 타깃 페이스 정의 확정(경과 vs 이동 시간) | `docs/target_pace_definition.md` |
| 5 | baseline 통합표 + 세분화 분석 + 사용자 단위 bootstrap CI | `docs/baseline_results.md` |
| 6 | Ridge + 사후 거리 조건 분석(별도 보고, 러닝 전 예측 성능 아님) | `docs/ridge_results.md` |
| 7 | 이력 요약 피처 + 직접 구현 GBM(`gbt_lib.py`), 라벨 셔플·ablation 등 검증 | `docs/tree_results.md` |
| 8 | torch MLP(L1 손실) | `docs/mlp_results.md` |
| 9 | 전체 종합표, 탐색적 baseline 4종, LSTM 시도 여부 판단(사전 고정 규칙 → **미시도**) | `docs/model_comparison.md` |
| 10 | 코칭 1단계: 합성 목표, 주간 체크포인트, 격차, 고정 템플릿 | `coaching_lib.py` |
| 11 | 코칭 평가 분리: 예측 오차가 판정을 얼마나 흔드는가 | `docs/coaching_results.md` |
| 12 | README/CLAUDE.md 정리 | 이 문서 |

### 최종 결과 (동일 평가 윈도우, `docs/model_comparison.md`)

타깃 = 6번째 세션 평균 페이스(초/km, 낮을수록 좋음). 95% CI는 **사용자 단위 bootstrap**(2000회). 모든 하이퍼파라미터는 학습 구간 내부 검증/CV로만 선택했고 테스트는 쓰지 않았습니다. 평가 세션 수: cold-start 21,977건(사용자 149명), personalized 20,628건(742명). 병합 영향 샘플 수: 4,187 / 3,254.

| 방법 | cold-start MAE [95% CI] | cold-start RMSE [95% CI] | personalized MAE [95% CI] | personalized RMSE [95% CI] |
|---|---|---|---|---|
| 1. 최근 5회 평균 | 70.804 [57.252, 89.328] | 270.771 [161.381, 374.568] | 63.352 [56.390, 70.765] | 253.237 [188.448, 314.728] |
| 2. last-session | 83.012 [68.970, 102.154] | 326.977 [203.071, 450.678] | 74.933 [67.145, 83.179] | 303.985 [223.607, 385.019] |
| 3. median-5 | 62.219 [50.726, 78.003] | 273.952 [157.143, 384.139] | 56.449 [50.524, 62.938] | 254.192 [186.403, 316.355] |
| 4. 사용자 전체 평균 | 68.771 [54.860, 87.293] | 261.865 [157.533, 363.271] | 63.435 [56.561, 70.856] | 250.532 [184.466, 312.848] |
| 5. 단순 선형 추세 | 94.244 [77.362, 117.675] | 337.516 [209.692, 464.977] | 84.243 [75.164, 94.533] | 306.244 [226.996, 385.312] |
| 6a. Ridge (15피처, alpha=1e4: 22피처용 값) | 70.274 [58.732, 86.494] | 262.419 [155.290, 365.019] | 62.270 [56.126, 68.748] | 239.443 [176.331, 299.237] |
| 6b. Ridge (22피처) | 65.681 [54.295, 81.790] | 261.101 [153.551, 365.510] | 58.313 [52.326, 64.592] | 241.292 [179.056, 300.898] |
| 7. 직접 구현 GBM | 59.664 [48.193, 75.706] | 284.865 [157.942, 404.053] | 53.600 [47.814, 59.967] | 253.092 [185.336, 315.405] |
| 8. MLP | 59.374 [48.333, 74.779] | 270.872 [156.274, 379.761] | 53.485 [47.935, 59.564] | 245.790 [181.619, 306.374] |
| P1~P4 탐색적 단순 규칙(결과를 본 뒤 추가)(ablation을 본 뒤 추가) | `docs/model_comparison.md` 참조 (예: P4 = 0.5·median-5+0.5·전체이력중앙값 MAE 59.476 / 54.264) | | | |

읽는 법 (**확인된 사실**과 **추정/미확인**을 구분):

**확인된 사실**
- **MAE**: GBM·MLP는 median-5보다 낮고 쌍체 차이 CI가 0을 포함하지 않습니다(GBM 개선폭 cold-start 2.557 [1.579, 3.496], personalized 2.842 [2.359, 3.335]; MLP 2.861 [2.178, 3.597] / 2.955; 상대 4~5%). GBM과 MLP는 서로 구분되지 않습니다. 그러나 "학습 모델이 median-5를 이긴다"에서 끝나지 않습니다: (윈도우 풀링 MAE 기준, 22피처 기준; 사용자별 MAE 평균(macro)에서는 일부 조건에서 CI가 0을 포함하고, cold-start GBM22처럼 점추정이 오히려 높은 경우가 있음 — `docs/same_scope_comparison.md` 7-3절)
- **탐색적 단순 규칙(결과를 본 뒤 추가)은 낙관 가능성이 있습니다**: median-10/20, 전체 이력 중앙값, 결합 규칙 (d)=0.5·median-5+0.5·전체 이력 중앙값은 ablation 결과를 본 뒤 추가한 baseline 4개이고, 그중 가장 좋은 것(d)을 함께 보고하므로 약간의 선택 편향(낙관) 가능성이 있습니다(4개로 고정, 더 추가하지 않음).
- **cold-start에서는 (d)가 GBM/MLP와 구분되지 않습니다**(GBM−(d) +0.198 [−0.641, +1.266], MLP−(d) −0.106 [−0.543, +0.337]초/km, CI 모두 0 포함; 점추정은 GBM보다는 (d)가, (d)보다는 MLP가 약간 낮음). 종합표 MAE 순위에서 cold-start 1위는 MLP(59.374)이지만 **(d)와 구분되지 않습니다(MLP−(d) −0.106, CI [−0.543, 0.337])**.
- **personalized에서만 GBM/MLP가 (d)보다 낮습니다**: GBM 0.668, MLP 0.780초/km 낮은 점추정이며, CI는 MLP만 0을 포함하지 않고(MLP [0.347, 1.403]) GBM은 0을 포함합니다([−0.036, 1.374]).
- **개선폭 비율**(median-5 대비 GBM 개선폭 중 (d)가 차지하는 몫): 평균 MAE 개선폭의 비율로 계산하며 cold-start 1.07(GBM)/0.96(MLP), personalized 0.77/0.74입니다(bootstrap 비율의 중앙값이 아님; 계산 방식은 `docs/model_comparison.md` 2-3절).
- **코칭 판정(합성 시나리오)**: cold-start에서는 전체 이력 중앙값 예측기가 GBM/MLP보다 판정 불일치율이 낮고(CI 0 불포함), personalized에서는 구분되지 않습니다.
- **분할기 변경 민감도**: MLP의 cold-start 하이퍼파라미터 선택은 검증 fold 구성에 따라 약 0.2초/km 움직입니다(sklearn GroupKFold 59.578/개선폭 2.661 vs ridge_lib GroupKFold 59.374/2.861, 둘 다 유효한 CV 선택; `docs/mlp_results.md` 6절).
- **RMSE**: 순위가 MAE와 다릅니다. RMSE 1위는 두 평가 조건 모두 Ridge이고, GBM은 cold-start RMSE에서 median-5보다도 높습니다(CI는 대부분 겹침). RMSE는 상위 1% 윈도우(주로 극단 페이스)에 좌우됩니다.
- **Ridge 15피처 수치**: 종합표 6a(70.274/62.270)와 6단계 문서(69.928/62.054)의 차이(+0.35/+0.22)는 **alpha 때문**으로 분해했습니다. 6단계 설정(ridge_lib, 04/06 윈도우, alpha=0.0001)은 6단계 수치를 그대로 재현했고, 윈도우 변경은 +0.001~0.002, 구현 전환(ridge_lib→sklearn)은 소수 3자리까지 동일했으며, 종합표 6a는 22피처용으로 선택된 alpha=10000을 15피처에도 썼기 때문입니다(`docs/ridge_discrepancy.md`). 15→22피처 효과는 6단계 설정 기준 MAE −4.25(cold-start)/−3.74(personalized)입니다.
- **LSTM은 시도하지 않았습니다**: "history가 가장 긴 구간의 개선폭이 가장 짧은 구간보다 크고 그 차이의 CI가 0을 포함하지 않을 때만 시도"라는 사전 고정 규칙을 충족하지 못했습니다.

**추정/미확인**
- (d)가 GBM/MLP만큼 좋은 이유(장기 페이스 수준 정보가 개선의 상당 부분을 설명한다는 가설)와 personalized에서 GBM/MLP가 약간 더 낮은 이유는 직접 검증하지 않았습니다.

#### 10월 3주차 동일 입력 범위 비교 ([`docs/same_scope_comparison.md`](docs/same_scope_comparison.md))
- 입력 범위가 다른 방법을 한 순위에 섞지 않도록 두 그룹으로 나눠 그룹 안에서만 비교했습니다: (a) 최근 5회만(median-5, Ridge15, GBM15, MLP15), (b) 타깃 이전 전체 이력(전체 이력 중앙값, (d), Ridge22, GBM22, MLP22). 사전 선언은 `docs/week3_predeclaration.md`, 방법별 이력 범위 표는 `docs/history_scope_table.md`입니다.
- 그룹 (a): median-5 대비 GBM15/MLP15의 풀링 MAE 개선폭은 cold-start +1.32/+1.18, personalized +0.80/+0.86초/km입니다(22피처 모델의 개선폭 2.6~3.0초/km와 기준은 같지만 입력 범위가 달라 순위를 매기지 않음). 이 개선폭은 macro MAE(사용자별 MAE 평균)에서는 두 모델 모두 CI가 0을 포함합니다.
- 풀링 MAE와 macro MAE의 결론이 갈립니다: cold-start에서 GBM22의 macro MAE는 median-5보다 점추정이 오히려 높고(CI 0 포함), MLP22만 macro에서도 유의하게 낮습니다. 원인은 검증하지 않았습니다(추정/미확인).
- 그룹 (b): cold-start 풀링 MAE에서 (d)·MLP22·GBM22는 서로 구분되지 않고, personalized에서는 MLP22만 (d)보다 유의하게 낮습니다(+0.778 [+0.347, +1.403]). (d)는 9단계 결과를 본 뒤 추가한 탐색적 baseline입니다.
- 모든 CI는 사용자 단위 cluster bootstrap(2000회, seed 42)이며, CI가 0을 포함하는 비교는 동등성의 입증이 아닙니다.

#### 10월 3주차 4~6번 요약
- **4번 코칭 판정 보류 (합성 시나리오)** — [`docs/coaching_definition.md`](docs/coaching_definition.md), [`docs/coaching_abstain_results.md`](docs/coaching_abstain_results.md): 80%/90% 구간(예측 ± 절대 잔차 분위수)의 하·상한이 같은 범주일 때만 판정하면 **보류율이 96.4~99.3%**(구간 폭 103~195초/km가 범주 폭 20~23초/km보다 훨씬 넓음)이고 보류가 코칭 품질 향상을 뜻하지 않습니다. 결과를 본 뒤 추가한 통제에서 판정된 윈도우(대부분 "앞서감")의 불일치율은 같은 윈도우의 상수 규칙과 대체로 구분되지 않았습니다.
- **5번 극단 세션 ↔ 윈도우** — [`docs/extreme_session_window_map.md`](docs/extreme_session_window_map.md): 극단 세션 826건(0.781%)은 평가 윈도우의 약 3~4%에 관여하고 제곱오차 상위 1% 윈도우가 SSE의 92~94%를 차지하며, 그 중 타깃이 극단인 윈도우가 59~84%입니다(**집계 단위가 달라 세션 비율과 윈도우 기여를 직접 비교할 수 없음**). 극단 세션의 분류는 병합 1.3%·정지 비율≥0.5 27.8%·1km 미만 29.2%·미분류 47.5%(중복 집계, GPS 오류·중복 흔적은 세션 표로 판정 불가). 인과 해석은 하지 않습니다.
- **6번 재현성** — [`docs/environment.md`](docs/environment.md), [`docs/sklearn_import_issue.md`](docs/sklearn_import_issue.md): `run_all.py`, 해시 키 캐시, 진단 줄의 `logs/` 분리, 환경·데이터·분할·하이퍼파라미터 해시 기록, `requirements.txt`, 가명화 예측값 내보내기(git 제외).

#### 코칭 평가 (합성 시나리오 — 실제 사용자 목표 기반 성능이 아님)

데이터에 사용자가 입력한 실제 목표가 없어 목표 비율(3/5/10%), 데드라인(8주, 민감도 4주), 카테고리 임계값(±3%, +10%)은 모두 결과를 보기 전에 고정한 합성 설정입니다. 판정 불일치율(실제 페이스로 판정한 카테고리와 다른 비율)은 median-5 제외 62~67% 수준이고, 주당 체크포인트 이동(약 2초/km)이 예측 오차(MAE 약 55~60초/km)보다 훨씬 작아 판정은 예측 오차와 러닝 간 변동에 좌우됩니다. 학습/이력 구간에서 정한 상수 규칙 대비 GBM/MLP는 cold-start에서 구분되지 않고 personalized에서 약 3.6~4.1%p 낮았습니다(`docs/coaching_results.md`). median-5 대비 감소폭은 현재 실력을 median-5로 정의한 시나리오의 구조 효과라 결과로 인용하지 않습니다.

### 10월 3주차 산출물

교수 피드백(10/12)에 따라 새 모델을 늘리지 않고 비교 조건과 코칭 평가의 의미를 고정한 주의 문서들입니다. 코칭 관련 결과는 모두 합성 시나리오 기준입니다.

| 문서 | 한 줄 설명 | 생성 명령 |
|---|---|---|
| [`docs/week3_predeclaration.md`](docs/week3_predeclaration.md) | 3주차 실험의 후보·지표·판정 기준을 결과 확인 전에 적은 사전 선언(10절은 다중 세션 설계) | 수기 작성 |
| [`docs/history_scope_table.md`](docs/history_scope_table.md) | 예측기별 사용 이력 범위 표와 cold-start 정의 | 수기 작성(코드 점검 기반) |
| [`docs/same_scope_comparison.md`](docs/same_scope_comparison.md) | 같은 입력 범위(최근 5회 / 전체 이력) 비교, 풀링·macro MAE, 사용자 단위 cluster bootstrap CI | `python run_all.py --only 31` |
| [`docs/coaching_definition.md`](docs/coaching_definition.md) | 합성 목표 코칭 판정 범주·분모·혼동행렬·다수 범주 baseline 정의 | 수기 작성(수치는 `--only 29`, `--only 32`의 결과 문서와 대응) |
| [`docs/coaching_abstain_results.md`](docs/coaching_abstain_results.md) | 불확실성 구간 기반 판정 보류 실험(보류율, 판정 사례 오류율, 포함률·폭) | `python run_all.py --only 32` |
| [`docs/extreme_session_window_map.md`](docs/extreme_session_window_map.md) | 극단 세션↔평가 윈도우 대응표, 사례 분류, 품질 기준 민감도 | `python run_all.py --only 33` |
| [`docs/multisession_coaching_design.md`](docs/multisession_coaching_design.md) | 다중 세션 집계 코칭 평가 설계와 가용성 점검(구현·평가 없음, 사용자 승인 대기) | `python run_all.py --only 34` |
| [`docs/environment.md`](docs/environment.md) | 패키지 버전, seed, 데이터·분할·하이퍼파라미터 해시, 실행 명령 | `python run_all.py --all` 중 자동 갱신 |
| [`docs/sklearn_import_issue.md`](docs/sklearn_import_issue.md) | sklearn 로드 오류 진단 기록(실행 시점이 포함되어 바이트 재현성 검증 대상이 아님) | 자동 갱신 |

전체 재생성은 `python run_all.py --all`(새 폴더에서 데이터 준비까지 포함해 약 3시간 31분, 재현 점검 측정값 — [`docs/repro_check_5km.md`](docs/repro_check_5km.md), 순서는 [`docs/pipeline_order.md`](docs/pipeline_order.md)), 일부만 다시 만들 때는 `--only 28,29`처럼 단계 번호를 쉼표로 이어 씁니다. 자세한 옵션은 아래 "재현 방법"을 참고하세요.

3주차 산출물의 알려진 한계:
- 코칭 결과는 합성 목표 기준이며 실제 코칭 효과나 목표 달성의 검증이 아닙니다. 판정 보류는 보류율이 96.4~99.3%로 높아 코칭 품질 향상을 뜻하지 않습니다.
- 유의성 표현은 윈도우 풀링 MAE 기준입니다. 사용자별 MAE 평균(macro)에서는 결론이 달라지는 조건이 있고(원인 미확인), CI가 0을 포함하는 비교는 동등성의 입증이 아닙니다.
- 결합 규칙 (d)를 비롯한 탐색적 baseline은 결과를 본 뒤 추가한 비교군이라 낙관 가능성이 있습니다.
- 다중 세션 집계는 설계와 표본 수 점검까지만 했고, 어떤 모델도 학습·평가하지 않았습니다. 타임존 정보가 없어 UTC 격자로 가정했고, 평가는 타깃 주에 러닝이 있었던 앵커로 조건부입니다.
- 극단 세션 분류에서 GPS 오류·중복 흔적은 세션 표만으로 판정할 수 없어 "미판정"으로 남겼습니다.

### 주요 한계

- **개선폭의 크기**: 통계적으로 유의해도 절대 개선폭은 2.5~3초/km(4~5%)로, 코칭 문구를 바꿀 만큼 실용적인지는 별개입니다.
- **극단 페이스 집중**: RMSE 비교는 상위 1% 오차 윈도우(주로 극단 페이스)에 좌우됩니다. 원인(GPS 이상치 vs 실제 휴식 포함 등)은 검증하지 않았습니다(추정/미확인).
- **cold-start 초보자 제외**: 세션 6개 미만 사용자는 평가에 들어오지 않아 가장 신규인 사용자 성능은 알 수 없습니다.
- **날씨/계획 거리 없음**: 이 정보가 성능 상한을 얼마나 낮추는지는 미확인입니다.
- **직접 구현 GBM과 sklearn 환경 이슈**: 이 환경에서 `sklearn.tree` 계열(HistGradientBoosting 등) import가 간헐적으로 실패하거나 성공해(Windows Application Control Policy로 추정, 원인 미확인) 재현성을 위해 numpy 직접 구현(`gbt_lib.py`)을 import 결과와 무관하게 고정 사용합니다. 실제 sklearn 구현과의 수치 차이는 직접 대조하지 못했습니다(미확인). 이 GBM은 결정적이라 시드 변동성 정보가 없으며 불확실성은 bootstrap CI로만 표현됩니다.
- **코칭은 합성 시나리오**: 실제 사용자의 목표 설정·반응은 관찰하지 않았고, 코칭 문구 품질은 평가하지 않았습니다.
- 입력 정보량이 성능의 병목일 수 있다는 것은 가설이며 직접 검증하지 않았습니다.

### 재현 방법

환경(검증한 버전, 자세한 기록과 데이터·분할·하이퍼파라미터 해시는 [`docs/environment.md`](docs/environment.md)): Python 3.14.7, numpy 2.5.3, pandas 3.0.6, scipy 1.18.1, torch 2.14.0 (CPU). **scikit-learn은 필요하지 않다**(진단 로그 전용; 설치돼 있어도 결과에 영향 없음).

```bash
pip install -r requirements.txt
# endomondoHR.json 을 프로젝트 루트에 둔다 (저장소에 포함되지 않음)
python 01_parse_run_sessions.py      # 러닝 세션 추출 -> data/
# 이어서 데이터 준비: python run_all.py --prep (01 → 03 → 08 → 16 → 17 → 02 → 04 → 06 → 10 → 18b → 18c → 24 → 21 → 23). 번호순이 아니다(02가 17의 산출물을 요구). 입출력 표: docs/pipeline_order.md
python run_all.py                    # 결과 문서 재생성: 27 → 28 → 29 → 31 → 32 (기본)
```

`run_all.py` 옵션과 소요 시간(재현 점검에서 새 폴더에 처음부터 실행한 Windows 11 PC 한 대의 측정값이며 참고용; 이전 표기는 기본 약 27분, 전체 약 48분):

| 명령 | 포함 단계 | 예상 소요 |
|---|---|---|
| `python run_all.py` | 27(MLP) 15.8분, 28(종합표) 2.7분, 29(코칭) 2.3분, 31(동일 입력 범위 비교), 32(판정 보류) | **약 111분**(재현 점검, 31번이 수정 전 오류로 약 90분 뒤 실패한 시간 포함). 31번 수정 뒤 원본 저장소에서 31 11.3분 + 32 2.5분 = 13.8분 |
| `python run_all.py --all` | 위 + 25(트리) 39.3분, 30 0.1분, 33 1.3분, 35~41(5km 점검·train 내부 비교; 41번 16.0분), 42(최종 평가, flag가 없을 때만 1회) 1.2분, 43~45 1.3분 | 데이터 준비 포함 **전체 약 3시간 31분**(재현 점검 합계) |
| `python run_all.py --only 28,29` | 지정한 단계만(순서는 고정 순서 유지) | 단계별 합 |
| `python run_all.py --check` | 각 단계 후 결과 문서를 git HEAD 문서와 대조(IDENTICAL / 진단 줄만 다름 / 텍스트만 다름 / 숫자 변경) | — |
| `python run_all.py --repeat 2` | 같은 실행을 2회 반복하고 `docs/` 전체가 바이트 단위로 같은지 확인 | 2배 |
| `python run_all.py --save-predictions` | 31번이 `data/predictions/`에 평가 행별 예측값 저장(사용자·세션 ID는 고정 salt 해시, **git 제외**, 파일별 sha256은 `docs/environment.md`) | — |

- 27번이 저장하는 `docs/mlp_selected_hyperparams.json`(하이퍼파라미터만)을 28·29·31·32·33번이 읽습니다. `run_all.py`는 이 의존을 확인하고 27번 이후 JSON 해시가 바뀌면 중단합니다. 29번의 예측 캐시는 레포 밖에 두며, 관련 스크립트·`gbt_lib`·`ridge_lib`·JSON·데이터 파일의 해시가 하나라도 다르면 자동으로 재계산합니다.
- 메인 분석은 `data/run_sessions_deduped_merged.pkl`(중복 제거 → 병합 적용) 기준이며 각 스크립트가 시작 시 세션/사용자 수를 assert로 검증합니다(`config.py`).
- 스크립트 번호 중 12, 26은 없습니다(결번). 정확한 실행 의존 순서는 각 스크립트 docstring을 기준으로 하고, 이 README에 적은 순서는 요약입니다.
- Windows에서 한글 출력/파일을 다룰 때 `python -X utf8 스크립트.py` 사용을 권장합니다(`run_all.py`는 자동 적용).
- **Ridge / GroupKFold / 표준화는 항상 `ridge_lib.py`(numpy), GBM은 `gbt_lib.py`, MLP는 torch**입니다. sklearn import 진단은 문서 본문이 아니라 `logs/sklearn_diagnostics.log`(git 제외)에 기록하고, 오류 기록은 [`docs/sklearn_import_issue.md`](docs/sklearn_import_issue.md)에 있습니다(24회 시도 중 1회 `sklearn.tree` 계열에서 `DLL load failed` 재현, 경로는 마스킹).
- 같은 명령을 서로 다른 디렉터리에서 두 번 전체 실행(`--all`)했을 때 `docs/`의 20개 파일(시점이 들어가는 `sklearn_import_issue.md` 제외)과 예측값 CSV가 바이트 단위로 같음을 확인했습니다.
- 데이터 캐시(`data/`)는 원본에서 다시 만들 수 있는 파생 데이터라 커밋하지 않습니다.
- **감사 대응표/샘플 CSV(`docs/merge_audit/`)는 저장소에 포함하지 않으며(원본 파생 사용자·세션 ID 목록), `13_merge_audit.py`, `14_overlap_exclusion_audit.py`, `16_duplicate_dedup.py` 실행으로 재생성할 수 있습니다.** 극단 세션 ↔ 윈도우 세션 단위 대응표(`33_extreme_session_map.py`)도 `data/`에만 저장합니다.

### 저장소 구성

- `config.py` 경로·상수·메인 데이터 검증 / `gbt_lib.py` numpy GBM / `ridge_lib.py` numpy Ridge / `coaching_lib.py` 코칭 모듈 / `run_all.py` 결과 재생성 실행기 / `env_tools.py` 환경 기록·진단 도구
- `NN_*.py` 단계별 스크립트 / `docs/` 단계별 결과·감사 문서 / `CLAUDE.md` 작업 규칙

### 라이선스

이 저장소의 코드는 자유롭게 참고 가능합니다. 단, FitRec 데이터셋은 별도 라이선스(academic use only)를 따르므로 원본 출처에서 직접 다운로드해 사용해야 하며, 데이터와 그 파생 데이터의 재배포는 금지됩니다.
