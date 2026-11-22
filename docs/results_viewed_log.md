# 결과 열람 기록 (results viewed log)

목적: 어떤 자료에서 어떤 **성능 결과**를 이미 봤는지 남겨, 이후 사전 선언·모델 선택·최종 확인이 열람한 자료에 오염되지 않았는지 따질 근거로 쓴다.
작성: 10월 5주차(학기 9주차). 작성 근거는 저장소 문서(`docs/`)와 커밋 이력이며, 아래 표에 없는 열람은 **확인 불가**다(대화 중 임시 출력 등). 새 열람이 생기면 이 표에 추가한다.

## 1. 새 타깃(5km 기록 변화)

| 항목 | 상태 |
|---|---|
| 5km 완주 시간, 기록 변화량(미래 − 직전), 5km 페이스의 분포·평균·모델 오차 | **어떤 자료에서도 계산·열람하지 않았다.** 근거: `docs/week4_data_audit.md`·`docs/week5_target_check.md`는 개수와 가능 여부만 싣고(스크립트가 5km 도달 시각 자체를 계산·저장하지 않음), `docs/week4_predeclaration_5km.md`는 결과 열람 없는 초안이다. |
| 새 타깃에 대한 baseline·모델 점수 | 없음(미실행). |
| 개수 점검(열람함) | 5km 세션 수, 기준 시점 수, 사용자당 개수 분포, 공백 구간별 쌍 수, 기준 시점 이동별 개수, 점 간 시간 간격(타임스탬프 간격이며 기록 시간이 아님). 사전 선언 항목(D1·D8 등)의 선택지 근거로 쓰인 것은 개수뿐이다. |

## 2. 이전 과제(세션 단위 다음 러닝 평균 페이스 예측)에서 이미 본 결과

이 과제는 타깃이 다르지만 **같은 사용자 집단**에서 나왔고, 아래 결과를 이미 열람했다. 새 과제의 "최종 확인용 자료"를 정할 때 이 사실을 감안한다.

| 자료 | 열람한 결과 | 근거 문서 |
|---|---|---|
| cold-start test 사용자(분할 파일 기준 150명, 6세션 이상 149명; 평가 윈도우 21,977개) | median-5, 이력 기반 baseline, Ridge, GBM(직접 구현), MLP의 MAE·RMSE, 사용자 단위 bootstrap CI, 사용자별 MAE 분포, history 길이별·거리 구간별(사후)·페이스 구간별 세분화, 코칭 판정 불일치율, 극단 세션 민감도 | `docs/baseline_results.md`, `docs/ridge_results.md`, `docs/tree_results.md`, `docs/mlp_results.md`, `docs/model_comparison.md`, `docs/same_scope_comparison.md`, `docs/coaching_results.md`, `docs/coaching_abstain_results.md`, `docs/extreme_session_window_map.md` |
| cold-start train 사용자(598명; 학습 윈도우 79,669개) | 모델 선택용 사용자 단위 GroupKFold CV 점수와 선택된 하이퍼파라미터(`docs/mlp_selected_hyperparams.json`) | `docs/ridge_results.md`, `docs/tree_results.md`, `docs/mlp_results.md`, `docs/model_comparison.md` |
| personalized 평가(742명; 사용자별 시간 80/20, hold-out 윈도우 20,628개) | 같은 모델들의 hold-out MAE·RMSE, bootstrap CI, 코칭 불일치율 | 위와 같음 |
| 분할 재정의 전후 | 분할기 변경(`ridge_lib` GroupKFold 고정) 전후 MLP cold-start 수치 | `docs/mlp_results.md` 6절 |
| 다중 세션 집계(28일 입력 → 다음 7일) | **가용성 개수만**(기준 시점 수·사용자 수). 모델 학습·baseline 오차는 계산하지 않았다. | `docs/multisession_coaching_design.md`, `34_multisession_availability.py` |

## 3. 분할 사용자 집합과 새 과제의 관계 (결정 대기)

- 새 과제의 cold-start 분할은 기존 분할 파일(`data/train_user_ids.txt` 598명, `data/test_user_ids.txt` 150명)을 재사용할 계획이다. 이 test 사용자들의 **이전 과제 결과는 이미 열람**했으므로, 새 과제의 테스트가 "열람 전 자료"는 아니다. 단 새 타깃의 값은 열람하지 않았다.
- 새 과제용 **최종 확인용 자료**(결과 열람 없이 마지막에 한 번만 평가하는 자료)를 따로 둘지, 둔다면 방식(예: 새로 분리한 사용자 집합, 마지막 시간 구간 등)은 **결정 대기**이며 정해지지 않았다. 5km 평가 대상 사용자 수가 작아(`docs/week4_data_audit.md`: 전체 470명, test 91명) 추가 분리하면 표본이 더 줄어드는 비용이 있다.
- 11/15 테스트 1회 계획(`CLAUDE.md` 일정)은 위 결정이 정해진 뒤 확정한다.

## 4. 기록 규칙
- 새 결과를 열람하면 날짜·자료·열람한 지표를 이 표에 추가한다. 열람한 뒤에는 그 자료로 모델·기준치·판정 기준을 바꾸지 않는다(바꾸면 "탐색적 변경"으로 표기).
- 테스트 점수로 모델을 선택하지 않는다.

## 5. 갱신: 5km 과제 열람 (10월 5주차, 사전 선언 확정 이후)

| 열람한 자료 | 열람한 결과 | 근거 |
|---|---|---|
| train 사용자 평가 대상(1,720개·278명) | 정답 y의 요약(개수, 중앙값, 25/75% 분위, 개선/변화 없음/악화 비율), 기준치 B0~B2의 사용자 평균 MAE·풀링 MAE·방향 일치율, 쌍대 차이, B2 계수(GroupKFold 폴드별) — 커밋 337e6d9 | `docs/baseline_results_train.md` |
| test·분할 밖 사용자 | **개수만.** 5km 후보의 극단 여부(T5 > 5,000초) 판정을 위해 T5를 임시 계산한 뒤 값은 폐기했고(저장·출력·열람 없음), 정답 y는 계산하지 않았다. | `docs/dataset_counts_5km.md` 5절, `docs/predeclaration_5km_addendum.md` 8항 |

- 3절의 "최종 확인용 자료" 결정은 `docs/predeclaration_5km_final.md` 20항으로 확정됨(기존 test 그대로 사용).
- train 내부 모델 비교(Ridge·GBM·MLP × 입력 3종)의 폴드 밖 사용자 평균 MAE·풀링 MAE·방향 일치율, 모델(기본) − B2 및 추가 입력 − 기본 쌍대 차이, 격자 전체 점수를 열람했다(`docs/model_cv_results_5km.md`, 사전 선언 보충 9fb0d8f 이후). test는 사용하지 않았다.
- E-MLP(탐색적, 평가 동결 f1857fb 이후)의 train 내부 폴드 밖 결과(사용자 평균 MAE·풀링 MAE·방향 일치율, E-MLP − B2 및 − 기존 MLP 차이, 선택 에폭 분포)를 열람했다(`docs/model_cv_results_5km.md` 7절). test는 사용하지 않았다.

## 6. test·personalized 1회 평가 실행 (평가 동결 `freeze-5km-v1`, f1857fb 이후)

- 실행: `42_final_eval_5km.py`를 동결된 방법·목록 그대로 1회 실행(실행 전 dry-run은 test 정답 없이 train 사용자만 사용). 결과 커밋 `49c02f8`, 결과 문서 `docs/final_results_5km.md`. 재실행 방지 표식 파일 생성.
- 열람한 자료: cold-start test 평가 대상(352개·71명)의 정답 y 요약과 모든 방법의 지표, personalized 평가 대상(442개·250명, test 사용자 78개 포함)의 같은 지표. 이 시점부터 test의 정답 y와 T5는 결과를 본 자료다.
- 이후 이 두 평가 자료로 모델·설정·정의를 바꾸지 않는다. 추가 분석은 모두 "사후 분석"으로 표시한다.

## 7. 사후 분석·민감도 열람 (49c02f8 이후, 사양 49b5f2b)

- 같은 사람 안 분석·공백 코호트(`docs/within_person_results_5km.md`, 사후 분석)와 사전 지정 민감도 S1~S5(`docs/sensitivity_results_5km.md`)를 실행·열람했다. 두 평가 자료(test·personalized)의 정답을 본 뒤의 분석이므로 이 결과로 주 결론(49c02f8)·모델·설정을 바꾸지 않는다.

## 8. 사후 탐색 사양 고정 (상대 심박)

- 결과 미열람 상태에서 사양 고정: 기준 기록 세션의 상대 심박 r과 y의 관계·계수·r의 분포는 계산하지 않았고 `docs/posthoc_spec_hr_5km.md`로 분석 전에 고정했다(열람한 것은 5km 세션 heart_rate 점 값의 품질 집계뿐).
- 사양 고정 커밋 이후 실행·열람: `docs/posthoc_spec_hr_5km.md`(커밋 9d2efda) 고정 뒤 `scripts/47_hr_posthoc_5km.py`를 실행하고 `docs/hr_posthoc_results_5km.md`(r의 분포, 주·보조 모형 계수와 CI)를 열람했다. 사후 탐색이며 주 결론(49c02f8)·시연 예측식·사양을 이 결과로 바꾸지 않는다.
- 사양 고정 커밋 이후 실행·열람(사용자별 짝지은 오차 차이): `docs/posthoc_spec_paired_5km.md`(커밋 99950af) 고정 뒤 `scripts/49_paired_user_diff_5km.py`를 실행하고 `docs/paired_user_diff_5km.md`를 열람했다. 49c02f8 저장 예측값만 사용한 사후 탐색이며 주 결론·모델·정의·시연 예측식을 바꾸지 않는다.
- 표본 감소 표(`docs/sample_reduction_5km.md`, `scripts/48_sample_reduction_5km.py`)는 평가 대상 개수와 사용자 수만 센 것이며 기록 변화(초)·T5 값의 분포는 계산하지 않았다.
- 보간 간격 집계(`docs/sample_reduction_5km.md` 3절, `scripts/50_interp_gap_5km.py`): 평가 대상의 기준 기록·정답 세션에서 보간에 쓴 두 점의 시간·거리 간격만 집계했다. 기록 변화(초)·T5 값의 분포는 계산하지 않았다.
- 사양 고정 커밋 이후 실행·열람(예측 범위 보정): `docs/interval_calibration_spec_5km.md`(커밋 76b5922) 고정 뒤 `scripts/55_interval_calibration_5km.py`를 실행하고 `docs/interval_calibration_5km.md`(cold-start test·personalized 포함률·폭·사용자별 분포)를 열람했다. test는 이미 열람한 자료이므로 탐색 결과이며, 범위 규칙은 train 폴드 밖 잔차로만 정했고 결과로 바꾸지 않았다.
- 사양 고정 커밋 이후 실행·열람(B2 실패 지점 층별 점검): `docs/posthoc_spec_b2_failure_5km.md`(커밋 f5ba594) 고정 뒤 `scripts/56_b2_failure_5km.py`를 실행하고 `docs/b2_failure_5km.md`(train 폴드 밖 층별 결과, test cold-start 탐색 결과)를 열람했다. 사후 분석이며 층 정의는 결과로 바꾸지 않았고 시연 규칙(B2 식·파라미터·범위·문구)도 바꾸지 않는다.
- 분할 불일치 확인(11/9, 읽기 전용, `scripts/58_interval_by_condition_5km.py` 4절): personalized 평가 442건 중 364건이 시연 a·b와 범위를 만든 train 1,720건에 포함됨을 확인했다. personalized 포함률(77.8%)은 독립 평가가 아니므로 주 결과로 쓰지 않는다. 새로 계산하지 않았다.
- 사양 고정 후 실행(최근 기간 기준치 B2r): `docs/posthoc_spec_recent_m.md`(커밋 5f3be15) 고정 뒤 `scripts/60_recent_m_5km.py`를 실행하고 `docs/recent_m_5km.md`(개발 9개 후보 표, 선택 설정, B2 대비 (a)~(c), test cold-start 탐색 결과)를 열람했다. test는 선택에 쓰지 않았으나 이미 열람한 자료의 탐색 결과이며, 시연과 기존 결론은 바꾸지 않았다.
- 자료 겹침 영향 범위 점검(11/16, 읽기 전용, `scripts/63_overlap_audit.py`, `docs/overlap_audit.md`): 단계별 행·사용자·세션 겹침 개수와 personalized 시각 검사, 78행의 대표성(정답 변화량·t·과거 5km 개수 분포의 집계)을 열람했다. 결과 숫자·모형·범위·시연 규칙은 바꾸지 않았고 표기 규칙만 CLAUDE.md에 반영했다.
- 11/17(읽기 전용·집계만): cold-start 시험 열람·변경 이력 감사(`docs/test_viewing_audit.md`; 문서와 git log만 사용, 새 계산 없음)와 거리 차이 표시 점검(`docs/distance_diff_display_results.md`, `scripts/69`·`70`; 내 애플워치 기록 한 사람의 CSV·과거 예측 21개 시점·두 ZIP의 집계)을 열람했다. 결과 숫자·모형·범위·시연 규칙은 바꾸지 않았다.
- 11/22(사양 `docs/followup_1122_spec.md` 고정 후 실행): `scripts/71_model_preds_log.py`가 동결 설정 Ridge·GBM·MLP를 다시 적합해 test 352개 예측이 49c02f8 저장 예측과 같은지(최대 절대 차이)만 확인했다(새 지표·표를 만들지 않음). 내 기록 과거 21개 시점 중 모델 입력을 만들 수 있는 시점 수와 사유 집계, 표시 기록 시점별 추적(`scripts/72_flag_trace.py`)을 열람했다(한 사람의 기록 집계). 결과 숫자·모형·범위·시연 규칙은 바꾸지 않았다.
