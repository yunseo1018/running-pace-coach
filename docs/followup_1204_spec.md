# 12/4 수정 사양: 입력 부족 안내문 숫자 검사 오류 (구현 전에 고정)

작성: 2026-12-04, 구현 전. 예측 계산·자격 규칙·문구 의미는 바꾸지 않는다(표시 검사 오류 수정, 예측·자격 규칙 불변).

## 1. 발견

11/23·11/30 기준 시점의 입력 부족 줄을 저장하려고 `demo/coach_demo.py`를 실행하자 두 날짜 모두 `ValueError`(종료 코드 2)로 끝났고 로그에는 아무것도 쓰이지 않았다.
원인: `check_numbers`(입력 부족 분기)가 안내문 속 숫자를 `res["ints"]`(계산값)와 `TEMPLATE_INTS`(= 4, 5, 7, 28, 80, 000)에 있는 값으로만 허용한다. 안내문 끝의 고정 문구("해결: … 5km 기록 1회 이상 …")의 "1"은 `assess`가 유효 5km가 없을 때만 계산값 집합에 `"1"`을 넣는다. 그래서 "달리기 횟수만 부족하고 유효 5km는 충족"인 경우에만 "1"이 허용 집합에 없어 오류가 난다.
이 경우를 지키는 테스트가 없었다. 71번(`scripts/71_model_preds_log.py`)은 `check_numbers`가 있는 `run_full` 경로를 거치지 않고 `load_sessions`·`assess`를 직접 부르므로 같은 오류가 나지 않는다(B2 줄이 있어야 연결되므로 간접적으로만 영향을 받는다).

## 2. 수정 (최소)

1. 자격 규칙 상수에 `MIN_VALID_5KM = 1`을 추가한다(현재 규칙의 값 그대로; 자격 판정은 `not valid_win`이며 판정 식은 바꾸지 않는다).
2. 입력 부족 안내문의 고정 문구 숫자를 자격 규칙 상수에서 가져와 허용한다: `RULE_INTS = {MIN_RUNS, MIN_VALID_5KM, WIN_DAYS}`의 문자열. `TEMPLATE_INTS`에 "1"을 넣지 않는다.
3. 시연 결론 문구(`format_report`)를 통일한다: "이번 cold-start 평가에서 복잡한 모델의 B2 대비 개선을 확인하지 못해 평균 회귀 규칙(B2)을 사용합니다." 근거 표기(`docs/final_results_5km.md`)는 유지한다. 문구의 "B2"의 숫자 2는 고정 문구이므로 이 문구를 상수 `CONCLUSION_LINE`으로 두고 숫자 검사에서 이 상수만 제외하며, 문구가 출력에 있는지는 `expect`에 넣어 확인한다. 의미는 CLAUDE.md·README의 통일 문구와 같다(동등·무효 입증 아님).
4. 예시 출력(`demo/examples/*.full.txt`, 요약 화면 .out.txt), `docs/demo_screen_spec.md`·`docs/demo_cases.md`·README는 문구가 바뀐 줄만 다시 만든다(스크립트 `make_examples.py`, `make_demo_cases.py`, `46_fill_readme.py`).

## 3. 테스트 (실패 재현부터)

- 새 테스트 1: 달리기 횟수만 부족(직전 28일 달리기 2회, 그중 유효 5km 1회 포함) → 수정 전 `ValueError`, 수정 후 입력 부족 안내문 출력과 `check_numbers` 통과.
- 새 테스트 2: 허용 숫자가 자격 규칙 상수에서 오고(상수 값을 바꾸면 허용 값도 따라 바뀜), `TEMPLATE_INTS`에 "1"이 없음을 확인.
- 새 테스트 3: 결론 문구가 출력에 있고, 금지 표현(`FB_FORBIDDEN`과 "개선됨"류 단정, "무효", "동등함" 등)이 없음. 구 문구가 없음.
- 71번 테스트 1개: 같은 입력(달리기 횟수만 부족, 5km 충족)에서 71번이 오류 없이 "입력 부족(자격 미달: …)" 줄을 만든다.

## 4. 회귀 확인 (수정 전 값을 먼저 저장)

- 과거 예측 가능 시점 21개의 상태·예측값·범위·정답 연결이 수정 전과 같음(문구 줄 변경분 제외).
- `demo/make_demo_cases.py --check`, `scripts/46_fill_readme.py --check`는 문구 변경분을 반영한 뒤 일치.
- 테스트 전부 통과(수정 전: test_coach_demo 78, test_state_transitions 11, test_model_preds_log 5, test_import_apple_health 11, test_preprocess_parity 5).

## 5. 저장 (수정·푸시 뒤)

`runs.20261204.mine.csv`로 11/23 → 11/30 순서, 각각 B2(`coach_demo.py --log`) 먼저, 그다음 71번(`--b2-log`). 줄에 실제 저장 시각(`created_at`류)과 새 `code_commit`이 기록되는지 확인한다. 두 기준 시점은 각각 달리기 2회라 입력 부족이 예상된다(예측 저장이 아니라 입력 부족 줄 저장).

## 6. 재동결

수정 푸시 이후 12/7 결과 연결이 끝날 때까지 `demo/import_apple_health.py`·`demo/coach_demo.py`·`scripts/71_model_preds_log.py`를 다시 동결한다(CLAUDE.md에 기록). 12/7 B2·모델 저장은 `--asof 2026-12-07T00:00:00`이 실제 UTC 12/7 00:00(KST 12/7 09:00) 이후에만 실행된다(미래 시점 거부).
