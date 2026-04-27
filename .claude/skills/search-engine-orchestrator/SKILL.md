---
name: search-engine-orchestrator
description: "하이브리드 검색 엔진(Python, TF-IDF + sentence-transformers) 프로젝트의 에이전트 팀을 조율하는 오케스트레이터. 신규 리트리벌 기능 추가(BM25, reranker, 캐싱, 인덱싱), 검색 품질 개선, 알파 튜닝, 벤치마크, 리팩터링, 통합 검증 요청 시 반드시 사용. 후속 작업: 이전 결과 수정/보완/재실행/업데이트/부분 재평가/회귀 점검/설계 재검토도 반드시 이 스킬로 처리. 단순 개념 질문(예: 'MRR이 뭐야')은 직접 응답 가능."
---

# Search Engine Orchestrator

하이브리드 검색 엔진 프로젝트의 에이전트 팀을 조율하여 설계 → 구현 → 평가 → 통합 검증을 수행하는 상위 스킬.

## 실행 모드: 에이전트 팀 (기본)

4명의 에이전트가 `TeamCreate`로 구성되어 `SendMessage`와 공유 작업 목록으로 자체 조율한다. 설계자↔구현자↔평가자↔QA 사이 실시간 피드백이 품질의 핵심 동력.

## 에이전트 구성

| 팀원 | 에이전트 타입 | 역할 | 주 스킬 | 주 출력 |
|------|-------------|------|---------|--------|
| search-architect | 커스텀 `search-architect` | 설계, 알고리즘 선택 | `retrieval-algorithm-design` | `_workspace/01_architect_design.md` |
| python-implementer | 커스텀 `python-implementer` | 코드 작성/수정 | `search-code-conventions` | 수정된 소스 + `_workspace/02_implementer_summary.md` |
| retrieval-evaluator | 커스텀 `retrieval-evaluator` | IR 지표 측정 | `retrieval-quality-eval` | `_workspace/03_evaluator_report.md` |
| qa-integrator | 커스텀 `qa-integrator` | 경계면 정합성 검증 | `search-integration-qa` | `_workspace/04_qa_report.md` |

모든 에이전트는 `model: "opus"`로 호출.

## 워크플로우

### Phase 0: 컨텍스트 확인 (후속 작업 지원)

1. `_workspace/` 디렉토리 존재 확인
2. 실행 모드 결정:
   - **미존재** → 초기 실행. Phase 1 진행
   - **존재 + 부분 수정 요청** (예: "alpha만 다시 튜닝") → 부분 재실행. 해당 에이전트만 재호출, 이전 산출물을 입력 컨텍스트로 전달
   - **존재 + 새 기능 요청** → 새 실행. 기존 `_workspace/`를 `_workspace_{YYYYMMDD_HHMMSS}/`로 이동, Phase 1 진행
3. 부분 재실행 시: 재호출되는 에이전트에게 이전 산출물 경로와 사용자 피드백을 함께 전달

### Phase 1: 요청 분석 및 준비

1. 사용자 요청을 읽고 작업 유형 식별:
   - **설계 필요** (신규 알고리즘, 구조 변경) → 전체 팀
   - **순수 구현** (architect 산출물 이미 있음) → implementer부터 시작
   - **평가만** (코드 변경 없음, 알파 튜닝/벤치마크) → evaluator만
   - **QA만** (통합 점검) → qa-integrator만
2. `_workspace/` 디렉토리 생성 (초기 실행)
3. 사용자 입력을 `_workspace/00_input.md`에 저장 (재현성)

### Phase 2: 팀 구성

```
TeamCreate(
  team_name: "search-engine-team",
  members: [
    {
      name: "architect",
      agent_type: "search-architect",
      model: "opus",
      prompt: "당신은 search-architect입니다. _workspace/00_input.md를 읽고 retrieval-algorithm-design 스킬을 참조하여 _workspace/01_architect_design.md를 작성하세요. 이전 산출물이 있으면 읽고 피드백 반영."
    },
    {
      name: "implementer",
      agent_type: "python-implementer",
      model: "opus",
      prompt: "당신은 python-implementer입니다. _workspace/01_architect_design.md 대기 → 수신 시 search-code-conventions를 참조하여 소스 수정 + _workspace/02_implementer_summary.md 작성."
    },
    {
      name: "evaluator",
      agent_type: "retrieval-evaluator",
      model: "opus",
      prompt: "당신은 retrieval-evaluator입니다. _workspace/02_implementer_summary.md 대기 → 수신 시 retrieval-quality-eval를 참조하여 평가셋 구성 → 측정 → _workspace/03_evaluator_report.md + _workspace/03_eval_dataset.json 작성."
    },
    {
      name: "qa",
      agent_type: "qa-integrator",
      model: "opus",
      prompt: "당신은 qa-integrator입니다. implementer가 모듈 수정을 완료할 때마다(점진적 QA) search-integration-qa를 참조하여 경계면 검증 → _workspace/04_qa_report.md 누적 기록."
    }
  ]
)
```

**작업 등록:**

```
TaskCreate(tasks: [
  { title: "설계 문서 작성", assignee: "architect" },
  { title: "소스 구현", assignee: "implementer", depends_on: ["설계 문서 작성"] },
  { title: "점진적 QA (모듈별)", assignee: "qa", depends_on: ["소스 구현"] },
  { title: "품질 평가", assignee: "evaluator", depends_on: ["소스 구현", "점진적 QA (모듈별)"] },
  { title: "최종 통합 QA", assignee: "qa", depends_on: ["품질 평가"] }
])
```

Phase 1에서 식별한 작업 유형이 좁으면 해당 작업만 등록 (예: "평가만"이면 evaluator 작업만).

### Phase 3: 팀 자체 조율

팀원들은 공유 작업 목록에서 작업을 claim하여 수행한다. 주요 통신 패턴:

- **architect → implementer**: 설계 완료 시 SendMessage로 "설계 완료, 01 파일 확인" 알림
- **implementer → evaluator**: 구현 완료 시 "API 진입점: X, 테스트 쿼리 예시: Y" 알림
- **implementer → qa**: 모듈 수정마다 "모듈 X 수정 완료" 알림 (점진적 QA 트리거)
- **evaluator → architect**: 지표 목표 미달 시 "재설계 필요" 피드백
- **qa → implementer**: 버그 발견 시 재현 포함 리포트
- **모두 → 리더**: 유휴 상태 진입 시 자동 알림

리더(오케스트레이터)는 모니터링에 집중하며, 팀원이 막혔을 때만 개입한다.

### Phase 4: 결과 통합 및 최종 보고

1. 모든 작업이 완료 상태인지 TaskGet으로 확인
2. 각 산출물 Read:
   - `_workspace/01_architect_design.md`
   - `_workspace/02_implementer_summary.md`
   - `_workspace/03_evaluator_report.md`
   - `_workspace/04_qa_report.md`
3. 최종 요약 보고서 생성: `_workspace/FINAL_SUMMARY.md`
   - 요청 → 설계 결정 → 변경 파일 → 품질 지표 변화 → QA 결과
4. 사용자에게 핵심 결과 + 산출물 경로 전달

### Phase 5: 정리 및 피드백

1. `TeamDelete`로 팀 정리
2. `_workspace/` 보존 (다음 부분 재실행을 위해 삭제 금지)
3. 사용자에게 피드백 요청: "결과에서 개선할 부분이나 팀 구성에 바꾸고 싶은 점이 있나요?"
4. 피드백 수신 시 Phase 7(하네스 진화) 트리거 — 해당 에이전트/스킬/CLAUDE.md 갱신

## 데이터 흐름

```
[사용자] → _workspace/00_input.md
              ↓
[architect] → 01_architect_design.md ──┐
              ↓                         │
[implementer] → (소스 수정)              ├── SendMessage 루프
              → 02_implementer_summary  │
              ↓                         │
[qa] ← 점진적 QA ← 모듈 수정마다 ────────┘
    → 04_qa_report.md
              ↓
[evaluator] → 03_evaluator_report.md
              → 03_eval_dataset.json
              ↓
[리더] → FINAL_SUMMARY.md
```

## 에러 핸들링

| 상황 | 전략 |
|------|------|
| architect가 요구사항 불명확으로 막힘 | 리더가 SendMessage로 사용자 질문 중계 |
| implementer가 설계 구현 불가 판단 | SendMessage로 architect에게 돌려보냄. 1회 왕복 후 사용자에게 에스컬레이션 |
| evaluator가 목표 미달 리포트 | architect에게 재설계 요청 작업 등록. 재시도 최대 2회. |
| qa가 HIGH 이슈 발견 | implementer에게 즉시 수정 작업 등록. 수정 전에 evaluator는 대기. |
| 팀원 1명 실패 | 1회 재시작. 재실패 시 해당 단계 미수행 상태로 최종 보고서에 명시 |
| 과반 실패 | 사용자에게 알리고 진행 여부 확인 |
| 모델 다운로드 타임아웃 | 코드 결함 아님 — 사용자에게 네트워크/캐시 확인 요청 |

## 팀 크기 및 작업 수

이 팀은 4명. 세부 작업은 팀원당 4~6개가 적정.

작은 요청(예: "alpha 기본값 변경")은 팀 전체 호출이 과함. Phase 1에서 필요한 에이전트만 골라 단일/이중 에이전트로 진행.

## 테스트 시나리오

### 정상 흐름

1. 사용자: "BM25 리트리버를 추가하고 기존 TF-IDF와 비교해줘"
2. Phase 0: `_workspace/` 미존재 → 초기 실행
3. Phase 1: 설계+구현+평가+QA 전체 필요
4. Phase 2: 4인 팀 구성, 5개 작업 등록
5. Phase 3:
   - architect: BM25 추가 설계 (rank_bm25 라이브러리 사용, [keyword_search.py](keyword_search.py) 옆에 새 `bm25_search.py`)
   - implementer: 구현 + requirements 업데이트
   - qa: import·shape 점진 검증
   - evaluator: TF-IDF vs BM25 vs 각각의 하이브리드 지표 비교
6. Phase 4: FINAL_SUMMARY.md 생성
7. 기대 산출물: `bm25_search.py` 신규, `_workspace/*`, 지표 비교표

### 에러 흐름

1. Phase 3에서 implementer가 의존성 추가 실패
2. implementer가 리더에게 SendMessage로 보고
3. 리더가 사용자에게 네트워크·proxy 확인 요청
4. 사용자 해결 후 작업 재개
5. 재개 실패 시 BM25 추가 미수행 상태로 FINAL_SUMMARY에 명시

### 부분 재실행 흐름

1. 사용자: "alpha 값을 다시 튜닝해줘, 이번엔 0.05 단위로"
2. Phase 0: `_workspace/` 존재 + 부분 수정 요청 → 부분 재실행
3. Phase 1: evaluator만 필요
4. Phase 2: 단일 에이전트(evaluator) 호출 (팀 구성 생략 가능)
5. evaluator가 기존 `_workspace/03_eval_dataset.json`을 재사용하여 세밀 스윕
6. `_workspace/03_evaluator_report.md` 갱신 (이전본은 `.prev` 백업)

## 후속 작업 키워드

description의 후속 키워드는 다음 의도를 커버한다:
- "이 결과 다시 해줘" / "업데이트" / "보완"
- "alpha만 다시" / "평가만 다시"
- "이전 결과 기반으로 개선"
- "회귀 검사" / "지표가 떨어졌는지"
- "이 설계 재검토"

이 중 하나가 포함된 요청은 반드시 이 스킬로 진입.
