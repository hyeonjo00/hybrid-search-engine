---
name: search-integration-qa
description: "검색 엔진 모듈 경계(preprocess/keyword/semantic/hybrid) 통합 정합성 검증 가이드. API shape 교차 비교, import 그래프, 타입 계약, requirements 정합성, main.py 스모크 테스트 체크리스트 제공. qa-integrator 에이전트가 각 모듈 수정 직후 점진적으로 사용. 경계면 버그/import 오류/API 불일치 점검 요청 시 반드시 참조."
---

# Search Integration QA

모듈 간 경계면 정합성을 검증하는 QA 체크리스트. `qa-integrator` 에이전트의 주 참고 문서.

## QA의 본질

**파일이 존재한다 ≠ 통합이 된다.** 많은 버그는 "각 모듈은 완벽하지만 사이에서 깨지는" 형태다. 이 스킬은 그 사이를 검증한다.

## 점진적 QA 원칙

- implementer가 모듈 수정을 완료할 때마다 즉시 해당 범위 재검증
- 전체 완료 후 "1회 대검증"은 회귀 누적 위험
- 각 수정 직후: (1) 해당 모듈 import, (2) 공개 API shape, (3) 데모 실행 세 가지만 10초 내 돌릴 수 있어야 함

## 체크리스트

### 1. Import 그래프

- [ ] 각 파일을 `python -c "import X"` 로 단독 import 성공
- [ ] 순환 import 없음 (상위 → 하위만)
- [ ] `__init__.py` 필요 여부 (현재 프로젝트는 flat 구조로 불필요)
- [ ] 상대/절대 import 혼용 없음
- [ ] sys.path 가정 없이 프로젝트 루트에서 `python main.py` 성공

### 2. 공개 API shape 교차 비교

한쪽에서 반환하는 타입과 다른 쪽에서 기대하는 타입을 **실제로 두 파일을 읽어** 비교.

예시 매트릭스:

| 생산자 | 소비자 | 검증 |
|--------|--------|------|
| [KeywordSearcher.score](keyword_search.py) | [HybridSearcher.search](hybrid_search.py) | `np.ndarray` shape `(n_docs,)` |
| [SemanticSearcher.score](semantic_search.py) | [HybridSearcher.search](hybrid_search.py) | 동일 |
| [HybridSearcher.search](hybrid_search.py) returns `List[SearchResult]` | [main.py](main.py) `_render` | `r.score`, `r.keyword_score`, `r.semantic_score`, `r.index`, `r.document` 필드명 일치 |
| [SearchResult](hybrid_search.py) 필드명 | 모든 소비자 | 필드명·타입 변경 감지 |

### 3. 타입 계약

- [ ] 공개 함수 시그니처에 타입 힌트 존재
- [ ] numpy 배열의 예상 dtype/shape 명시 (docstring 또는 주석)
- [ ] `Sequence[str]` vs `list[str]` 구분 적절

### 4. Requirements 정합성

- [ ] [requirements.txt](requirements.txt)에 명시된 패키지 전부 실제 import에 쓰이는지
- [ ] 코드에서 import 하는데 requirements에 없는 패키지 없는지
- [ ] 버전 최소치가 실제로 필요한 API를 제공하는지

### 5. 스모크 테스트

```bash
python main.py
```

기대:
- 예외 없이 종료
- 각 쿼리에 대해 top-k 출력
- 점수가 합리적 범위 (0~1 또는 정규화된 값)
- semantic 점수는 모델 다운로드 후 첫 실행에서 느릴 수 있음 — 타임아웃 아님

### 6. 라이프사이클 검증

- [ ] `fit()` 호출 전 `score()`/`search()` 호출 시 `RuntimeError` 발생
- [ ] 빈 문서 리스트로 `fit()` 호출 시 `ValueError`
- [ ] 빈 쿼리 문자열로 `search()` 호출 시 `ValueError`
- [ ] `alpha` 범위 밖([0,1] 벗어남)에서 `ValueError`

## 경계면 버그 패턴 (자주 발생)

### Pattern A: 필드 이름 불일치

- implementer가 [SearchResult](hybrid_search.py)의 필드명을 바꾸고 [main.py](main.py) 미업데이트
- **감지:** 두 파일 동시에 읽고 dataclass 필드와 접근자 비교

### Pattern B: 반환 shape 변경

- `score()`가 2D로 바뀌었는데 소비자가 1D 기대
- **감지:** `.ravel()`/`.flatten()` 호출 여부와 생산자 반환 차원 대조

### Pattern C: 정규화 스케일 가정

- 소비자가 `[0, 1]` 가정하는데 생산자가 `[-1, 1]` (코사인의 원시 범위)
- **감지:** 스코어 가정이 주석·docstring과 일치하는지

### Pattern D: 의존성 버전 불일치

- 코드에 sentence-transformers 새 API 사용, requirements는 구버전
- **감지:** import 에러 메시지와 requirements 버전 대조

### Pattern E: 모델 다운로드 실패

- 첫 실행 시 `all-MiniLM-L6-v2` 다운로드 실패 → 예외
- **감지:** 네트워크 에러 구분해서 보고. 코드 결함 아님.

## QA 보고서 템플릿

`_workspace/04_qa_report.md`:

```markdown
## 검증 범위
- 대상 모듈:
- 기준 커밋/버전: (있다면)

## 발견 이슈
| # | 심각도 | 위치 | 증상 | 재현 | 제안 수정 |
|---|-------|------|------|------|----------|
| 1 | HIGH | hybrid_search.py:L80 | SearchResult.doc vs main.py r.document 필드명 불일치 | python main.py | SearchResult.document 유지, 다른 쪽 변경 금지 |

## 스모크 테스트 로그
python main.py
(stdout 첨부)
종료 코드: 0

## 통과 항목
- [x] 단독 import 성공: preprocess, keyword_search, semantic_search, hybrid_search
- [x] HybridSearcher.fit → search 라이프사이클
- [x] alpha 범위 검증
- [ ] (실패 항목은 이슈 테이블에 연결)
```

## 심각도 기준

- **HIGH**: 기본 데모([main.py](main.py))가 실패하거나 공개 API가 깨짐
- **MEDIUM**: 엣지 케이스에서만 실패, 또는 성능·명확도 이슈
- **LOW**: 스타일, 주석, 타입 힌트 미세

## QA의 범위가 아닌 것

- 검색 "품질" (Recall, MRR 등) — `retrieval-evaluator`의 영역
- 알고리즘 선택이 적절한지 — `search-architect`의 영역
- 모델 학습 품질 — 이 프로젝트 범위 밖

QA는 **통합과 계약**만 본다. 품질은 evaluator에게 넘긴다.
