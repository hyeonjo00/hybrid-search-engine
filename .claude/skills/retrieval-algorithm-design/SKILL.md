---
name: retrieval-algorithm-design
description: "정보 검색 알고리즘 설계 가이드. TF-IDF/BM25/bi-encoder/cross-encoder/RRF/weighted hybrid 선택 기준, 알파 튜닝, 인덱싱 전략, 지연시간 vs 품질 트레이드오프를 다룬다. search-architect 에이전트가 설계 문서 작성 시 사용. 신규 리트리벌 기능이나 기존 하이브리드 전략 변경 요청 시 반드시 참조."
---

# Retrieval Algorithm Design

하이브리드 검색 엔진의 알고리즘 선택과 설계 의사결정을 돕는 가이드. `search-architect` 에이전트의 주 참고 문서.

## 언제 이 스킬이 필요한가

- 신규 리트리버 추가 (BM25, ColBERT, SPLADE 등)
- 리랭킹 단계 추가 (cross-encoder reranker)
- 하이브리드 결합 전략 변경 (weighted sum → RRF 등)
- 인덱싱·캐싱 전략 결정
- alpha 값 기본치 변경

## 핵심 의사결정 축

설계 시 다음 축으로 트레이드오프를 정리한다:

| 축 | 질문 |
|----|------|
| 정확도 | Recall/MRR/nDCG 목표치는? 현재 대비 얼마나 개선 필요? |
| 지연시간 | P50/P95 예산. 인덱스 크기가 성장했을 때 여전히 유효한가? |
| 메모리 | 임베딩 차원 × 문서 수. 100만 문서 기준 얼마나 쓰는가? |
| 업데이트 빈도 | 문서가 자주 바뀌면 무거운 인덱스 재구축은 부담 |
| 도메인 | 쿼리/문서 길이, 어휘 다양성, 도메인 특수어 비율 |

## 리트리버 선택 가이드

### Keyword (Sparse)

| 방법 | 적합 | 부적합 |
|------|------|--------|
| TF-IDF (현재 기본) | 단순, 작은 코퍼스, 길이 편차 작음 | 긴 문서에 과도한 가중치 |
| BM25 | 길이 편차 있는 일반 코퍼스 | 매우 특수한 도메인에서 과튜닝 필요 |
| SPLADE | 학습된 sparse, 정확도 우위 | 인덱싱 비용 높음, 인프라 필요 |

### Dense (Semantic)

| 방법 | 적합 | 부적합 |
|------|------|--------|
| all-MiniLM-L6-v2 (현재 기본) | 영어, 범용, 저비용 (384 dim) | 다국어·특수 도메인 |
| multilingual-e5 | 다국어 | 메모리/지연시간 더 필요 |
| Cross-encoder reranker | top-k 재정렬로 정확도 크게 향상 | 지연시간 민감 환경에는 부담 |

## 하이브리드 결합 전략

| 전략 | 수식 | 장점 | 단점 |
|------|-----|------|------|
| Weighted sum (현재) | `α·k + (1-α)·s` (min-max 정규화) | 단순, α로 튜닝 용이 | 정규화 방식에 민감 |
| Reciprocal Rank Fusion (RRF) | `Σ 1/(k + rank_i)` | 점수 스케일 무관, robust | α 같은 연속 튜닝 불가 |
| Learning-to-Rank | 지표 지도로 가중치 학습 | 데이터 있으면 최적 | 라벨 필요 |

**추천 기본값:** 라벨이 적으면 RRF 또는 min-max weighted sum(현재 구현). 라벨이 충분하면 LTR 검토.

## Alpha 튜닝 가이드

현재 [hybrid_search.py](hybrid_search.py)는 min-max 정규화 후 `α·keyword + (1-α)·semantic`.

- `α=1.0`: 완전 키워드 — 정확 용어 매칭 강한 쿼리
- `α=0.0`: 완전 시맨틱 — 패러프레이징·개념 매칭
- `α=0.3~0.5`: 대부분의 범용 코퍼스에서 시작점
- 튜닝은 [retrieval-quality-eval](../retrieval-quality-eval/SKILL.md) 스킬의 스윕 절차 따름

## 설계 문서 작성 체크리스트

architect가 `_workspace/01_architect_design.md`를 쓸 때 다음을 포함한다:

1. **요구사항 요약** — 사용자 요청을 IR 용어로 재정의
2. **제안 아키텍처** — 신규 컴포넌트 및 기존 모듈([hybrid_search.py](hybrid_search.py) 등)과의 관계
3. **알고리즘 선택 근거** — 위 축 기준으로 왜 이 선택인지
4. **통합 지점** — `file.py:line`으로 명시. 기존 공개 API([HybridSearcher.search](hybrid_search.py), [SearchResult](hybrid_search.py))와의 호환성
5. **성공 지표** — Recall@k, MRR, P95 지연시간 등 숫자
6. **위험/트레이드오프** — 정확도-지연-메모리 축으로 한 줄씩
7. **구현 체크리스트** — implementer가 바로 작업 가능한 단위로 분해
8. **평가 체크리스트** — evaluator가 측정할 항목. 평가셋 특성 포함

## 피해야 할 패턴

- 근거 없이 "더 좋은 모델"을 제안하기 (구체 지표·실측 없이)
- 기존 공개 API를 깨는 설계를 주요 변경 없이 슬쩍 넣기
- 측정 불가능한 성공 기준 ("사용자 만족도 향상" 같은)
- 과잉 추상화 — 실제 요구가 없는데 plugin 시스템 도입 등
