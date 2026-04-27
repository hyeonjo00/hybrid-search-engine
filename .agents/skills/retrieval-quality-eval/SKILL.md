---
name: retrieval-quality-eval
description: "검색 품질 정량 평가 가이드. Recall@k/Precision@k/MRR/nDCG@k/HitRate 공식과 구현, 평가셋 구성, 알파 스윕 절차, 회귀 감지 패턴을 제공. retrieval-evaluator 에이전트가 측정 및 보고서 작성 시 사용. 검색 품질 측정·벤치마크·A/B 비교·알파 튜닝 요청 시 반드시 참조."
---

# Retrieval Quality Evaluation

하이브리드 검색 엔진의 품질을 정량 측정하는 절차와 지표. `retrieval-evaluator` 에이전트의 주 참고 문서.

## 평가 프로세스 개요

1. **평가셋 준비** — 쿼리와 관련(relevant) 문서 인덱스 라벨
2. **측정 스크립트 구성** — `_workspace/03_eval_script.py`에 저장
3. **구성별 지표 산출** — keyword-only / semantic-only / hybrid(alpha 스윕)
4. **결과 보고** — `_workspace/03_evaluator_report.md`
5. **회귀 검사** — 이전 실행 결과와 비교 (있으면)

## 평가셋 구성

### 최소 요건

- **크기:** 10~30 쿼리 이상. 그 미만은 결론 유보.
- **다양성:** 정확 용어 매칭 쿼리 + 패러프레이즈 쿼리 + 개념 쿼리가 고루
- **라벨 형식:** 쿼리당 `relevant_indices: list[int]` (binary 라벨). graded 필요 시 `{idx: score}`.

### JSON 스키마

`_workspace/03_eval_dataset.json`:

```json
{
  "corpus_fingerprint": "md5_of_document_list",
  "queries": [
    {
      "id": "q001",
      "text": "how do search engines rank?",
      "relevant": [6, 7, 3],
      "type": "conceptual"
    }
  ]
}
```

`corpus_fingerprint`로 평가셋이 어느 코퍼스 기반인지 추적. 코퍼스가 바뀌면 라벨 재검토.

## IR 지표 공식

### Recall@k

```
Recall@k = |retrieved_top_k ∩ relevant| / |relevant|
```
"놓치지 않는 비율". 관련 문서가 전부 top-k에 들어왔는지.

### Precision@k

```
Precision@k = |retrieved_top_k ∩ relevant| / k
```
"top-k의 정확도". 상위 k개가 얼마나 관련 있는지.

### MRR (Mean Reciprocal Rank)

```
RR_q = 1 / rank_of_first_relevant  (관련 문서 없으면 0)
MRR  = mean(RR_q)
```
첫 관련 결과가 얼마나 위에 있는지. 단일 정답이 중요한 케이스.

### nDCG@k (normalized Discounted Cumulative Gain)

```
DCG@k  = Σ_{i=1..k} rel_i / log2(i + 1)
IDCG@k = DCG@k of the ideal ranking
nDCG@k = DCG@k / IDCG@k
```
순위까지 고려한 품질. graded 관련도 활용 가능.

### HitRate@k

```
HitRate@k = 1 if |retrieved_top_k ∩ relevant| > 0 else 0
```
"하나라도 맞춘 쿼리 비율". 느슨한 베이스라인.

## 참조 구현 (Python)

```python
import numpy as np

def recall_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = set(retrieved[:k])
    return len(top_k & relevant) / len(relevant)

def precision_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    top_k = retrieved[:k]
    if not top_k:
        return 0.0
    return sum(1 for i in top_k if i in relevant) / len(top_k)

def reciprocal_rank(retrieved: list[int], relevant: set[int]) -> float:
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0

def ndcg_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    gains = [1.0 if d in relevant else 0.0 for d in retrieved[:k]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(gains, reverse=True)
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0
```

## Alpha 스윕 절차

현재 [HybridSearcher](hybrid_search.py)의 `alpha`는 `[0.0, 1.0]`.

1. 스윕 그리드: `[0.0, 0.1, 0.2, ..., 1.0]` (11 포인트)
2. 각 alpha에 대해 평가셋 전체 실행 → 지표 계산
3. 지표별 최적 alpha 탐색 (MRR vs Recall@10이 다를 수 있음)
4. 결과 표로 보고. 최적점 강조.

### 결과 표 형식

```markdown
| alpha | Recall@5 | Recall@10 | MRR | nDCG@10 |
|-------|---------|----------|-----|---------|
| 0.0   | ...     | ...      | ... | ...     |
| 0.1   | ...     | ...      | ... | ...     |
| ...   |         |          |     |         |
| 1.0   | ...     | ...      | ... | ...     |
```

최적 alpha가 0.0 또는 1.0이면 "하이브리드가 이 평가셋에 이점 없음" 을 강조 — 설계 재검토 트리거.

## 회귀 감지

- 이전 실행의 `_workspace/03_evaluator_report.md` 있는지 확인
- 동일 평가셋 · 동일 alpha에 대해 주요 지표 비교
- **회귀 기준:** MRR · nDCG@10에서 절대 0.02 이상 하락 + 샘플 충분 → 회귀로 플래그
- 회귀 발견 시 implementer에게 구체 쿼리(스코어가 떨어진 케이스) 리포트

## 보고서 구조

`_workspace/03_evaluator_report.md`:

```markdown
## 평가셋 요약
- 쿼리 수: N
- 코퍼스 fingerprint: ...
- 쿼리 유형 분포

## 기본 구성 비교
| 모드 | Recall@5 | Recall@10 | MRR | nDCG@10 |
| keyword-only | ... |
| semantic-only | ... |
| hybrid (alpha=X) | ... |

## Alpha 스윕
(표)

## 회귀 분석
- 이전 대비 Δ

## 개선 제안
- architect/implementer에게 전달할 구체 개선 방향

## 샘플 크기 주의
- n=X로 신뢰구간 ±Y 추정
```

## 해석 시 주의

- 작은 n에서의 개선은 잡음일 수 있음 — 결론에 샘플 크기 병기
- 평가셋이 편향되면 숫자가 높아도 현장에서 실패할 수 있음 — 다양성 확보가 우선
- Recall과 Precision은 trade-off — k를 크게 하면 Recall↑ Precision↓
- MRR은 첫 관련만 봄 — 여러 관련이 중요하면 nDCG 선호
