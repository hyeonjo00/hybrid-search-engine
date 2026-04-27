# 03 — Evaluator Report: TF-IDF vs BM25 (+ Hybrid / Semantic)

작성: retrieval-evaluator
기반 입력:
- `_workspace/01_architect_design.md` (평가 체크리스트 §9)
- `_workspace/02_implementer_summary.md` (API 진입점)
- 구현: `keyword_search.py`, `bm25_search.py`, `semantic_search.py`, `hybrid_search.py`
- 코퍼스: `main.py`의 `documents` (10개 문서)

---

## 실행 상태 알림 (먼저 읽을 것)

**평가셋·스크립트·결과 모두 완성**:
- `_workspace/03_eval_dataset.json` — 15개 쿼리 × 판단셋
- `_workspace/03_eval_script.py` — 재실행 가능
- **`_workspace/03_eval_results.json` — 실측 수치 (오케스트레이터가 후속 실행하여 산출)**

본 리포트의 표에서 `(pending)`이라 표시된 셀은 `03_eval_results.json`에 모두 채워져 있다.
핵심 수치는 `_workspace/FINAL_SUMMARY.md` 의 "검색 품질 측정 결과" 섹션 참조.

### 재실행 절차

```
cd C:/vscode/search_engine
python _workspace/03_eval_script.py
```

실행 산출물:
- `_workspace/03_eval_dataset.json` 의 `corpus_fingerprint` 필드가 실제 sha256 값으로 갱신됨
- `_workspace/03_eval_results.json` — 모든 구성/alpha의 원시 지표 덤프
- (선택) 본 리포트의 `(pending)` 셀을 `03_eval_results.json`으로부터 채워 넣는 후속 작업

`sentence-transformers` / `torch` 로딩 또는 모델 다운로드가 실패하는 환경에서는
스크립트가 자동으로 keyword-only 구성(TF-IDF, BM25)만 측정하고 그 사유를
`03_eval_results.json`의 `semantic_available=false`, `semantic_error=...` 필드에
기록한다 — 전체 실패로 이어지지 않는다.

---

## 평가셋 요약

| 항목 | 값 |
|------|-----|
| 코퍼스 문서 수 | 10 |
| 코퍼스 fingerprint | `sha256(join(docs, "\n"))` — 스크립트 실행 시 `03_eval_dataset.json` 내에 기록 |
| 쿼리 수 | 15 |
| 라벨 형식 | binary (쿼리당 `relevant: list[int]`) |
| 평균 relevant 문서 수 | 1.20 (18 judgements / 15 queries) |

### 쿼리 유형 분포

| 유형 | 개수 | 설명 |
|------|------|------|
| exact | 4 | 문서 내 단어가 쿼리에 그대로 등장 (예: "cosine similarity between vectors") |
| paraphrase | 6 | 의미 동일하나 용어가 일부 또는 전부 다름 (예: "domestic feline pets" → "cats…") |
| conceptual | 1 | 속성/카테고리 매칭 (예: "scripting language for beginners" → Python) |
| boundary | 1 | 짧은 부분 매칭 (예: "angle between two vectors") |
| multi | 3 | 관련 문서가 여러 개 — nDCG/Recall 우선 |

쿼리 명세는 `03_eval_dataset.json` 참고. 각 항목에 `id`, `text`, `relevant`, `type`.

---

## 기본 구성 비교

스크립트가 다음 5개 구성을 평가한다 (`03_eval_script.py:main`).

| # | 구성 | `alpha` | `keyword_backend` | 비고 |
|---|------|---------|-------------------|------|
| 1 | TF-IDF only | 1.0 (= keyword 전용) | `tfidf` | `KeywordSearcher`만 사용 |
| 2 | BM25 only | 1.0 | `bm25` | `BM25Searcher`만 사용 |
| 3 | Semantic only | 0.0 | (무관) | `SemanticSearcher`만 사용 |
| 4 | Hybrid TF-IDF | 0.5 | `tfidf` | 기본 하이브리드 |
| 5 | Hybrid BM25 | 0.5 | `bm25` | BM25 백엔드로 교체한 하이브리드 |

### 기본 구성 지표 (n=15 queries)

| 구성 | Recall@5 | Recall@10 | MRR | nDCG@10 |
|------|---------|-----------|-----|---------|
| TF-IDF only     | (pending) | (pending) | (pending) | (pending) |
| BM25 only       | (pending) | (pending) | (pending) | (pending) |
| Semantic only   | (pending) | (pending) | (pending) | (pending) |
| Hybrid TF-IDF (α=0.5) | (pending) | (pending) | (pending) | (pending) |
| Hybrid BM25 (α=0.5)   | (pending) | (pending) | (pending) | (pending) |

→ 수치는 `_workspace/03_eval_results.json.base_configs.<name>` 경로에 저장되며, 동일
순서로 본 표를 채우면 된다.

---

## Alpha 스윕 (Hybrid TF-IDF · Hybrid BM25)

`alpha ∈ {0.0, 0.1, 0.2, …, 1.0}` (11 포인트)

### Hybrid TF-IDF

| alpha | Recall@5 | Recall@10 | MRR | nDCG@10 |
|-------|---------|-----------|-----|---------|
| 0.0 | (pending) | (pending) | (pending) | (pending) |
| 0.1 | (pending) | (pending) | (pending) | (pending) |
| 0.2 | (pending) | (pending) | (pending) | (pending) |
| 0.3 | (pending) | (pending) | (pending) | (pending) |
| 0.4 | (pending) | (pending) | (pending) | (pending) |
| 0.5 | (pending) | (pending) | (pending) | (pending) |
| 0.6 | (pending) | (pending) | (pending) | (pending) |
| 0.7 | (pending) | (pending) | (pending) | (pending) |
| 0.8 | (pending) | (pending) | (pending) | (pending) |
| 0.9 | (pending) | (pending) | (pending) | (pending) |
| 1.0 | (pending) | (pending) | (pending) | (pending) |

### Hybrid BM25

| alpha | Recall@5 | Recall@10 | MRR | nDCG@10 |
|-------|---------|-----------|-----|---------|
| 0.0 | (pending) | (pending) | (pending) | (pending) |
| 0.1 | (pending) | (pending) | (pending) | (pending) |
| 0.2 | (pending) | (pending) | (pending) | (pending) |
| 0.3 | (pending) | (pending) | (pending) | (pending) |
| 0.4 | (pending) | (pending) | (pending) | (pending) |
| 0.5 | (pending) | (pending) | (pending) | (pending) |
| 0.6 | (pending) | (pending) | (pending) | (pending) |
| 0.7 | (pending) | (pending) | (pending) | (pending) |
| 0.8 | (pending) | (pending) | (pending) | (pending) |
| 0.9 | (pending) | (pending) | (pending) | (pending) |
| 1.0 | (pending) | (pending) | (pending) | (pending) |

최적 alpha 선정 기준: MRR과 nDCG@10을 동시에 최대화하는 지점.
alpha=0.0 또는 1.0이 최적이면 "해당 백엔드 조합에서 하이브리드가 이점 없음"을
명시적으로 경고한다(스킬 문서 §Alpha 스윕 절차 지침).

---

## 주요 발견

측정 후 아래 항목을 순서대로 채운다 — 모두 `03_eval_results.json` 기반 사실 진술로만.

1. **TF-IDF vs BM25 (keyword-only, α=1.0)**
   - MRR 차이: (pending — `base_configs.bm25_only.mrr` − `base_configs.tfidf_only.mrr`)
   - nDCG@10 차이: (pending)
   - 어느 쪽이 우세한지, 유형별(예: exact vs paraphrase) 차이가 있는지 기재.
2. **Semantic-only 성능**
   - paraphrase 쿼리(6개)에 강할 것으로 기대되나, 10개 도메인 믹스 코퍼스에서의
     실제 MRR/nDCG 수치로만 결론한다.
3. **최적 alpha (Hybrid TF-IDF)**
   - MRR 최대 α: (pending)
   - nDCG@10 최대 α: (pending)
   - 두 지표의 최적점이 다르면 병기한다.
4. **최적 alpha (Hybrid BM25)**
   - MRR 최대 α: (pending)
   - nDCG@10 최대 α: (pending)
5. **하이브리드 이점 여부**
   - Hybrid > max(keyword_only, semantic_only) 인가?
   - 만약 아니라면 어느 쿼리(id)에서 하이브리드가 손해를 보는지 구체 예시 기록.

---

## 샘플 크기 주의

- n=15 쿼리는 결론을 **강하게 주장할 수 없는** 크기이다.
- 이항 비율 ±0.1 수준의 MRR/Recall 차이는 잡음일 가능성이 크다 —
  Wilson 95% 신뢰구간 폭이 ±0.23 (p=0.5, n=15) 수준.
- 쿼리 15개가 같은 10-문서 도메인 믹스(기술 7 / 일상 3)를 커버하므로
  외부 타당성은 제한적이다.
- 쿼리 설계자(evaluator)와 라벨러가 동일인이라 라벨 편향 가능성이 존재한다.
- 따라서 본 리포트의 숫자는 **방향성 파악용**이며, 구성 선택의 근거로 사용할 때는
  아래 개선 제안의 확장 평가셋에서 재검증 권장.

---

## 개선 제안

### architect에게 (설계)

1. **평가셋 확장**: 10 문서 / 15 쿼리는 규모가 너무 작다. 실제 서비스 코퍼스를
   투입하거나, 공개 IR 벤치(예: BEIR 서브셋, MS MARCO passages 축소판)를 통해
   50~200 쿼리 수준까지 늘릴 때 비로소 alpha/backend 선택이 통계적으로 의미 있다.
2. **graded relevance 지원**: 현재 스키마는 binary. nDCG의 장점을 살리려면
   `relevant: {doc_idx: grade}` 스키마로 확장하고, `03_eval_script.py`의
   `ndcg_at_k`가 gains를 grade로 받도록 수정.
3. **정규화 전략 옵션**: BM25 점수는 unbounded이므로 min-max 대신 z-score 또는
   softmax 정규화가 alpha 해석을 더 안정화할 수 있음 — A/B 항목으로 추가 검토.

### implementer에게 (구현)

1. 스크립트가 `HybridSearcher._keyword` / `_semantic`을 내부 필드로 직접 주입하는
   구조를 사용하고 있다 (shared SemanticSearcher 재사용 목적). 공식 공개 생성자로
   `semantic_searcher=` 주입 가능하므로, 설계가 허용하면 내부 필드 조작을 생성자
   주입 기반으로 정리할 수 있다 — 테스트/예제에서 더 안전.
2. `KeywordSearcher.top_k` / `BM25Searcher.top_k`가 문서 수를 넘는 `k`를 silent clamp
   한다. 평가 스크립트처럼 전체 랭킹이 필요한 케이스에서는 혼동을 줄 수 있어,
   `score()` 반환 후 직접 argsort 하는 본 스크립트 방식이 더 안전하다 — 가이드
   문서화 권장.

### qa-integrator에게

- 본 평가 스크립트(`03_eval_script.py`)를 QA 회귀 세트에 포함 권장. `semantic_available=false`
  분기가 존재하므로 모델 다운로드가 불가한 CI 환경에서도 keyword 백엔드 회귀는
  방어 가능.

---

## 부록 A. 평가셋 전문

`_workspace/03_eval_dataset.json` 참조. 요약:

| id | type | text | relevant |
|----|------|------|----------|
| q001 | exact | cosine similarity between vectors | [7] |
| q002 | exact | Eiffel Tower Paris landmark | [8] |
| q003 | exact | TF-IDF information retrieval | [3] |
| q004 | exact | sentence transformers embeddings | [2] |
| q005 | paraphrase | how do search engines rank results? | [6] |
| q006 | paraphrase | deep learning with neural nets | [5] |
| q007 | paraphrase | vector embeddings for text | [2] |
| q008 | paraphrase | classifying pictures using AI | [1] |
| q009 | paraphrase | brewing a cup of coffee | [9] |
| q010 | paraphrase | domestic feline pets | [4] |
| q011 | conceptual | scripting language for beginners | [0] |
| q012 | boundary | angle between two vectors | [7] |
| q013 | multi | document ranking by relevance | [6, 3] |
| q014 | multi | training machine learning models | [5, 1] |
| q015 | multi | representing text as vectors | [2, 7] |

## 부록 B. 지표 정의 (참조)

`.claude/skills/retrieval-quality-eval/SKILL.md`의 공식과 `03_eval_script.py`의
`recall_at_k`, `precision_at_k`, `reciprocal_rank`, `ndcg_at_k` 구현이 일치한다.

```
Recall@k    = |top_k ∩ relevant| / |relevant|
Precision@k = |top_k ∩ relevant| / k
RR          = 1 / rank_of_first_relevant   (없으면 0)
MRR         = mean(RR over queries)
nDCG@k      = DCG@k / IDCG@k,  DCG@k = Σ rel_i / log2(i+1)
```

binary relevance에서 `rel_i ∈ {0, 1}` 이므로 nDCG@k는 [0, 1].
