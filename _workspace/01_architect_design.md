# 01 — Architect Design: Test Suite + Embedding Cache + BM25 Retriever

작성: search-architect
대상 입력: `_workspace/00_input.md` (High Priority 3종)
대상 코드베이스: `C:/vscode/search_engine/` (preprocess, keyword_search, semantic_search, hybrid_search, main)

---

## 1. 요구사항 요약

사용자 요청을 IR / 엔지니어링 용어로 재정의한다.

| # | 항목 | 요구사항 (IR/엔지니어링 용어) |
|---|------|------------------------------|
| R1 | 테스트 스위트 | `pytest` 기반 단위/통합 테스트. 각 모듈의 `fit → score → top_k` 라이프사이클과 경계조건(빈 입력, invalid alpha, fit 전 score 호출)을 회귀 방어. semantic 임베딩처럼 무거운 경로는 `@pytest.mark.slow`로 분리. |
| R2 | 임베딩 캐시 | `SemanticSearcher.fit()`의 idempotent 재실행 시 동일 코퍼스에 대해 임베딩 재계산을 건너뛴다. 코퍼스 지문(fingerprint) = `sha256(normalize(join(docs)) + model_name + dim)`을 키로 `.npy`에 저장. opt-in 파라미터 `cache_dir`. |
| R3 | BM25 리트리버 | `rank_bm25>=0.2` 기반 sparse retriever를 `KeywordSearcher`와 동일한 공개 인터페이스(`fit/score/top_k`)로 제공. `HybridSearcher(keyword_backend='tfidf' \| 'bm25')` 파라미터로 선택 가능, 기본값은 `'tfidf'`(하위 호환). |

### 호환성 제약 (반드시 지킬 것)
- `HybridSearcher.search(query, top_k)` 시그니처 유지.
- `SearchResult` 필드(`index, document, score, keyword_score, semantic_score`) 유지.
- `python main.py` 동작 유지 (TF-IDF 경로가 기본).

### 비요구사항 (범위 밖)
- 디바이스 자동 감지, `__init__.py` 패키지화, version 상한, `SearchResult` 정렬 가능성. 별도 작업으로 분리.

---

## 2. 제안 아키텍처

기존 구조에 **최소 침습**으로 끼워 넣는다. 다이어그램:

```
         ┌──────────────────────────────────────────────────┐
         │                 HybridSearcher                   │
         │  alpha · kw_norm  +  (1-alpha) · sem_norm        │
         │                                                  │
         │  keyword_backend : 'tfidf' | 'bm25'   (NEW)      │
         └─────────────┬──────────────────┬─────────────────┘
                       │                  │
              ┌────────┴─────────┐  ┌─────┴──────────┐
              │ _SparseSearcher  │  │ SemanticSearcher│
              │  (Protocol)      │  │   (+ cache_dir) │
              │  .fit / .score   │  └─────┬──────────┘
              │  .top_k          │        │
              └──┬──────────┬────┘        ▼
                 │          │        ┌──────────────┐
         ┌───────▼──┐   ┌───▼──────┐ │ .npy on disk │
         │ Keyword  │   │  BM25    │ │ (opt-in)     │
         │ Searcher │   │ Searcher │ └──────────────┘
         │ (TF-IDF) │   │ (NEW)    │
         └──────────┘   └──────────┘
```

### 2.1 새 파일
- `bm25_search.py` — `BM25Searcher` 클래스, `rank_bm25.BM25Okapi` 래핑.
- `tests/` — `conftest.py`, `test_preprocess.py`, `test_keyword_search.py`, `test_bm25_search.py`, `test_semantic_search.py`(slow), `test_hybrid_search.py`, `test_cache.py`.
- `pytest.ini` (또는 `pyproject.toml` 섹션) — `markers = slow: heavy embedding tests` 등록.

### 2.2 수정 파일
- `semantic_search.py` — 생성자에 `cache_dir: str | Path | None = None` 추가. `fit()`에서 fingerprint 계산 후 히트 시 `np.load`, 미스 시 인코딩 후 `np.save`. 기본 동작(디스크 I/O 없음) 보존.
- `hybrid_search.py` — 생성자에 `keyword_backend: Literal['tfidf', 'bm25'] = 'tfidf'` 추가. `keyword_searcher`를 외부 주입하면 backend 파라미터 무시(주입이 우선). 기본 경로는 기존과 동일.
- `requirements.txt` — `rank_bm25>=0.2` 추가.

### 2.3 공통 인터페이스 (문서화된 duck-typing)
Protocol은 도입하되 **런타임 강제는 하지 않는다**(과잉 추상화 방지). `typing.Protocol`로 힌트용 선언:

```python
class SparseSearcher(Protocol):
    def fit(self, documents: Sequence[str]) -> "SparseSearcher": ...
    def score(self, query: str) -> np.ndarray: ...
    def top_k(self, query: str, k: int = 5) -> list[tuple[int, float]]: ...
```

`KeywordSearcher`와 `BM25Searcher`는 모두 이 shape을 만족한다. `HybridSearcher`는 `self._keyword: SparseSearcher`로 타이핑.

---

## 3. 알고리즘 선택 근거

### 3.1 BM25 파라미터 기본값: `k1 = 1.5`, `b = 0.75`

| 파라미터 | 기본 | 근거 |
|----------|------|------|
| `k1` | **1.5** | 문헌/구현 합의치(Lucene 1.2, Elasticsearch 1.2, `rank_bm25` 1.5). 1.2~2.0 범위에서 대부분 코퍼스에 안정. 본 코퍼스(10 문서 데모)는 매우 짧아 term saturation 곡선이 예민하므로 중간값 1.5가 무난. |
| `b` | **0.75** | 길이 정규화 강도. Robertson/Zaragoza 권고 기본값. 현재 데모 코퍼스는 문장 길이 편차가 작지만, 확장성을 위해 표준 기본을 택함. |
| tokenizer | `preprocess.tokenize` + `remove_stopwords` | 기존 TF-IDF 경로와 어휘 공간을 맞춰 A/B 비교 공정성 확보. `rank_bm25`는 pre-tokenized list를 받으므로 `preprocess_documents`의 공백 조인 전 단계를 재사용. |

### 3.2 왜 BM25를 선택하는가 (TF-IDF 대비)
- **길이 편향 완화**: TF-IDF + cosine은 긴 문서에 상대적으로 낮은 코사인을 주는 경향이 있지만, 반대로 매우 짧은 문서의 공통 용어에 과도 가중될 수 있다. BM25는 `b` 파라미터로 명시적 길이 정규화를 수행한다.
- **term saturation**: TF가 선형으로 누적되는 TF-IDF와 달리 BM25는 `k1`로 포화시켜 반복 용어의 영향력을 제한한다 — 일반 코퍼스에서 더 robust.
- **산업 표준**: Lucene/Elasticsearch 기본 스코어러. 교체가 명확한 비교 베이스라인을 제공.

### 3.3 왜 캐시 키를 `sha256(normalize(join(docs)) + model_name + dim)`로 설계하는가
- **corpus fingerprint**: 문서 1개라도 바뀌면 캐시 무효화. `normalize`로 사소한 공백 차이는 흡수하되 의미 있는 변화는 감지.
- **model_name 포함**: 모델 바뀌면 임베딩 차원/의미 공간이 달라지므로 반드시 키에 포함.
- **dim 포함**: 같은 모델명이라도 로컬 커스텀 변경 가능성 방어.
- **디스크 파일 이름**: `emb_{fingerprint[:16]}.npy` + 옵션으로 `emb_{fingerprint[:16]}.meta.json` (검증용 문서 수·모델명·dim).

### 3.4 하이브리드 결합 전략은 유지
Weighted min-max sum이 이미 구현되어 있고 입력 요구가 "BM25 교체 가능성"에 한정되므로 RRF/LTR 도입은 범위 밖. α 기본 0.5도 유지.

---

## 4. 기존 코드 통합 지점 (file.py:line)

### 4.1 `semantic_search.py` — 캐시 후킹
- `SemanticSearcher.__init__` ([semantic_search.py:20-35](semantic_search.py)) — 파라미터 `cache_dir: str | Path | None = None` 추가, `self._cache_dir = Path(cache_dir) if cache_dir else None` 저장.
- `SemanticSearcher.fit` ([semantic_search.py:38-59](semantic_search.py)) — `self._model.encode` 호출 전후에 캐시 로직 삽입:
  1. `fingerprint = _corpus_fingerprint(docs, model_name, dim)` 계산.
  2. `cache_dir` 존재 시 `cache_dir/emb_{fp[:16]}.npy` 로드 시도.
  3. shape/dim 검증 실패 시 재계산 후 `np.save` (atomic: tmp 파일 → rename).
  4. `cache_dir is None`이면 기존 경로 그대로(디스크 I/O 없음).
- 신규 유틸 함수 `_corpus_fingerprint(docs, model_name, dim) -> str` (모듈 레벨 private).

### 4.2 `hybrid_search.py` — backend 선택
- `HybridSearcher.__init__` ([hybrid_search.py:44-67](hybrid_search.py)):
  - 신규 파라미터 `keyword_backend: Literal['tfidf', 'bm25'] = 'tfidf'`.
  - `keyword_searcher`가 명시적으로 주입되면 그 인스턴스 사용(backend 무시, 경고 로그).
  - 주입이 없으면 backend에 따라:
    - `'tfidf'` → `KeywordSearcher()` (기존 동작).
    - `'bm25'` → `BM25Searcher()` (신규).
  - 유효값 아니면 `ValueError`.
- `HybridSearcher.fit` ([hybrid_search.py:71-87](hybrid_search.py)) — 변경 불필요. `self._keyword.fit()`은 양쪽 모두 duck-type 호환.
- `HybridSearcher.search` ([hybrid_search.py:89-132](hybrid_search.py)) — 변경 불필요. score 배열만 받으므로 backend 교체 투명.

### 4.3 `bm25_search.py` (신규) — 인터페이스 미러
`keyword_search.py`의 형태를 그대로 미러링:
- `BM25Searcher.__init__(k1=1.5, b=0.75)`.
- `fit(documents)` — `preprocess_documents` 결과를 공백 split → `list[list[str]]` → `BM25Okapi(tokenized_corpus, k1, b)`. `self._is_fit = True`.
- `score(query)` — `preprocess(query)` → split → `self._bm25.get_scores(query_tokens)` → `np.asarray(..., dtype=float)`. 빈 토큰 방어로 `np.zeros(n_docs)` 반환.
- `top_k(query, k=5)` — `KeywordSearcher.top_k`와 동일 패턴(argsort 내림, clamp).
- fit 전 score 호출 시 `RuntimeError` — `KeywordSearcher`와 메시지 일관성.

### 4.4 `requirements.txt`
- `rank_bm25>=0.2` 추가 (한 줄).

### 4.5 `main.py`
- 무변경. 기본값이 TF-IDF이므로 `python main.py`는 동일하게 동작.
- 선택: 주석으로 `# engine = HybridSearcher(alpha=0.5, keyword_backend='bm25').fit(documents)` 예시 한 줄 추가(데모 홍보용, 선택사항).

---

## 5. 공개 API 변경 영향

### 5.1 HybridSearcher 생성자
| 변경 | 유형 | 하위 호환 |
|------|------|-----------|
| `keyword_backend: Literal['tfidf','bm25'] = 'tfidf'` 추가 | 비파괴 | 기본값이 기존 동작 |
| `keyword_searcher` 주입 시 backend 무시 | 기존 동작 유지 | 위치 인자 순서 불변 |

### 5.2 SemanticSearcher 생성자
| 변경 | 유형 | 하위 호환 |
|------|------|-----------|
| `cache_dir: str \| Path \| None = None` 추가 | 비파괴, opt-in | None이면 기존과 동일, 디스크 I/O 없음 |

### 5.3 SearchResult / HybridSearcher.search
- **변경 없음.** `keyword_score` 필드는 backend와 무관한 raw score(정규화 이전). BM25 경로에서는 값 범위가 [0, ∞)일 수 있어 해석은 달라지지만 필드 의미는 "keyword retriever가 준 raw 점수"로 일관.

### 5.4 공통 인터페이스 제안 (SparseSearcher Protocol)
`typing.Protocol`로 **타입 힌트만** 제공. 런타임 체크/등록 없음(과잉 추상화 방지).
- 메서드: `fit(documents) -> Self`, `score(query) -> np.ndarray`, `top_k(query, k) -> list[tuple[int, float]]`.
- `KeywordSearcher`와 `BM25Searcher`는 명시적으로 이 Protocol을 implements 하지 않아도 구조적으로 만족.

---

## 6. 성공 지표

### 6.1 테스트
- `pytest -q` (기본 실행) → **전부 통과**, `slow` 마크 제외.
- `pytest -q -m slow` → semantic 임베딩 테스트 포함 전부 통과.
- 커버리지 목표(권장, 강제 아님): `preprocess`, `keyword_search`, `bm25_search`, `hybrid_search`의 public method 라인 커버리지 ≥ 80%.

### 6.2 캐시 히트 측정
- 테스트 `test_cache.py::test_fit_twice_uses_cache`:
  1. `tmp_path`에 `cache_dir` 설정.
  2. 동일 문서 10개로 `SemanticSearcher(cache_dir=...).fit(docs)` 1회 실행, 소요시간 `t1` 측정(`time.perf_counter`).
  3. 같은 파라미터로 새 인스턴스 생성 후 `fit(docs)` 재실행, 소요시간 `t2` 측정.
  4. **assertion**: `t2 < t1 * 0.5` (캐시 히트 시 인코딩 스킵으로 최소 2배 이상 빨라야 함). 추가로 `cache_dir` 안에 `emb_*.npy` 파일 존재 확인.
  5. `SentenceTransformer.encode`를 `unittest.mock.patch`로 두 번째 호출에서 호출 횟수 0회인지 assert (결정적 검증).

### 6.3 BM25 데모 쿼리 합리성
- `main.py`의 기존 3개 쿼리를 `keyword_backend='bm25'`로도 돌렸을 때, **top-1 결과가 TF-IDF와 동일하거나 의미적으로 더 합리적**인지 수동 확인 + evaluator 단계에서 기록.
- 예:
  - `"how do search engines rank results?"` → 기대 top-1: "Search engines rank documents by relevance to a query."
  - `"deep learning with neural nets"` → 기대 top-1: "Neural networks are trained using backpropagation."
  - `"vector embeddings for text"` → 기대 top-1: "Sentence transformers produce dense vector embeddings."
- 위 3개 중 최소 2개에서 기대 top-1이 실제 top-1로 나오면 "합리적"으로 판정.

---

## 7. 위험 / 트레이드오프

| 위험 | 축 | 완화책 |
|------|----|--------|
| `rank_bm25` 순수 Python이라 큰 코퍼스(>10만 문서)에서 느림 | 지연시간 | 본 프로젝트 규모에서 실용상 문제 없음. 필요 시 `bm25s` 같은 고속 대체 검토(범위 밖). |
| BM25 score가 unbounded라 min-max 정규화 후 `alpha` 해석이 달라질 수 있음 | 정확도 | 정규화는 기존 동일 로직. α 기본 0.5 유지하되, evaluator가 α 스윕 필요 여부 제안. |
| 캐시 fingerprint 충돌/stale | 데이터 정합 | sha256 + `meta.json`에 문서 수·모델·dim 저장해 로드 시 검증. 불일치 시 재계산. |
| `cache_dir`를 버전관리에 실수로 커밋 | 운영 | `.gitignore`에 `.cache/`, `_workspace/.cache/` 추가 권장(implementer 체크리스트에 명시). |
| semantic 테스트가 CI에서 모델 다운로드 필요 | CI 비용 | `slow` 마크로 분리. 일반 `pytest` 실행에서 자동 제외. CI는 별 잡으로. |
| BM25 tokenizer와 TF-IDF(`TfidfVectorizer` 내장) 토크나이저 불일치 | 정확도/비교 공정성 | BM25는 `preprocess`로 통일. TF-IDF는 `preprocess_documents` 후 `TfidfVectorizer` ngram화 — 이미 동일한 전처리 통과하므로 편향 최소. |
| Protocol은 mypy에서만 효력 | 타입안전 | 런타임 duck-typing으로 충분. 강제가 필요해지면 별도 작업. |

---

## 8. 구현 체크리스트 (implementer용)

순서대로 진행 권장. 각 단계 종료 시 관련 테스트 통과 확인.

### 8.1 의존성
- [ ] `requirements.txt`에 `rank_bm25>=0.2` 추가.
- [ ] (선택) 로컬에 `pip install -r requirements.txt` 실행 확인.

### 8.2 BM25 리트리버
- [ ] `C:/vscode/search_engine/bm25_search.py` 신규 작성.
  - [ ] `BM25Searcher(k1: float = 1.5, b: float = 0.75)`.
  - [ ] `fit(documents)`: `preprocess_documents(docs)` → 각 문자열 `.split()` → `list[list[str]]` → `BM25Okapi(tokenized, k1=k1, b=b)`. `_is_fit = True`.
  - [ ] `score(query) -> np.ndarray`: `preprocess(query).split()` 공백 분리 토큰, 빈 토큰이면 `np.zeros(n_docs)`. 아니면 `np.asarray(self._bm25.get_scores(tokens), dtype=float)`.
  - [ ] `top_k(query, k=5)`: `KeywordSearcher.top_k`와 동일 패턴.
  - [ ] fit 전 score 호출 시 `RuntimeError("BM25Searcher must be fit before scoring.")`.
  - [ ] 모듈 레벨 logger.

### 8.3 임베딩 캐시
- [ ] `semantic_search.py` 수정.
  - [ ] `from pathlib import Path`, `import hashlib`, `import json` 추가.
  - [ ] 모듈 private `_corpus_fingerprint(documents: Sequence[str], model_name: str, dim: int | None) -> str` 정의.
  - [ ] `SemanticSearcher.__init__`에 `cache_dir: str | Path | None = None` 파라미터 추가, `self._cache_dir = Path(cache_dir) if cache_dir else None` 저장.
  - [ ] `fit()` 수정:
    - cache_dir 존재 시 `mkdir(parents=True, exist_ok=True)`.
    - fingerprint 계산(dim은 `self._model.get_sentence_embedding_dimension()`).
    - `emb_{fp[:16]}.npy` 존재하면 `np.load`. meta 검증(문서 수, dim). 통과 시 `self._embeddings = loaded`, 로그 "cache hit", return.
    - 캐시 미스 또는 검증 실패 시 기존 encode 경로 실행 후 `.npy.tmp` → `rename`, meta.json 저장. 로그 "cache miss / wrote".
  - [ ] `cache_dir is None`이면 기존 경로 무변경.

### 8.4 HybridSearcher backend 선택
- [ ] `hybrid_search.py` 수정.
  - [ ] `from typing import Literal` 추가.
  - [ ] `__init__`에 `keyword_backend: Literal['tfidf', 'bm25'] = 'tfidf'` 추가.
  - [ ] `keyword_searcher`가 None이 아니면 그대로 사용 (backend 무시 + `logger.warning`).
  - [ ] None이면 backend 분기로 인스턴스 생성. 유효값 아니면 `ValueError(f"keyword_backend must be 'tfidf' or 'bm25', got {keyword_backend!r}")`.
  - [ ] (선택) Protocol `SparseSearcher` 타입 힌트 도입. 런타임 체크 없음.

### 8.5 테스트
- [ ] `C:/vscode/search_engine/pytest.ini` 생성:
  ```
  [pytest]
  markers =
      slow: heavy embedding / model-download tests
  testpaths = tests
  ```
- [ ] `C:/vscode/search_engine/tests/conftest.py`:
  - [ ] `DEMO_DOCS` 픽스처 — main.py의 10개 문서.
  - [ ] `tmp_cache_dir` 픽스처 — `tmp_path / "cache"`.
- [ ] `tests/test_preprocess.py`: `normalize`, `tokenize`, `remove_stopwords`, `preprocess`, `preprocess_documents`; 빈 문자열, 비문자열 입력(TypeError) 검증.
- [ ] `tests/test_keyword_search.py`: fit→score→top_k 라이프사이클, fit 전 score 호출 → RuntimeError, top_k가 k를 문서 수로 클램프, 동일 문서 반복 시 상위 랭크 확인.
- [ ] `tests/test_bm25_search.py`: 위와 동일 항목 + `k1`, `b` 인자 전달 확인, 빈 쿼리 → zero 점수.
- [ ] `tests/test_hybrid_search.py`: alpha 경계(-0.1, 1.1 → ValueError), 빈 문서 fit → ValueError, 빈 쿼리 search → ValueError, fit 전 search → RuntimeError. `keyword_backend='bm25'` 경로가 `isinstance(engine._keyword, BM25Searcher)` 만족. 두 backend 모두 top_k 결과 형식(len, type) 일치. `keyword_searcher` 명시 주입 시 backend 인자 무시되고 로그 경고.
- [ ] `tests/test_semantic_search.py` (`@pytest.mark.slow`): fit→score→top_k. fit 전 score → RuntimeError.
- [ ] `tests/test_cache.py` (`@pytest.mark.slow` 또는 encode mock으로 fast):
  - [ ] mock 버전: `SentenceTransformer.encode`를 patch해 fixed shape `(n, 8)` 배열 반환. 같은 문서로 fit 2회 → 두 번째는 encode 호출 횟수 0.
  - [ ] 파일 생성 확인: `cache_dir/emb_*.npy` 존재.
  - [ ] fingerprint 충돌 테스트: 문서 1개 바뀌면 캐시 재생성.

### 8.6 정리 / 검증
- [ ] `.gitignore`에 `.cache/`, `**/.cache/` 추가(존재하지 않으면 생성).
- [ ] `pytest -q` 통과.
- [ ] `pytest -q -m slow` 통과(로컬 기준).
- [ ] `python main.py` 정상 실행 (기존 출력 형식 유지).

---

## 9. 평가 체크리스트 (evaluator용)

### 9.1 TF-IDF vs BM25 비교
평가셋: `main.py` 데모 문서 10개 + 쿼리 3개(기대 top-1은 섹션 6.3 참조). 라벨 없는 소규모이므로 지표는 다음을 보고:

- [ ] **Top-1 정확도 (manual ground truth)**: 섹션 6.3의 기대 top-1과 실제 top-1 일치 비율. TF-IDF와 BM25 각각에서 몇 개 맞추는가.
- [ ] **Top-3 포함률**: 기대 문서가 top-3 안에 들어오는 비율.
- [ ] **점수 분포**: TF-IDF cosine은 [0,1], BM25는 [0,∞). min-max 정규화 후 상위-하위 점수 spread(max−min) 관찰. spread가 지나치게 좁으면(<0.05) 정규화 degenerate 구간 주의.
- [ ] **α 스윕** (선택): α ∈ {0.2, 0.5, 0.8}에 대해 TF-IDF hybrid vs BM25 hybrid. 기대 top-1 일치 개수로 비교.

### 9.2 캐시 성능
- [ ] Cold fit 시간(첫 실행) vs Warm fit 시간(두 번째 실행) 기록. warm ≤ cold × 0.5 여부.
- [ ] encode 호출 횟수(mock 측정) warm 시 0회.
- [ ] 디스크 사용량: `emb_*.npy` 크기 = `n_docs × dim × 4 bytes` 수준인지 확인.
- [ ] 문서 1개 변경 후 재fit → 캐시 미스로 재계산되는지 확인.

### 9.3 회귀 방어
- [ ] 기본값(`HybridSearcher()`)으로 `main.py`의 3개 쿼리 top-3 결과가 **이 설계 적용 이전과 비트-동일**한가(TF-IDF 경로 무영향 검증).
- [ ] `SearchResult` public 필드 변경 없음.
- [ ] `HybridSearcher.search(query, top_k)` 시그니처 변경 없음.

### 9.4 안정성
- [ ] 빈 코퍼스 fit → ValueError.
- [ ] alpha 범위 외 → ValueError.
- [ ] fit 전 search/score → RuntimeError.
- [ ] cache_dir 경로가 없는 상위 디렉터리면 mkdir 성공, 권한 문제면 명확한 에러(OSError) bubbling.

### 9.5 통과 판정
아래 전부 충족 시 설계 목표 달성:
1. `pytest -q` 및 `pytest -q -m slow` 통과.
2. BM25 경로에서 섹션 6.3 기대 top-1 최소 2/3 일치.
3. 캐시 warm 실행 시간이 cold의 절반 이하 + encode 0회 호출.
4. 기본값 `python main.py` 출력이 기존과 동일(비교 기준: 설계 적용 직전 커밋 출력).

---

## 부록 A. 인터페이스 요약 (최종 형태)

```python
# bm25_search.py (신규)
class BM25Searcher:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None: ...
    def fit(self, documents: Sequence[str]) -> "BM25Searcher": ...
    def score(self, query: str) -> np.ndarray: ...
    def top_k(self, query: str, k: int = 5) -> list[tuple[int, float]]: ...

# semantic_search.py (수정)
class SemanticSearcher:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 32,
        device: str | None = None,
        cache_dir: str | Path | None = None,   # NEW, opt-in
    ) -> None: ...

# hybrid_search.py (수정)
class HybridSearcher:
    def __init__(
        self,
        alpha: float = 0.5,
        keyword_searcher: KeywordSearcher | None = None,
        semantic_searcher: SemanticSearcher | None = None,
        normalize: bool = True,
        keyword_backend: Literal["tfidf", "bm25"] = "tfidf",  # NEW
    ) -> None: ...
```

## 부록 B. 캐시 파일 포맷

```
{cache_dir}/
  emb_{fingerprint[:16]}.npy       # np.ndarray, shape (n_docs, dim), float32, L2-normalized
  emb_{fingerprint[:16]}.meta.json # {"n_docs": int, "dim": int, "model_name": str, "fingerprint": str}
```

로드 시 검증: `arr.shape == (meta["n_docs"], meta["dim"])`, `meta["model_name"] == self._model_name`, `meta["fingerprint"] == computed_fingerprint`. 하나라도 불일치 → 캐시 무효, 재계산.
