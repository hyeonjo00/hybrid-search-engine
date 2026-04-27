# 02 — Implementer Summary: BM25 + Embedding Cache + Test Suite

작성: python-implementer
기반 설계: `_workspace/01_architect_design.md`

## 변경 파일

| 파일 | 변경 유형 | 라인 (대략) |
|------|-----------|-------------|
| `bm25_search.py` | 신규 | 86 |
| `semantic_search.py` | 수정 (cache 기능 추가) | 95 → 197 |
| `hybrid_search.py` | 수정 (keyword_backend 파라미터 추가) | 133 → 154 |
| `requirements.txt` | 수정 (rank_bm25, pytest 추가) | 3 → 5 |
| `pytest.ini` | 신규 | 4 |
| `tests/__init__.py` | 신규 (빈 파일) | 0 |
| `tests/conftest.py` | 신규 (fixtures + stub) | 66 |
| `tests/test_preprocess.py` | 신규 | 77 |
| `tests/test_keyword_search.py` | 신규 | 71 |
| `tests/test_bm25_search.py` | 신규 | 87 |
| `tests/test_hybrid_search.py` | 신규 | 146 |
| `tests/test_semantic_cache.py` | 신규 | 153 |

신규 파일 9 / 수정 파일 3.

### 신규 의존성

| 패키지 | 버전 제약 | 이유 |
|--------|-----------|------|
| `rank_bm25` | `>=0.2` | BM25Okapi 스코어러 (BM25Searcher 백엔드) |
| `pytest` | `>=7` | 테스트 러너. 설계 R1 요구사항 |

## 실행 검증

### `python main.py`
- 성공. 기존 TF-IDF 경로가 기본이라 출력 형식·결과 모두 이전과 동일.
- 로그: `Fitting HybridSearcher on 10 documents → ... → Query ... returned 3 results`
- 3개 쿼리 모두 기대 top-1 문서 반환 확인.

### `pytest -q -m "not slow"`
- **52 passed, 1 deselected** (slow 마크 실모델 테스트 제외)
- 약 3초 (모델 다운로드 없음, sentence_transformers를 `conftest.py`에서 stub 처리)

### `pytest -q` (slow 포함)
- **53 passed in ~14s** (실모델 다운로드 1회 + 인코딩 포함)

### BM25 top-1 합리성 (설계 §6.3)
모든 3/3 기대 top-1 일치:
- `"how do search engines rank results?"` → idx 6 ("Search engines rank documents by relevance to a query.") ✓
- `"deep learning with neural nets"` → idx 5 ("Neural networks are trained using backpropagation.") ✓
- `"vector embeddings for text"` → idx 2 ("Sentence transformers produce dense vector embeddings.") ✓

### 캐시 동작 검증
- `test_cache_hit_skips_encode`: mock 버전에서 두 번째 `fit()` 호출 시 `encode()` 호출 횟수 변동 없음 (0회 추가 호출).
- `test_cache_miss_on_doc_change`: 문서 1개 변경 시 fingerprint 변경 → 재인코딩.
- `test_cache_fingerprint_differs_by_model`: 모델명만 달라도 캐시 미스.
- 디스크 아티팩트: `cache_dir/emb_{fp[:16]}.npy` + `.meta.json`, atomic rename (`os.replace`).

## evaluator에게

### 새 진입점

```python
# BM25 경로 사용
from bm25_search import BM25Searcher
from hybrid_search import HybridSearcher

engine = HybridSearcher(alpha=0.5, keyword_backend='bm25').fit(documents)
results = engine.search("query", top_k=5)

# 또는 스탠드얼론으로
bm25 = BM25Searcher(k1=1.5, b=0.75).fit(documents)
bm25.top_k("query", k=5)
```

### 새 API 파라미터

| 위치 | 파라미터 | 타입 | 기본값 |
|------|----------|------|--------|
| `HybridSearcher.__init__` | `keyword_backend` | `Literal['tfidf', 'bm25']` | `'tfidf'` |
| `SemanticSearcher.__init__` | `cache_dir` | `str \| Path \| None` | `None` (opt-in) |

### 테스트 진입점

- `pytest -q` — slow 제외 52개 테스트 (mock 기반, 모델 다운로드 없음)
- `pytest -q -m slow` — 실모델 테스트 1개 포함
- `pytest tests/test_bm25_search.py -q` — BM25 단독 회귀 검증
- `pytest tests/test_semantic_cache.py -q` — 캐시 동작 회귀 검증

### 측정 헬퍼

cold/warm 타이밍 비교는 직접 추가하지 않음. evaluator가 `time.perf_counter` + encode mock 호출 횟수(이미 `_FakeModel.encode_calls` 필드 노출) 조합으로 손쉽게 측정 가능.

## qa에게

### 변경된 공개 API

| API | 변경 유형 | 하위 호환 |
|-----|-----------|-----------|
| `HybridSearcher.__init__` | 파라미터 추가 (`keyword_backend`) | ✓ (기본값 `'tfidf'`) |
| `SemanticSearcher.__init__` | 파라미터 추가 (`cache_dir`) | ✓ (기본값 `None`, 디스크 I/O 없음) |
| `BM25Searcher` (신규 공개 클래스) | 신규 | N/A |
| `SearchResult` | **변경 없음** | ✓ |
| `HybridSearcher.search(query, top_k)` | **변경 없음** | ✓ |
| `HybridSearcher.fit(documents)` | **변경 없음** | ✓ |

### 새 공개 심볼

- `bm25_search.BM25Searcher` — 클래스, `fit/score/top_k` 인터페이스.
- `semantic_search._corpus_fingerprint` — 모듈-private (언더스코어 prefix), 공개 API 아님.

### 주입 충돌 동작

`HybridSearcher(keyword_searcher=..., keyword_backend='bm25')` 처럼 둘 다 주면 **주입된 인스턴스가 우선**이고 `keyword_backend`는 무시된다. `logger.warning`으로 경고 기록.

### 스모크 테스트 제안

```bash
pip install -r requirements.txt
python main.py              # 기본 TF-IDF 경로
pytest -q                    # 전 테스트 (slow 포함)
```

## 설계 이탈 / 현실적 제약 메모

- `get_sentence_embedding_dimension` 가 sentence-transformers 신버전에서 `get_embedding_dimension`으로 리네임됨. `getattr` 이중 탐색으로 둘 다 지원.
- 설계 §8.6의 `.gitignore` 편집은 본 리포가 git repo가 아니라 스킵 (`git rev-parse` 검사 생략, 루트에 `.git/` 디렉토리 없음).
- `conftest.py`가 `sentence_transformers` 를 stub 모듈로 선주입 (모델 다운로드 없이 fast test 실행). slow 테스트는 stub을 unload하고 실모듈 reload.
