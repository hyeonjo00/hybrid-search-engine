# Final Summary — Hybrid Search Engine: 3대 업데이트

오케스트레이터: search-engine-orchestrator
작업일: 2026-04-23 ~ 2026-04-25
범위: High Priority 3개 (테스트 스위트, 임베딩 캐시, BM25 리트리버)

---

## 1. 최종 산출물

### 신규 파일 (9)

- [bm25_search.py](../bm25_search.py) — `BM25Searcher` 클래스. KeywordSearcher와 동일 인터페이스(`fit`/`score`/`top_k`).
- [pytest.ini](../pytest.ini) — `slow` marker 등록.
- [tests/__init__.py](../tests/__init__.py)
- [tests/conftest.py](../tests/conftest.py) — `sentence_transformers` stub 선주입(모델 다운로드 없는 fast test).
- [tests/test_preprocess.py](../tests/test_preprocess.py)
- [tests/test_keyword_search.py](../tests/test_keyword_search.py)
- [tests/test_bm25_search.py](../tests/test_bm25_search.py)
- [tests/test_hybrid_search.py](../tests/test_hybrid_search.py)
- [tests/test_semantic_cache.py](../tests/test_semantic_cache.py) — encode mock 기반 캐시 검증 + slow 마크 실모델 테스트 1개.

### 수정 파일 (3)

- [semantic_search.py](../semantic_search.py) — `cache_dir: str | Path | None = None` 옵션 추가. fingerprint = `sha256(model_name + dim + normalized_joined_docs)`. `os.replace`로 atomic write. 기본값 `None`이라 기존 동작 보존.
- [hybrid_search.py](../hybrid_search.py) — `keyword_backend: Literal['tfidf','bm25'] = 'tfidf'` 추가. `keyword_searcher` 주입 시 backend 무시 + warning. SearchResult/`search()` 시그니처 변경 없음.
- [requirements.txt](../requirements.txt) — `rank_bm25>=0.2`, `pytest>=7` 추가.

---

## 2. 검증 결과

### Pytest

| 실행 | pass | fail | skip/deselect | 소요 |
|------|-----:|-----:|:---:|:---:|
| `pytest -q -m "not slow"` | 52 | 0 | 1 deselected | ~3s |
| `pytest -q` (slow 포함) | 53 | 0 | 0 | ~14s |

### 스모크 테스트

`python main.py` — 정상. 3 쿼리 모두 기대 top-1 일치 (이전 동작 보존).

### QA 통합 검증 ([04_qa_report.md](04_qa_report.md))

| 심각도 | 개수 | 내용 |
|--------|------|------|
| HIGH | 0 | 기본 데모와 공개 API는 모두 정합 |
| MEDIUM | 1 | slow 테스트의 stub 미복원 (현재는 마지막 테스트라 표면화 X) |
| LOW | 6 | dead imports ×3, 타입 힌트 스타일 ×3 |

shape·필드명·import 그래프·requirements 양방향 정합성 모두 통과.

---

## 3. 검색 품질 측정 결과 (n=15 쿼리, 10 문서 코퍼스)

### 기본 구성 비교

| 구성 | Recall@5 | Recall@10 | MRR | nDCG@10 |
|------|---------:|----------:|----:|--------:|
| TF-IDF only (α=1.0) | 0.967 | 1.000 | 0.863 | 0.880 |
| BM25 only (α=1.0) | 0.967 | 1.000 | 0.863 | 0.880 |
| **Semantic only (α=0.0)** | **1.000** | **1.000** | **1.000** | **0.995** |
| Hybrid TF-IDF (α=0.5) | 1.000 | 1.000 | 0.933 | 0.955 |
| Hybrid BM25 (α=0.5)   | 1.000 | 1.000 | 0.933 | 0.955 |

### Alpha 스윕 (TF-IDF 백엔드)

| α | MRR | nDCG@10 |
|----|----:|--------:|
| 0.0 | **1.000** | **0.995** |
| 0.1 | **1.000** | **0.995** |
| 0.2 | 0.967 | 0.980 |
| 0.3 | 0.967 | 0.980 |
| 0.4–0.9 | 0.933 | 0.955 |
| 1.0 | 0.863 | 0.880 |

BM25 스윕은 TF-IDF와 모든 셀이 동일 — 두 백엔드 차이 없음.

### 핵심 발견

1. **TF-IDF == BM25 (이 평가셋에서)** — 모든 지표·모든 α에서 정확히 동일. 코퍼스 길이 편차가 작아(평균 7~10 단어) BM25의 길이 보정 효과가 발현되지 않음.
2. **Semantic-only가 최강** — MRR 1.0, nDCG 0.995. 이 코퍼스에서는 패러프레이즈 비중이 높아 시맨틱 단독으로 충분.
3. **하이브리드가 단독 시맨틱 대비 손해** — α를 키울수록 MRR이 단조 감소. **이 코퍼스에서 하이브리드는 이점 없음**.
4. **n=15는 결론용이 아님** — Wilson 95% CI 폭 ±0.23. 방향성 파악용. 확장 평가셋(50~200 쿼리)에서 재검증 필요.

---

## 4. 공개 API 변경 요약

| API | 변경 | 하위 호환 |
|-----|------|:---:|
| `HybridSearcher(keyword_backend='tfidf')` | 파라미터 추가, 기본값으로 기존 동작 | ✓ |
| `SemanticSearcher(cache_dir=None)` | 파라미터 추가, 기본값으로 디스크 I/O 없음 | ✓ |
| `BM25Searcher` | 신규 공개 클래스 | N/A |
| `SearchResult`, `HybridSearcher.search()`, `HybridSearcher.fit()` | 변경 없음 | ✓ |

---

## 5. 후속 권고 (별도 작업)

### 즉시
- LOW 이슈 6건 정리 (dead imports, 타입 힌트 스타일) — 1줄씩 수정
- MEDIUM 이슈 #4 수정 — slow 테스트 종료 시 `addfinalizer`로 stub 재주입

### 다음 라운드 (별도 하네스 실행으로)
- 평가셋 확장 (50~200 쿼리, BEIR 등) — 작은 n에서 결론 못 내는 한계 해소
- `SparseSearcher` Protocol 도입 (설계 §2.3)
- graded relevance 지원 (현재 binary)
- BM25 정규화 전략 옵션 (min-max → z-score/softmax 비교)
- 디바이스 자동 감지 (CPU 고정 → GPU 분기)
- 패키지화 (`__init__.py`, `pyproject.toml`)

---

## 6. 산출물 인덱스

| 파일 | 단계 | 내용 |
|------|------|------|
| [00_input.md](00_input.md) | 입력 | 사용자 요청 + 범위 |
| [01_architect_design.md](01_architect_design.md) | 설계 | 3대 업데이트 통합 설계 |
| [02_implementer_summary.md](02_implementer_summary.md) | 구현 | 변경 파일/API/실행 검증 |
| [03_eval_dataset.json](03_eval_dataset.json) | 평가 입력 | 15 쿼리 판단셋 |
| [03_eval_script.py](03_eval_script.py) | 평가 스크립트 | 재실행 가능 |
| [03_eval_results.json](03_eval_results.json) | 평가 결과 | 모든 지표 raw dump |
| [03_evaluator_report.md](03_evaluator_report.md) | 평가 보고서 | 분석 + 개선 제안 |
| [04_qa_report.md](04_qa_report.md) | QA 보고서 | 통합 정합성 검증 |
| FINAL_SUMMARY.md | 종합 | 본 문서 |
