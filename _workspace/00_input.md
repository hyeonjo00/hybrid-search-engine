# 사용자 요청

## 원문
"이 코드에 필요한 업데이트가 뭐있을까" → 우선순위 High 3개를 진행

## 범위 (High Priority)

1. **테스트 스위트 추가** — `pytest` 기반 `tests/test_*.py`
   - preprocess, keyword_search, semantic_search, hybrid_search 각 모듈의 fit→search 라이프사이클
   - 경계 케이스: 빈 입력, 잘못된 alpha, fit 전 호출

2. **임베딩 캐시** — `semantic_search.SemanticSearcher`에 디스크 캐시 추가
   - 코퍼스 fingerprint(hash of documents) 기반 캐시 키
   - `.cache/` 또는 사용자 지정 경로에 `.npy` 저장/로드
   - 캐시 히트 시 `fit()` 빨라짐

3. **BM25 리트리버** — `rank_bm25` 사용
   - 신규 `bm25_search.py` 모듈, `KeywordSearcher`와 유사한 인터페이스
   - `HybridSearcher`가 TF-IDF 대신 BM25를 선택할 수 있도록 확장

## 범위 밖 (이후 별도 작업)
- 디바이스 자동 감지, 패키지화 __init__.py, version 상한, SearchResult 정렬 가능성

## 성공 기준
- `pytest` 전부 통과
- 동일 문서로 `SemanticSearcher.fit()` 두 번째 호출 시 임베딩 재계산 없음 (캐시 히트)
- `HybridSearcher`가 `keyword_backend` 파라미터로 'tfidf' 또는 'bm25' 선택 가능
- `python main.py` 여전히 성공
