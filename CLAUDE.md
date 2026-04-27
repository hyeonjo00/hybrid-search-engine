# Search Engine Project

Python 기반 하이브리드 검색 엔진 (TF-IDF + sentence-transformers `all-MiniLM-L6-v2`). 모듈: `preprocess.py`, `keyword_search.py`, `semantic_search.py`, `hybrid_search.py`, `main.py`.

## 하네스: Hybrid Search Engine

**목표:** 검색 기능 추가·개선·평가를 설계→구현→평가→통합검증 파이프라인으로 수행.

**트리거:** 신규 리트리벌 기능 추가, 검색 품질 개선, 알파 튜닝, 벤치마크, 리팩터링, 통합 검증 요청 시 `search-engine-orchestrator` 스킬을 사용하라. 후속 작업(재실행, 부분 수정, 회귀 점검)도 동일 스킬. 단순 개념 질문은 직접 응답 가능.

**변경 이력:**

| 날짜 | 변경 내용 | 대상 | 사유 |
|------|----------|------|------|
| 2026-04-23 | 초기 구성 | 전체 (agents 4 + skills 5) | - |
| 2026-04-25 | 코드 리뷰 10건 픽스 | preprocess/keyword/bm25/semantic/hybrid + tests | 캐시 충돌·negation 손실·empty-query·empty-corpus·score 일관성·argpartition 등 강성 결함 시정 |
