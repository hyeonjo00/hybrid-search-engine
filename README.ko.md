# 하이브리드 검색 엔진

이 프로젝트는 희소 키워드 검색과 밀집 의미 검색을 결합한 Python 기반 하이브리드 검색 엔진입니다. CLI 데모, FastAPI 서버, 검색 설정을 조정할 수 있는 브라우저 UI를 포함합니다.

![하이브리드 검색 UI](docs/screenshots/hybrid-search-ui.png)

## 문서

- [English README](README.md)
- [日本語 README](README.ja.md)
- [영문 기술백서](docs/whitepaper.en.md)
- [한국어 기술백서](docs/whitepaper.ko.md)

## 주요 기능

- TF-IDF 또는 Okapi BM25 기반 키워드 검색
- `sentence-transformers/all-MiniLM-L6-v2` 기반 의미 검색
- 가중 점수 결합 또는 Reciprocal Rank Fusion(RRF)
- `alpha` 값으로 키워드 점수와 의미 점수의 비중 조절
- 의미 모델 로딩 실패 시 키워드 전용 검색으로 자동 폴백
- 문서 중복 제거 옵션과 임베딩 캐시 무결성 검증
- FastAPI 검색 API와 정적 웹 UI 제공

## 프로젝트 구조

```text
preprocess.py        텍스트 정규화 및 토큰 준비
keyword_search.py    TF-IDF 키워드 검색
bm25_search.py       Okapi BM25 키워드 검색
semantic_search.py   의미 검색, 모델 로딩, 임베딩 캐시
hybrid_search.py     하이브리드 랭킹, 결합 방식, 폴백 처리
main.py              CLI 데모
server.py            FastAPI 서버와 검색 API
static/index.html    브라우저 UI
tests/               테스트
docs/                스크린샷과 기술백서
```

## 설치

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

의미 검색 모델은 첫 실행 시 다운로드될 수 있습니다. 오프라인 환경에서는 로컬 캐시 또는 로컬 모델 경로 설정이 필요합니다.

## 실행

CLI 데모:

```bash
python main.py
```

FastAPI 웹 UI:

```bash
python -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

브라우저에서 `http://127.0.0.1:8000`을 엽니다.

테스트:

```bash
pytest
```

## API 예시

`POST /api/search`

```json
{
  "query": "vector embeddings for text",
  "corpus": ["Sentence transformers produce dense vector embeddings."],
  "alpha": 0.5,
  "keyword_backend": "tfidf",
  "fusion_method": "weighted_score",
  "top_k": 5
}
```

`keyword_backend`는 `tfidf`, `bm25`를 지원하고 `fusion_method`는 `weighted_score`, `rrf`를 지원합니다.
