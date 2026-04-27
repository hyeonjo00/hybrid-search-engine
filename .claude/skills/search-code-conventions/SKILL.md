---
name: search-code-conventions
description: "이 하이브리드 검색 엔진 프로젝트의 코딩 컨벤션, 모듈 책임 경계, 타입 힌트/로깅/에러 처리 패턴을 정의. python-implementer 에이전트가 코드 작성/수정 시 반드시 참조. 신규 코드 추가, 리팩터링, 기존 스타일과의 일관성 점검 요청 시 사용."
---

# Search Engine Code Conventions

이 프로젝트의 코딩 컨벤션. `python-implementer`가 코드를 추가/수정할 때 반드시 따른다.

## 모듈 책임 경계

| 파일 | 책임 | 의존 |
|------|------|------|
| [preprocess.py](preprocess.py) | 정규화, 토큰화, stopword 제거 | 표준 라이브러리만 |
| [keyword_search.py](keyword_search.py) | TF-IDF 벡터화, 코사인 유사도 | sklearn, preprocess |
| [semantic_search.py](semantic_search.py) | sentence-transformers 임베딩, 코사인 유사도 | sentence-transformers, sklearn |
| [hybrid_search.py](hybrid_search.py) | 키워드·시맨틱 결합, 최종 랭킹 | keyword_search, semantic_search |
| [main.py](main.py) | 데모/진입점. 비즈니스 로직 넣지 말 것 | hybrid_search |

**경계 규칙:**
- 상위 모듈은 하위 모듈을 import하되, 역방향은 금지
- 임의의 cross-cutting 유틸은 새 `utils.py` 만들기 전에 해당 레이어의 자연스러운 위치를 먼저 찾는다
- `preprocess.py`는 순수 함수만. 클래스·상태 넣지 말 것

## 코드 스타일

### 타입 힌트

- 모든 공개 함수/메서드에 인자·반환 타입 힌트
- `from __future__ import annotations` 사용 (지연 평가로 순환 참조 회피)
- `Sequence`/`Iterable` vs `list` — 읽기 전용이면 `Sequence`, 변경하면 `list`
- 반환 타입: numpy 배열은 `np.ndarray`, 튜플은 `tuple[int, float]`

### Docstring

- 공개 API만 docstring. private helper는 생략 가능
- Google 스타일 (Args/Returns 섹션)
- 한 줄 요약 + 빈 줄 + 본문
- **설명 주석 금지** — "for loop over documents" 같은 것. 왜 이렇게 했는지가 비자명할 때만.

### 로깅

```python
import logging
logger = logging.getLogger(__name__)
```

- `logger.info()` — 주요 단계 (fit 시작/완료, 문서 수)
- `logger.warning()` — 복구 가능한 이상 (degenerate input)
- `logger.error()` — 예외 throw 전 컨텍스트 기록
- `print()` 사용 금지 (데모인 [main.py](main.py) 제외)

### 에러 처리

- 경계면에서만 검증. 내부 헬퍼는 타입 시스템 신뢰.
- 검증 실패는 `ValueError`/`TypeError`로 명시적 throw.
- `RuntimeError("X must be fit before ...")` 패턴으로 라이프사이클 강제
- try/except로 조용히 삼키지 말 것. 로깅 후 re-raise 또는 명확한 변환.

### 클래스 패턴

- `__init__`에서 구성 파라미터만 받고, 실제 무거운 작업은 `fit()`에서
- `fit()`은 `self`를 반환 (체이닝 지원)
- 상태 플래그(`_is_fit`)로 잘못된 호출 순서 감지
- 불변 결과는 `@dataclass(frozen=True)` (예: [SearchResult](hybrid_search.py))

## 의존성 관리

- [requirements.txt](requirements.txt)에 `패키지>=최소버전` 형식
- 새 의존성 추가 시 `_workspace/02_implementer_summary.md`에 이유 기록
- 같은 기능의 기존 패키지가 있으면 새로 추가하지 말 것 (예: 코사인 유사도는 `sklearn.metrics.pairwise` 사용)

## 테스트

현재 프로젝트에 공식 테스트가 없으나, 다음이 "최소한의 검증"으로 기능:
- `python main.py` 실행 성공
- [main.py](main.py)의 쿼리에 대해 예외 없이 top-k 반환
- qa-integrator의 스모크 테스트

테스트 추가 요청이 있으면 `pytest`, 파일명 `tests/test_{module}.py`.

## 자주 하는 실수

| 실수 | 올바른 방식 |
|------|----------|
| `print(...)`로 디버그 | `logger.debug(...)` |
| `except Exception: pass` | 구체 예외 타입 + 로그 또는 re-raise |
| [preprocess.py](preprocess.py)에 큰 클래스 추가 | 해당 책임은 keyword_search나 신규 모듈로 |
| API 호환성 깨는 리네임 | Deprecation 없이 변경 금지. architect와 협의. |
| requirements.txt에 버전 고정 없음 | 최소 버전 명시 |
| 설계 문서 없이 큰 기능 구현 | architect에게 설계 요청 먼저 |

## 변경 최소화 원칙

리팩터링이 명시적으로 요청되지 않았으면:
- 주변 코드 정리 금지
- 스타일 통일 변경 금지
- 버전 올림 금지

구현 요청 = 요청된 기능 추가 + 필요한 최소 변경. 그 이상은 별도 작업.
