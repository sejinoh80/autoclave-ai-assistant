# SKS-500V 사용설명서 RAG 파이프라인

에스케이에스메디칼 SKS-500V 고압증기멸균기(B-Class) 사용설명서에 대한
로컬 RAG 시스템. 전 구성요소가 오프라인으로 동작한다.

- **LLM**: Qwen3.5-0.8B (llama-server, :8080)
- **임베딩**: EmbeddingGemma-300m (llama-server, :8081)
- **인덱스**: sqlite-vec 벡터 + FTS5 BM25 + RRF 융합 (단일 `data/manual.db`)

## 의료기기 정확도 설계 원칙

멸균 파라미터를 자신 있게 틀리게 답하는 것은 UX 문제가 아니라 환자 안전 사고다.
이 파이프라인은 그에 맞춰 세 가지 불변조건(invariant)을 유지한다.

1. **표는 머리글과 값이 절대 분리되지 않는다.**
   검색으로 반환되는 모든 표 조각은 열 머리글을 함께 가진다
   ([`tables.py`](src/rag/tables.py)).
2. **안전 지시문은 문장 중간에서 잘리지 않는다.**
   청크 경계는 완결된 지시문 사이에만 놓인다
   ([`chunking.py`](src/rag/chunking.py)).
3. **근거가 없으면 답하지 않는다.**
   설명서에 없는 내용은 추론하지 않고 제조사 문의로 안내한다
   ([`llm_client.py`](src/rag/llm_client.py)).

## 구성요소

| 모듈 | 역할 |
|---|---|
| [`structure.py`](src/rag/structure.py) | 섹션 구조 맵, 표별 머리글 행 수 선언 |
| [`tables.py`](src/rag/tables.py) | PDF 표 → Markdown 복원 (병합 셀 기하학적 해석) |
| [`chunking.py`](src/rag/chunking.py) | 구조 인식 청킹 |
| [`korean.py`](src/rag/korean.py) | Kiwi 형태소 기반 한국어 BM25 정규화 |
| [`search.py`](src/rag/search.py) | 벡터 + BM25 + 에러코드 정확 매칭 → RRF |
| [`evaluate.py`](src/rag/evaluate.py) | 골든셋 평가 및 개선 전후 비교 |
| [`baseline.py`](src/rag/baseline.py) | 1차 구현 동결본 (비교 전용) |

## 실행

```bash
./run_llama_server.sh &        # LLM      :8080
./run_embedding_server.sh &    # 임베딩    :8081

uv run python -m rag.ingest    # data/manual.db 재구축
uv run python -m rag.cli "기구2 코스의 멸균온도는?"
./run_webui.sh                 # http://127.0.0.1:8000
```

> 임베딩 서버는 `-b 2048 -ub 2048`가 필요하다. 구조 인식 청커는 표와 안전
> 지시문을 통째로 유지하므로 일부 청크가 llama-server 기본 물리 배치
> 크기(512 토큰)를 넘는다. 이 값이 작으면 인제스트가 HTTP 500으로 실패한다.

## 평가

```bash
uv run python -m rag.evaluate --compare          # 1차 구현 대비 검색·정답 정확도
uv run python -m rag.evaluate --retrieval-only   # 검색만 (LLM 불필요, 빠름)
uv run python -m rag.evaluate --category error_code
```

`--compare`는 1차 구현 인덱스 스냅샷인 `data/manual_baseline.db`를 읽는다.
이 파일은 현재 코드로 재생성할 수 없으므로 삭제하지 말 것.

골든셋은 [`data/golden_set.json`](data/golden_set.json)에 있으며 58문항이다.
모든 기대값은 PDF 원본 페이지에서 직접 확인해 기입했다.

검색 지표와 정답 지표는 분리해 보고한다. 두 지표는 원인이 다르기 때문이다.
검색 실패는 청킹·인덱싱 문제이고, 검색은 성공했는데 정답이 틀리면 프롬프트
또는 모델 체급 문제다.

거부(refusal) 문항은 정답 문항과 동일하게 엄격히 채점한다. 의료 환경에서는
지어낸 답이 "모르겠다"보다 위험하다.

### 골든셋 유지보수

설명서 개정 시 반드시 골든셋을 함께 갱신하고 `--compare`를 재실행할 것.
평가 결과는 의료기기 소프트웨어 검증 근거 자료로 보존한다.

## 회귀 테스트

```bash
uv run python -m pytest tests/ -q   # 모델 서버 불필요, 수 초 내 완료
```

[`tests/test_invariants.py`](tests/test_invariants.py)는 1차 구현을 위험하게
만들었던 속성들을 실제 PDF에 대해 직접 검증한다. 표 머리글 분리, 안전 지시문
중간 절단, 조사에 의한 BM25 무력화가 재발하면 여기서 실패한다. 평가 채점기
자체도 동일한 적대적 케이스로 검증한다.

## 알려진 한계

- **이미지 전용 콘텐츠 미색인**: p.14 전기배선도는 텍스트가 없어 검색되지
  않는다. p.8 컨트롤 패널의 버튼 아이콘, p.6 외관 그림도 마찬가지다.
  OCR 또는 수기 텍스트화가 필요하다.
- **생성 모델 체급**: Qwen3.5-0.8B는 다열 표 추론에서 불안정하다. 구조 인식
  청킹으로 상당 부분 상쇄했으나, 정확도를 더 끌어올리려면 3B~7B급 상향과
  리랭커 도입이 다음 단계다.
- **표 머리글 선언은 수동이다**: [`structure.py`](src/rag/structure.py)의
  `TABLE_HEADER_ROWS`는 PDF와 대조해 검증한 값이다. 설명서 개정 시 반드시
  재검증해야 한다. 자동 추론으로 대체하지 말 것 — 머리글 행을 잘못 읽으면
  모든 값이 한 열씩 밀려 조용히 틀린 답이 나온다.
