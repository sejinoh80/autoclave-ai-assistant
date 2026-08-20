# 임베딩 모델 교체 가이드 (Raspberry Pi 4 / 2GB)

대상: `EmbeddingGemma-300m` → 더 작은 임베딩 모델
전제: [Raspberry Pi 4 포팅 검토](raspberry-pi-4-porting-review.md) F-1 항목의 후속

---

## 0. 먼저 — 이건 2순위 레버다

교체를 권하기 전에 정직하게 짚고 간다.

**앞선 검토 문서에서 "200MB 이상 절약"이라고 쓴 것은 과장이었다.** 실제로는:

| | 가중치 | compute buffer(`-ub 512` 기준) |
|---|---|---|
| EmbeddingGemma-300m Q4_K_M | ~200–250MB | hidden 768 × 24층 |
| multilingual-e5-small Q8_0 | ~120–130MB | hidden 384 × 12층 (절반 이하) |

**현실적 절약은 가중치 80~130MB + 버퍼 수십 MB, 합계 대략 150~250MB다.**
(모델 파일이 레포에 없어 직접 재지 못했다. 아래 4-③에서 실측한다.)

그리고 이 절약에는 대가가 따른다 — **재인제스트, 골든셋 전면 재검증, 그리고 아래 3절의
512토큰 절벽.** 반면 앞 문서 B-1의 `-b/-ub 2048 → 512`는 **품질 위험 0에 수백 MB**다.

> **권장 순서: B-1을 먼저 적용하고 `free -m`으로 실측한다. 그래도 200MB가 부족할 때만
> 이 문서로 넘어온다.** 임베딩 교체를 첫 카드로 쓰면, 안 해도 될 재검증을 하게 된다.

참고로 흔히 떠올리는 두 가지는 **여기서는 답이 아니다**:
- **Matryoshka 축소(768→256)**: 가중치가 아니라 벡터 테이블만 줄인다. 이 레포의 벡터
  테이블은 98 × 768 × 4B ≈ **300KB**다. 줄여봐야 의미가 없다.
- **더 낮은 양자화**: 이미 Q4_K_M이다. 더 내리면 품질만 잃는다. 오히려 소형 모델일수록
  Q4는 손실이 커서 **교체 후에는 Q8_0을 권한다**(위 표가 Q8 기준인 이유).

---

## 1. 교체하면 함께 바뀌는 것 — 체크리스트

임베딩 모델은 "파일만 바꾸면 되는" 부품이 아니다. 최소 다섯 가지가 연동된다.

| # | 항목 | 현재 값 | 바꿔야 할 곳 | 틀리면? |
|---|---|---|---|---|
| 1 | 벡터 차원 | 768 | `config.EMBED_DIM` | **에러로 즉시 드러남** (안전) |
| 2 | 태스크 프리픽스 | `task: search result \| query: ` / `title: none \| text: ` | `embedding.py` | **조용히 품질만 하락** ⚠ |
| 3 | 풀링 방식 | `--pooling mean` | `run_embedding_server.sh` | **조용히 품질만 하락** ⚠ |
| 4 | 최대 입력 토큰 | 2048 | 청킹 전략 | **조용히 뒷부분 잘림** ⚠ |
| 5 | 인덱스 | `data/manual.db` | 재인제스트 필수 | 차원 다르면 에러, 같으면 ⚠ |

**위험은 전부 "에러 없이 조용히 나빠지는" 2·3·4번에 있다.** 이 레포는 멸균 파라미터를
다루므로, 조용한 품질 하락이 가장 나쁜 실패 모드다. 6절에서 방어책을 다룬다.

---

## 2. 후보 비교

> HuggingFace가 이 작업 환경의 네트워크 정책상 차단되어 config를 직접 조회하지 못했다.
> 아래 수치는 알려진 값 기준이며, **채택 전 4-①에서 반드시 실물로 확인할 것.**

| 모델 | 파라미터 | 차원 | 최대 토큰 | 프리픽스 | 풀링 | 한국어 | Pi 2GB 적합성 |
|---|---|---|---|---|---|---|---|
| **`intfloat/multilingual-e5-small`** | ~118M | 384 | **512** | `query: ` / `passage: ` | mean | 양호 | ✅ 유력 |
| `dragonkue/multilingual-e5-small-ko` | ~118M | 384 | **512** | e5와 동일 | mean | **한국어 튜닝** | ✅ 1순위 후보 |
| `intfloat/multilingual-e5-base` | ~278M | 768 | **512** | 위와 동일 | mean | 양호 | △ 크기 절약 거의 없음 |
| `jhgan/ko-sroberta-multitask` | ~110M | 768 | 512 | 없음 | mean | 한국어 전용 | △ 2021년 모델, 검색 성능 미검증 |
| `BAAI/bge-m3` 계열 (KURE-v1 등) | ~568M | 1024 | 8192 | 없음 | **cls** | 최상급 | ❌ 현재보다 **더 큼** |
| `Qwen3-Embedding-0.6B` | ~595M | 1024 | 32k | instruct | last | 우수 | ❌ LLM보다 무거움 |
| `Alibaba-NLP/gte-multilingual-base` | ~305M | 768 | 8192 | 없음 | cls | 우수 | ❌ llama.cpp 아키텍처 지원 불확실 |
| *(현행)* `embeddinggemma-300m` | ~308M | 768 | **2048** | 전용 | mean | 양호 | — 기준선 |

읽는 법 세 가지:

1. **"한국어 잘하는 모델"을 고르면 대부분 더 커진다.** 한국어 임베딩 리더보드 상위권
   (KURE, bge-m3-ko, arctic-embed-ko)은 전부 bge-m3(568M) 파생이라 **현행보다 무겁다.**
   2GB에서는 애초에 후보가 아니다.
2. **작은 다국어 모델은 어휘 행렬이 몸집을 지배한다.** e5-small은 118M 중 96M
   (250,002 × 384)이 어휘 임베딩이다. EmbeddingGemma는 308M 중 201M
   (262,144 × 768)이 그렇다. 그래서 트랜스포머 층을 아무리 줄여도 절약이 선형으로
   안 따라온다 — 0절의 "150~250MB"가 여기서 나온다.
3. **한국어 전용 모델(32k 어휘)은 어휘 행렬이 작고 한국어 토큰 효율도 좋다.**
   `ko-sroberta` 계열이 512토큰 제약을 덜 받는 이유다. 다만 검색(retrieval) 목적으로
   학습된 모델이 아니라 STS/NLI 기반이라, 이 레포의 골든셋에서 어떻게 나올지는
   **측정 전에는 알 수 없다.**

**1순위 권고: `dragonkue/multilingual-e5-small-ko`** (없거나 접근 불가면
`intfloat/multilingual-e5-small`). 이유는 크기·차원·프리픽스·풀링이 전부 e5 계열로 동일해
**후보 간 갈아끼우기가 코드 변경 없이 가능**하고, GGUF 변환 경로(BERT/XLM-R 아키텍처)가
llama.cpp에서 가장 검증되어 있기 때문이다.

---

## 3. 결정적 제약 — 512토큰 절벽

e5 계열(및 대부분의 소형 다국어 모델)은 **최대 512토큰**이다. 현행 EmbeddingGemma는 2048이다.
이 레포의 청킹은 **2048을 전제로 설계되어 있다.**

README의 첫 번째 불변조건을 다시 보자:

> **표는 머리글과 값이 절대 분리되지 않는다.**

즉 이 청커는 큰 표를 **일부러 통째로** 유지한다. 실측 결과 1,000자를 넘는 청크가 2개 있다:

| chunk id | 페이지 | 내용 | 길이 |
|---|---|---|---|
| **53** | p.11 | **9. 고장내역 및 처리방법 (표, 15행)** | **1,500자** |
| **74** | p.13 | **11. 멸균 및 건조시간(분) (표, 17행)** | **1,011자** |

하필 **이 레포에서 가장 중요한 두 개의 표**다. 에러코드 질의와 멸균시간 질의는
골든셋의 핵심 카테고리이고, README가 "확신에 찬 오답 = 환자 안전 사고"라고 못 박은 바로 그 영역이다.

한국어 1,500자는 XLM-R 토크나이저 기준 대략 600~1,000토큰으로, **512를 넘는다.**
넘으면 llama.cpp는 에러를 내지 않고 **뒷부분을 잘라서 임베딩한다.** 결과적으로
`Err` 뒷번호대 행들이 **벡터 검색에서 사라진다.**

> 다행히 이 레포에는 `search.error_code_search()`의 정확 문자열 매칭(가중치 4.0)과
> Kiwi 정규화 BM25가 있어서 에러코드 질의는 버틴다. 하지만 **"고온 알람이 뜨는데 왜 그래요"
> 같은 의미 기반 질의는 벡터 절반이 죽는다.** 이게 이 교체의 진짜 비용이다.

### 대응 세 가지

**(a) 벡터용 서브윈도우 분할 — 권장, 하지만 스키마 변경이 필요하다**

LLM에 보여주는 텍스트는 표 전체로 유지하고, **벡터만 여러 개** 만든다.
현재 `vec_chunks.rowid = chunks.id` 1:1 전제가 깨지므로 매핑이 필요하다.

```python
# db.py — vec0의 rowid는 자동 증가로 두고, 소속 청크를 별도 컬럼으로
CREATE VIRTUAL TABLE vec_chunks USING vec0(
    chunk_id INTEGER,          -- 메타데이터 컬럼: 여러 벡터가 같은 청크를 가리킬 수 있음
    embedding float[384]
)
```
`search.vector_search()`는 `SELECT DISTINCT chunk_id`로 바꾸고, 같은 청크가 여러 번
히트해도 순위 리스트에는 한 번만 넣는다(RRF 이중 계상 방지).
표를 나눌 때는 **머리글 행을 모든 조각에 복제**해야 한다 — `structure.TABLE_HEADER_ROWS`가
이미 표별 머리글 행 수를 선언하고 있으니 그 값을 재사용하면 된다.

**(b) 2048토큰 모델 유지 — 즉, 교체하지 않는다**

512 이상을 지원하면서 300M보다 작은 다국어 모델은 사실상 없다. 절약분(150~250MB)이
(a)의 작업량과 위험보다 값어치가 없다고 판단되면 이게 정답이다.

**(c) 잘림을 감수하고 측정한다**

가장 싸다. 청크 98개 중 2개만 영향받고, 그 2개는 BM25·정확매칭 보강이 있다.
**단, 반드시 `--retrieval-only` 골든셋으로 손실을 수치화한 뒤에만 채택한다.**
"2개뿐이니 괜찮겠지"는 이 레포에서 허용되는 논거가 아니다.

---

## 4. 교체 절차

### ① 모델 실물 확인 (네트워크 되는 PC에서)

```bash
python3 - <<'PY'
from huggingface_hub import hf_hub_download
import json
p = hf_hub_download("intfloat/multilingual-e5-small", "config.json")
d = json.load(open(p))
for k in ("model_type","architectures","hidden_size","num_hidden_layers",
          "vocab_size","max_position_embeddings"):
    print(k, "=", d.get(k))
PY
```
확인 포인트: `hidden_size`(→ `EMBED_DIM`), `max_position_embeddings`(→ 3절 절벽),
`architectures`(llama.cpp 변환 가능 여부). `1_Pooling/config.json`도 함께 보고
mean인지 cls인지 확정한다.

### ② GGUF 확보

```bash
# llama.cpp 소스에서 직접 변환 (권장 — 출처가 분명하다)
python llama.cpp/convert_hf_to_gguf.py \
    ./multilingual-e5-small --outfile models/e5-small-f16.gguf --outtype f16
./llama.cpp/build/bin/llama-quantize \
    models/e5-small-f16.gguf models/e5-small-Q8_0.gguf Q8_0
ls -lh models/e5-small-Q8_0.gguf     # ← 0절의 추정치를 여기서 실측으로 대체
```
> 소형 모델은 Q4보다 **Q8_0**을 쓴다. 절약분 대비 품질 손실이 크다.

### ③ 코드 변경

```diff
# src/rag/config.py
-EMBED_DIM = 768
+EMBED_DIM = 384          # multilingual-e5-small
-EMBED_MODEL_PATH = MODELS_DIR / "embeddinggemma-300m-Q4_K_M.gguf"
+EMBED_MODEL_PATH = MODELS_DIR / "e5-small-Q8_0.gguf"
```

```diff
# src/rag/embedding.py
-_QUERY_PREFIX = "task: search result | query: "
-_DOCUMENT_PREFIX = "title: none | text: "
+# e5 계열은 비대칭 프리픽스를 요구한다. 빼먹어도 에러가 나지 않고
+# 검색 품질만 조용히 떨어지므로, 인제스트와 질의가 항상 짝을 이뤄야 한다.
+_QUERY_PREFIX = "query: "
+_DOCUMENT_PREFIX = "passage: "
```

```diff
# run_embedding_server.sh
-  -m "$MODEL" --port 8081 -t 4 -c 2048 -b 2048 -ub 2048 --embedding --pooling mean
+  -m "$MODEL" --port 8081 -t 2 -c 512 -b 512 -ub 512 --embedding --pooling mean
```
풀링은 **①에서 확인한 값**을 쓴다. e5 = `mean`, bge 계열 = `cls`. 틀려도 에러는 안 난다.

`db.reset_schema()`가 `EMBED_DIM`을 읽어 `vec_chunks`를 다시 만들므로,
`config.py`만 고치면 스키마는 자동으로 따라온다(`ingest.py`가 매번 `reset_schema`를 호출한다).

### ④ 재인제스트 — **PC에서**

```bash
./run_embedding_server.sh &      # 인제스트 시에는 -b/-ub를 다시 크게 (3절 (a) 미적용 시)
uv run python -m rag.ingest
python3 -c "import sqlite3;print(sqlite3.connect('data/manual.db').execute(
  \"select sql from sqlite_master where name='vec_chunks'\").fetchone()[0])"
# → float[384] 인지 확인
```
> Pi에서는 인제스트하지 않는다. 완성된 `manual.db`를 Pi로 배포한다.

### ⑤ 검증 — 순서를 지킬 것

```bash
uv run python -m pytest tests/ -q                    # 1) 청킹 불변조건 (모델 무관)
uv run python -m rag.evaluate --retrieval-only       # 2) 검색 재현율 — LLM 없이, 빠름
uv run python -m rag.evaluate --category error_code  # 3) 위험 카테고리 집중
uv run python -m rag.evaluate                        # 4) 정답 정확도 전체
```

**2)의 검색 재현율이 교체 전 대비 떨어지면 거기서 중단한다.** 4)까지 가서 정답률로
판단하려 하면 원인이 임베딩인지 프롬프트인지 구분되지 않는다 — README가 두 지표를
분리해 보고하는 이유가 정확히 이것이다.

교체 전 기준선을 **먼저 기록**해두어야 비교가 가능하다:
```bash
uv run python -m rag.evaluate --retrieval-only > eval_before_embeddinggemma.txt
```

---

## 5. ⚠ 반드시 알아야 할 함정: `evaluate --compare`가 오염된다

이게 이 교체에서 가장 위험한 지점이고, 코드를 읽지 않으면 절대 안 보인다.

`baseline.BaselinePipeline`은 **공용 `EmbeddingModel()`을 그대로 쓴다**
(`src/rag/baseline.py:79`). 그런데 이게 조회하는 `data/manual_baseline.db`는
**구 모델로 만든 float[768] 벡터**다(실측 확인, 33청크).

```
data/manual.db          | chunks: 98 | vec_chunks ... float[768]
data/manual_baseline.db | chunks: 33 | vec_chunks ... float[768]
```

따라서 임베딩 모델을 바꾸면:

| 교체 대상 | `evaluate --compare` 결과 |
|---|---|
| **384차원** (e5-small) | 차원 불일치로 **에러** — 시끄럽게 실패한다 (그나마 다행) |
| **768차원** (e5-base 등) | **에러 없이 통과한다. 그리고 숫자가 무의미하다.** ⚠⚠ |

768차원 모델로 바꾸면 **새 모델의 질의 벡터로 구 모델의 문서 벡터를 검색**하게 된다.
두 벡터 공간은 아무 관계가 없으므로 baseline 검색 성능이 사실상 무작위가 되고,
"개선 폭"이 실제보다 크게 부풀려진 채 출력된다.

**그리고 README는 이 숫자를 이렇게 규정한다:**
> 평가 결과는 의료기기 소프트웨어 검증 근거 자료로 보존한다.

부풀려진 개선 폭이 검증 근거로 남는다. 반드시 막아야 한다.

### 방어책: 인덱스에 모델 지문을 박고, 불일치 시 실패시킨다

```python
# db.py
def init_schema(conn, embed_dim=EMBED_DIM) -> None:
    ...
    conn.execute("CREATE TABLE IF NOT EXISTS index_meta (key TEXT PRIMARY KEY, value TEXT)")

def stamp_index(conn, *, model: str, dim: int, query_prefix: str, doc_prefix: str,
                pooling: str) -> None:
    """인제스트가 어떤 임베딩 설정으로 만들어졌는지 기록한다."""
    conn.executemany(
        "INSERT OR REPLACE INTO index_meta(key, value) VALUES (?, ?)",
        [("embed_model", model), ("embed_dim", str(dim)),
         ("query_prefix", query_prefix), ("doc_prefix", doc_prefix),
         ("pooling", pooling), ("schema_version", str(SCHEMA_VERSION))],
    )
    conn.commit()

def assert_index_matches(conn, *, model: str, query_prefix: str, doc_prefix: str) -> None:
    """질의 시점 설정이 인제스트 시점과 다르면 즉시 실패시킨다.

    프리픽스나 모델이 어긋나도 검색은 '동작'하고 품질만 떨어진다. 멸균 파라미터를
    다루는 인덱스에서 그런 조용한 실패는 허용되지 않는다.
    """
    meta = dict(conn.execute("SELECT key, value FROM index_meta").fetchall())
    if not meta:
        raise RuntimeError("인덱스에 임베딩 메타데이터가 없다. rag.ingest로 재구축할 것.")
    for key, actual in (("embed_model", model), ("query_prefix", query_prefix),
                        ("doc_prefix", doc_prefix)):
        if meta.get(key) != actual:
            raise RuntimeError(
                f"인덱스 불일치: {key}가 인제스트 시 '{meta.get(key)}'였는데 "
                f"현재 '{actual}'이다. 인덱스를 재구축하거나 설정을 되돌릴 것."
            )
```

`RAGPipeline.__init__`과 `BaselinePipeline.__init__`에서 이걸 호출하면,
`manual_baseline.db`는 메타데이터가 없으므로 **`--compare`가 즉시, 명확한 메시지로 실패**한다.
"조용히 틀린 숫자"가 "시끄럽게 못 도는 것"으로 바뀐다 — 이 레포의 설계 철학과 같은 방향이다.

> `manual_baseline.db`는 재생성이 불가능하다고 README에 명시되어 있다. 따라서
> **`--compare`는 구 임베딩 모델에서만 유효한 기능**임을 받아들이고 문서에 못 박는 편이 낫다.
> 교체 후의 before/after는 `eval_before_embeddinggemma.txt`(4-⑤) 같은
> **새 기준선 스냅샷**으로 대신한다.

---

## 6. 그 밖의 조용한 실패 지점

| 지점 | 증상 | 방어 |
|---|---|---|
| 프리픽스 불일치 | 에러 없음, 재현율만 하락 | 5절 `assert_index_matches` |
| 풀링 불일치 (mean↔cls) | 에러 없음, 재현율 크게 하락 | `index_meta.pooling` 기록 + 서버 플래그 대조 |
| 정규화 | `search.py`는 "벡터는 L2 정규화되어 있다"를 전제로 L2거리를 코사인처럼 쓴다. llama.cpp는 기본 정규화가 켜져 있지만 **플래그(`--embd-normalize`)로 꺼질 수 있다** | 인제스트 후 벡터 노름을 1개 찍어 확인 |
| 512토큰 잘림 | 에러 없음, 큰 표의 뒷부분만 소실 | 3절 (a) 또는 골든셋 측정 |

정규화 확인:
```bash
python3 -c "
import sqlite3,struct,math,sqlite_vec
c=sqlite3.connect('data/manual.db'); c.enable_load_extension(True); sqlite_vec.load(c)
b=c.execute('select embedding from vec_chunks limit 1').fetchone()[0]
v=struct.unpack(f'{len(b)//4}f', b)
print('dim=',len(v),'L2 norm=', round(math.sqrt(sum(x*x for x in v)),4))  # 1.0 이어야 함
"
```

---

## 7. 결정 기준

교체를 **확정**하는 조건 — 셋 다 충족해야 한다:

1. B-1(`-ub 512`) 적용 후에도 `free -m` 여유가 **200MB 미만**이다.
2. 새 모델의 GGUF 실측 크기가 현행보다 **최소 100MB 이상 작다**(4-② `ls -lh`).
3. `--retrieval-only` 검색 재현율이 교체 전 대비 **하락하지 않았다**
   (특히 `--category error_code`).

**3번이 깨지면 교체하지 않는다.** 이 레포에서 메모리 200MB는 협상 가능하지만
(4GB Pi로 올리면 된다), 멸균 파라미터 검색 재현율은 협상 대상이 아니다.

3번이 아깝게 깨진다면 — 교체 자체를 접기 전에 **3절 (a) 서브윈도우 분할**을 먼저 시도한다.
e5-small의 손실 대부분은 모델 성능이 아니라 512토큰 잘림에서 오기 때문이다.
