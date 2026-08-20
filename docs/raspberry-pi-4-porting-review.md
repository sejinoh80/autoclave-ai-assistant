# Raspberry Pi 4 Model B (2GB) 포팅 적합성 검토

대상: 현재 `main` 구현 (x86-64 PC에서 동작 중)
목표 하드웨어: Raspberry Pi 4 Model B, RAM 2GB, Cortex-A72 4코어 (ARMv8.0-A), microSD 부팅

결론부터: **검색 계층(sqlite-vec + FTS5 + RRF)은 Pi에서 아무 문제가 없다.**
병목과 위험은 전부 (1) 모델 서버 두 개의 메모리 합계, (2) aarch64 빌드 재현성,
(3) Pi 속도를 전제로 하지 않은 타임아웃·컨텍스트·동시성 설정에 몰려 있다.
현 상태 그대로 옮기면 **실행 자체가 안 되고**(바이너리 아키텍처), 빌드를 해결해도
2GB에서는 OOM 경계에 걸린다.

---

## 0. 규모 실측 (Pi에서 문제가 되지 *않는* 것)

| 항목 | 실측값 | Pi 영향 |
|---|---|---|
| 청크 수 | 98 | 없음 |
| 벡터 테이블 | 98 × 768 × float32 ≈ 300KB | 없음 |
| `data/manual.db` | 3.3MB | 없음 |
| 전체 본문 | 29,182자 | 없음 |
| 정적 웹UI | 20KB, 외부 CDN 참조 0건 | 없음 (완전 오프라인 OK) |

sqlite-vec은 98행 브루트포스 스캔이라 밀리초 단위다. `EMBED_DIM`을 Matryoshka로
줄이는 등의 인덱스 최적화는 **불필요하다**. 이 레포에서 아낄 메모리는 인덱스가
아니라 모델 쪽에 있다.

---

## A. 차단 이슈 (이대로는 Pi에서 실행 불가)

### A-1. `llama-server` 바이너리가 x86-64로 커밋되어 있고, 빌드 절차가 없다

```
llama.cpp/build/bin/llama-server: ELF 64-bit LSB pie executable, x86-64
```

- Pi(aarch64)에서 실행 불가. `.gitmodules` 없음, llama.cpp 소스 없음, 빌드 스크립트 없음,
  커밋 SHA 고정 없음 → **Pi에서 무엇을 빌드해야 하는지 레포가 말해주지 않는다.**
- 빌드 바이너리를 git에 커밋한 것 자체가 포팅을 막는 구조다.

조치:
1. `llama.cpp/`를 서브모듈로 고정하거나, 최소한 검증한 커밋 SHA를 문서에 박아둔다.
2. `llama.cpp/build/`를 `.gitignore`에 넣고 커밋된 바이너리를 제거한다.
3. aarch64 빌드 스크립트를 추가한다. **Cortex-A72는 ARMv8.0-A라 `dotprod`도 `i8mm`도 없다.**
   Q4_0 repack 계열 가속 커널을 쓸 수 없으므로 Q4_K_M의 실효 속도 기대치를 낮게 잡아야 한다.

```bash
# Pi 4 (64-bit Raspberry Pi OS 필수, 32-bit 사용자 공간은 논외)
cmake -B build -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=ON -DLLAMA_CURL=OFF   # 또는 -DCMAKE_C_FLAGS="-mcpu=cortex-a72+crc"
cmake --build build -j2   # -j4는 2GB에서 컴파일러가 OOM 날 수 있다
```
> `-j4` 링크 단계에서 메모리가 터지면 PC에서 크로스 컴파일하거나 zram을 먼저 켠다.

### A-2. 플래그 호환성이 빌드 리비전에 묶여 있다

`run_llama_server.sh`가 쓰는 `--reasoning off`, `--cache-reuse`, `--dry-multiplier`는
llama.cpp 리비전에 따라 이름이 다르거나(`--reasoning-budget 0`, `--reasoning-format none`)
존재하지 않는다. Pi에서 새로 빌드하면 리비전이 바뀌므로 **전 플래그를 재검증해야 한다.**
A-1의 SHA 고정이 선행되지 않으면 이 문제는 계속 재발한다.

### A-3. 2GB 메모리 예산이 경계선을 넘는다

현재 구성은 **모델 서버 두 개를 상시 상주**시킨다.

| 구성요소 | 추정치 (실측 필요) |
|---|---|
| Qwen3.5-0.8B Q4_K_M 가중치 | ~0.6GB |
| embeddinggemma-300m Q4_K_M 가중치 | ~0.25GB |
| LLM KV 캐시 (`-c 4096`, k/v q8_0) | 수십 MB |
| **임베딩 서버 compute buffer (`-b 2048 -ub 2048`)** | **수백 MB — 기본(512) 대비 배치 4배** |
| Python + Kiwi + sqlite-vec 프로세스 | ~0.3GB |
| OS (Raspberry Pi OS Lite, headless) | 0.15~0.25GB |

합계 대략 **1.4~1.8GB / 가용 약 1.85GB**. 데스크톱 이미지(GUI)를 쓰면 확정적으로 OOM이다.
Lite + headless여도 여유가 100~400MB밖에 안 남아, 브라우저 새로고침 한 번으로 동시 요청이
겹치면 그대로 넘어간다.

실측 명령:
```bash
# 두 서버 기동 후
for p in $(pgrep -f llama-server); do
  echo "$p $(awk '/VmRSS/{print $2" kB"}' /proc/$p/status)"
done
free -m
```

---

## B. 높은 우선순위 (실행은 되지만 Pi에서 깨지거나 못 쓸 수준)

### B-1. 임베딩 서버의 `-b 2048 -ub 2048`은 Pi 런타임에 불필요하다

이 값이 필요한 이유는 README에 정확히 적혀 있다 — **인제스트 시 긴 표 청크를 통째로
임베딩해야 하기 때문**이다. 그런데:

- `data/manual.db`는 이미 git에 커밋되어 있고, PC에서 재생성 가능하다.
- **Pi에서 인제스트를 돌릴 이유가 없다.** Pi의 임베딩 서버는 **짧은 질의 하나**만 임베딩한다.

즉 Pi 런타임에서는 배치를 키울 필요가 전혀 없고, 그 대가로 수백 MB를 태우고 있다.

```bash
# Pi 전용 임베딩 서버 (질의 전용)
exec "$BINARY" -m "$MODEL" --port 8081 \
  -t 2 -c 512 -b 512 -ub 512 --embedding --pooling mean
```
> 단, 이렇게 하면 **Pi에서는 `rag.ingest`를 실행할 수 없다.** 이건 결함이 아니라
> 의도된 분리이며, "인덱스는 PC에서 빌드해 Pi로 배포한다"를 README에 명시해야 한다.
> 현재 README는 Pi/PC 구분 없이 인제스트 절차만 안내한다.

### B-2. 스레드 오버서브스크립션 (8 threads / 4 cores)

- LLM `-t 4` + 임베딩 `-t 4` = 8. 질의 처리 중 두 서버가 겹치면 컨텍스트 스위칭 손해.
- **Kiwi도 기본 num_workers가 CPU 코어 수**라 스레드를 더 만든다.

조치: 임베딩 `-t 2`, LLM `-t 4` 유지(또는 `-t 3`), `Kiwi(num_workers=1)`.
llama.cpp 빌드에 `--poll 0`이 있으면 유휴 busy-wait도 함께 끈다. 최적값은 실측으로 정한다.

### B-3. 타임아웃이 Pi 속도를 전제하지 않았다

```python
LLM_REQUEST_TIMEOUT = 120.0
EMBED_REQUEST_TIMEOUT = 60.0
```

Pi 4에서 0.8B Q4_K_M은 (A-1의 dotprod 부재 때문에도) 프리필이 특히 느리다.
현재 프롬프트는 시스템 프롬프트 약 400토큰 + 컨텍스트 8청크다. 여기에 `max_tokens=512`
생성이 붙으면 한 답변이 분 단위로 넘어갈 수 있다.

- 웹UI는 스트리밍(`stream=True`)이라 타임아웃이 "청크 간 간격"에 걸려 비교적 관대하다.
- **`rag.cli`와 `rag.evaluate`는 비스트리밍**이라 120초 하드 타임아웃에 그대로 걸린다.
  골든셋 58문항 평가는 Pi에서 시간 단위가 되므로, 평가는 PC에서 돌리는 것으로 문서에 고정한다.
- 임베딩 서버 **첫 요청**은 microSD에서 모델을 mmap 로드하는 시간이 얹힌다. 60초도 아슬아슬하다.

조치: 두 타임아웃을 환경변수로 빼고 Pi 기본값을 크게(LLM 300초 이상) 잡은 뒤 실측으로 조인다.

### B-4. 컨텍스트 오버플로우 가드가 없다

`FINAL_TOP_K = 8`, `MAX_CHUNK_CHARS = 1400` → 이론적 최대 11,200자.
실제 DB의 상위 8개 청크 합은 **7,436자**(최대 단일 청크 1,500자 — 고장내역 표).
한국어 기준 대략 4,000~5,000토큰이고, 여기에 시스템 프롬프트가 더 붙는다.

- `-c 4096`에서 **초과 가능**하다. llama-server는 조용히 자르지 않고 오류를 낸다.
- 그리고 Pi에서 메모리를 아끼려 `-c 2048`로 내리는 순간 **상시 발생**한다.

현재 `llm_client._build_prompt()`에는 어떤 예산 계산도 없다. 조치:

```python
# 예: 문자 예산으로 하위 순위부터 잘라낸다 (RRF 순위가 낮은 것부터 버림)
CONTEXT_CHAR_BUDGET = 4000

def _fit(contexts: list[str], budget: int = CONTEXT_CHAR_BUDGET) -> list[str]:
    kept, used = [], 0
    for c in contexts:
        if used + len(c) > budget:
            break
        kept.append(c); used += len(c)
    return kept
```
정확도가 걸린 부분이므로 문자 근사가 불안하면 llama-server의 `/tokenize`로 실측한다.
**잘린 사실은 UI에 표시해야 한다** — 표의 뒷줄이 조용히 빠지면 이 레포가 지키려는
"표 머리글과 값 분리 금지" 불변조건이 프롬프트 단계에서 무너진다.

### B-5. 웹UI가 요청마다 파이프라인을 새로 만들고, 동시성 제한이 없다

`webui.py:do_POST`가 매 요청 `RAGPipeline()`을 생성한다 → sqlite 커넥션 + sqlite-vec
확장 로드가 매번 반복되고, `ThreadingHTTPServer`는 스레드 수 제한이 없다.
LLM 서버는 `-np 1`이라 어차피 직렬 처리되므로, 동시 요청은 이득 없이 메모리만 먹는다.
2GB에서는 이게 OOM 트리거가 된다.

조치: 파이프라인 싱글턴 + `threading.Semaphore(1)`로 생성 요청 직렬화, 대기 중임을 UI에 표시.

### B-6. 운영 절차가 없다 (systemd / 헬스체크)

현재는 `./run_llama_server.sh &` 뿐이다. Pi는 무인·상시 운용이 목표일 텐데:

- 부팅 자동 기동 없음, 크래시 재기동 없음.
- 모델 로드 완료 전에 웹UI가 뜨면 첫 질의가 실패한다. `/health` 폴링 없음.
- 서버 미기동 시 예외 문자열이 그대로 UI에 노출된다(`{"type":"error","error": str(e)}`).
  의료 현장 사용자에게는 "멸균기 지원 시스템 준비 중입니다" 수준의 메시지가 맞다.

조치: 세 개의 systemd 유닛(llm / embed / webui)에 `Restart=on-failure`, `After=`,
`MemoryMax=`, OOM killer 우선순위(웹UI가 먼저 죽고 LLM이 살아남도록) 설정.
webui 기동 전 `curl -sf localhost:8080/health` 대기 루프.

### B-7. `HOST = "127.0.0.1"` 하드코딩

헤드리스 Pi를 다른 PC/태블릿에서 접속해 쓸 거라면 현재 구조로는 접속이 안 된다.
환경변수로 빼되, `0.0.0.0` 노출 시에는 방화벽/접근 제어를 함께 정해야 한다(의료 환경).

---

## C. 중간 우선순위

### C-1. 런타임 의존성과 인제스트 의존성이 섞여 있다

| 패키지 | 실제 사용처 | Pi 런타임 필요? |
|---|---|---|
| `pymupdf` | `chunking.py`, `pdf_loader.py` | ❌ 인제스트 전용 |
| `tqdm` | `ingest.py` | ❌ 인제스트 전용 |
| `numpy` | **어디에서도 import 안 함** | ❌ 선언만 남은 잔재 |
| `sqlite-vec`, `requests`, `kiwipiepy` | 검색/생성 경로 | ✅ |

`requirements-runtime.txt`로 분리하고 `numpy`는 제거한다. Pi 설치 시간·디스크·메모리가
모두 줄고, 무엇이 기기에서 도는지가 명확해진다.
(aarch64 휠은 세 패키지 모두 PyPI에 존재하므로 소스 빌드 걱정은 없다:
`sqlite_vec-0.1.9-...manylinux2014_aarch64.whl`, `kiwipiepy-0.23.2-cp39-abi3-...aarch64.whl`,
`pymupdf-1.28.2-cp310-abi3-manylinux_2_28_aarch64.whl` — 후자는 glibc ≥ 2.28이라 Bookworm/Bullseye 모두 OK.)

### C-2. Kiwi의 비용 대비 효과를 Pi 기준으로 재평가할 것

`kiwipiepy_model`은 88MB이고 로드 시 RSS는 그보다 크다. 그런데 **런타임에 Kiwi가 하는 일은
질의 한 줄 토크나이즈뿐**이다(문서 측은 인제스트 때 이미 끝났다).
2GB에서 이 비용은 무시할 수 없다.

- 최소 조치: `Kiwi(num_workers=1)`, 그리고 RSS 실측.
- 지연 로드는 이미 되어 있다(`_get_kiwi()`) — 대신 **첫 질의만 수 초 느리다.**
  기동 시 워밍업 호출을 한 번 넣는 편이 현장 체감에 낫다.
- 메모리가 끝내 부족하면 질의 정규화를 경량 규칙으로 대체하는 선택지가 있으나,
  **반드시 `--retrieval-only` 골든셋으로 손실을 측정한 뒤에** 결정한다.
  `korean.py`의 주석대로 BM25는 에러코드·스펙값을 잡는 절반이다. 감으로 빼면 안 된다.

### C-3. `config.py`에 죽은 상수가 남아 오독을 부른다

`N_CTX`, `N_THREADS`, `N_GPU_LAYERS`, `LLM_MODEL_PATH`, `EMBED_MODEL_PATH`는
**코드 어디에서도 쓰이지 않는다.** 실제 설정은 셸 스크립트의 플래그다.
포팅하는 사람이 `config.py`의 `N_THREADS = 4`를 고치고 아무것도 안 바뀌는 걸 보며
시간을 버릴 구조다. 제거하거나, 셸 스크립트가 config에서 값을 읽도록 단일화한다.

### C-4. 서버 URL/포트/타임아웃에 환경변수 오버라이드가 없다

Pi에서 튜닝하려면 소스를 고쳐야 한다. `os.environ.get`으로 기본값만 감싸면 된다.

### C-5. README 포트 불일치

README는 `http://127.0.0.1:8000`, `webui.py`는 `PORT = 8090`.

### C-6. 저장매체와 발열

- microSD에 모델을 두면 최초 로드에서 ~0.9GB를 읽는다(수십 초). 메모리 압박 시 mmap
  페이지가 회수되면 추론 중 재읽기로 스래싱한다. **USB SSD 권장.**
- 스왑을 SD에 크게 잡는 것은 역효과다. 필요하면 zram을 쓴다.
  단, 모델 가중치는 mmap이라 스왑이 아니라 페이지 캐시에서 회수된다 — `--no-mmap`은 쓰지 말 것.
- 4스레드 지속 추론은 80°C 스로틀링에 걸린다. 방열판/팬 필수, `vcgencmd get_throttled`로 확인.

### C-7. Python sqlite3 전제 확인

`db.get_connection()`은 `enable_load_extension`을 쓴다. Raspberry Pi OS의 배포판 Python은
기본 활성이지만, 직접 빌드하거나 일부 배포 이미지에서는 비활성이라 여기서 즉사한다.
FTS5도 마찬가지다. 기동 전 self-check를 넣어두면 현장 진단이 쉬워진다.

```bash
python3 -c "import sqlite3,sqlite_vec;c=sqlite3.connect(':memory:');
c.enable_load_extension(True);sqlite_vec.load(c);
c.execute(\"create virtual table t using fts5(x)\");print('ok')"
```

---

## D. 지금 구조에서 잘 되어 있는 점 (유지할 것)

- **모델을 in-process로 로드하지 않고 HTTP 서버로 분리한 설계.** Pi 포팅에서 이게 가장 큰 자산이다.
  프로세스별 메모리 격리, 개별 재시작, systemd `MemoryMax` 적용이 전부 가능하다.
- **웹UI가 외부 CDN을 전혀 참조하지 않는다.** 완전 오프라인 기기에서 그대로 뜬다.
- **인덱스가 단일 파일이고 git에 커밋되어 있다.** Pi에서 인제스트를 돌릴 필요가 없다(B-1의 전제).
- **검색 규모가 작다.** 98청크/300KB 벡터 — Pi에서 검색 지연은 사실상 0이다.
- **스트리밍 응답.** 프리필 대기는 여전하지만 생성 구간 체감은 크게 낫다.

---

## E. 권장 실행 순서

1. **A-1/A-2**: llama.cpp 커밋 고정 + aarch64 빌드 스크립트, 커밋된 x86 바이너리 제거, 플래그 재검증.
2. **B-1**: Pi 전용 실행 스크립트 분리(임베딩 `-c/-b/-ub 512`, `-t 2`), "인덱스는 PC에서 빌드" 문서화.
3. **실측 라운드** — 여기서 나온 숫자로 나머지를 정한다:
   - 서버별 RSS, `free -m`, 동시 요청 시 피크
   - TTFT / tok/s / 프리필 시간 (대표 질의 5개: 에러코드, 멸균시간 표, 안전수칙, 거부 케이스, 일반 질의)
   - `vcgencmd get_throttled`
4. **B-3/B-4**: 타임아웃 재설정 + 컨텍스트 예산 가드(+ 잘림 표시).
5. **B-5/B-6/B-7**: 파이프라인 싱글턴 + 직렬화, systemd 유닛, 헬스체크, HOST 환경변수화.
6. **C-1/C-3/C-4/C-5**: 의존성 분리, 죽은 상수 정리, 환경변수화, README 정정.
7. **검증**: PC에서 `--retrieval-only` 및 전체 골든셋을 돌려 **회귀 없음**을 확인.
   Pi에서는 대표 질의 스모크 테스트만. 평가 결과는 의료기기 소프트웨어 검증 근거로 보존한다(README 정책 유지).

---

## F. 2GB에 끝내 안 들어갈 경우의 대안 (우선순위 순)

1. **임베딩 모델 교체.** embeddinggemma-300m은 308M 파라미터 중 201M(262k 어휘 × 768)이
   임베딩 행렬이다. 더 작은 다국어 임베더(multilingual-e5-small 등)로 바꾸면
   가중치 80~130MB + compute buffer를 합쳐 **대략 150~250MB** 절약된다.
   **단 재인제스트 + 골든셋 재평가가 필수**이고(`EMBED_DIM`도 함께 바뀐다),
   소형 다국어 모델은 대부분 **최대 512토큰**이라 1,000자 넘는 표 청크 2개가 잘린다.
   절차·후보 비교·함정은 [임베딩 모델 교체 가이드](embedding-model-swap-guide.md) 참조.
   B-1의 `-ub 512`가 위험 0에 절약 폭은 더 크므로 **반드시 그것부터 적용하고 실측할 것.**
2. **임베딩 서버 온디맨드 기동.** 상주를 포기하고 질의 시 기동 → 첫 응답에 로드 시간이 얹힌다. 비권장.
3. **BM25 단독 운용(벡터 절반 제거).** 임베딩 서버를 아예 안 띄우면 가장 크게 절약된다.
   이 레포의 Kiwi 정규화 BM25는 에러코드·스펙값에 강하므로 손실이 생각보다 작을 수 있다.
   **반드시 `rag.evaluate --retrieval-only`로 검색 재현율 손실을 수치로 확인한 뒤에만** 채택한다.
4. **Pi 4 2GB 대신 4GB/8GB.** 위 트레이드오프를 전부 없앤다. 하드웨어가 협상 가능하면
   이게 가장 싼 해법이다 — 현 설계는 4GB에서는 조정 없이도 편하게 돈다.

---

## 부록: 이 검토에서 실측/확인한 사실

- `file llama.cpp/build/bin/llama-server` → `ELF 64-bit LSB pie executable, x86-64`
- `data/manual.db`: 98 청크 / 최대 청크 1,500자 / 상위 8개 합 7,436자 / 전체 29,182자
- 콘텐츠 타입 분포: `table_row` 68, `text` 20, `table` 9, `toc` 1
- `numpy`는 `requirements.txt`/`pyproject.toml`에 선언되어 있으나 소스 어디에서도 import되지 않음
- `N_CTX`/`N_THREADS`/`N_GPU_LAYERS`/`LLM_MODEL_PATH`/`EMBED_MODEL_PATH`는 `config.py` 외 참조 0건
- README의 웹UI 포트(8000)와 `webui.py`의 `PORT`(8090) 불일치
- `src/rag/static/index.html`에 외부 호스트 참조 0건 (오프라인 동작 가능)
- PyPI에 `sqlite-vec` / `kiwipiepy` / `pymupdf` 모두 linux aarch64 휠 존재
- `kiwipiepy_model` 0.23.0 배포 크기 88MB

> 메모리·속도 관련 수치 중 모델 가중치 크기와 compute buffer는 **추정치**다.
> `models/` 디렉터리가 레포에 없어 직접 측정하지 못했다. E-3의 실측 라운드에서
> 확정한 뒤 이 문서를 갱신할 것.
