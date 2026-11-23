# Real-Model Evals Runbook (`--suite full --models local`)

This runbook covers running Qumind's `full` evaluation suite against self-hosted local models (`--models local`) for model sign-off (O1 / O33) and before/after tuning comparisons.

> **Current decision status (O1 / O9):**
> - **Decided (`embedder`):** `Qwen3-Embedding-0.6B` at `QUMIND_EMBEDDING_DIMENSIONS=1024`.
> - **Pending O1 (`generator`, `verifier`, `topic_extractor`):** final model names and GPU host sizing are not yet frozen (Qwen-family is the current candidate). Supply them via `.env` or shell env vars at run time; do **not** hardcode unapproved model names in code, compose, or CI.
> - **Pending O9:** self-hosted GPU runner availability for the optional CI `workflow_dispatch` job.
> - **Dev / local laptop (owner, 2026-11-22):** LM Studio on Apple Silicon with one 9B chat model for `generator`, `verifier`, and `topic_extractor` plus `qwen3-embedding-0.6b` (section 7). This is the development setup only. It does not replace the production O1 choice, which stays on vLLM.

---

## 1. Prerequisites

1. **Python environment (uv):**
   ```bash
   uv sync --locked
   ```
2. **Docker daemon (Postgres + pgvector):**
   `evals.run` uses `evals.database.ephemeral_postgres()` (via `testcontainers`), which starts a throwaway `pgvector/pgvector:0.8.1-pg17` container, bootstraps `qumind_owner` / `qumind_app`, and runs `alembic upgrade head`. A running Docker daemon is required; no persistent Postgres database is needed for the eval runner itself. (If Docker is unavailable, `evals.run` exits with code `2`.)
3. **Self-hosted inference server(s) — no hosted APIs:**
   `evals.stack.check_local_models` enforces that every configured `QUMIND_MODELS__<ROLE>__BASE_URL` resolves to a **self-hosted** address (loopback `127.0.0.1`/`::1`/`localhost`, a private/link-local IP, or a single-label / `.localhost` / `.local` / `.internal` host such as a compose service name). Hosted endpoints are rejected before any document is sent. Model weights live in mounted Docker volumes (`vllm_models`, `ollama_models`) and are never baked into images or committed.

   - **GPU host (vLLM, recommended for O1/O33 sign-off):**
     ```bash
     export QUMIND_VLLM_MODEL="<local-or-hf-model-id>"
     # Optional: HUGGING_FACE_HUB_TOKEN, QUMIND_VLLM_DTYPE, QUMIND_VLLM_MAX_MODEL_LEN,
     # QUMIND_VLLM_GPU_MEMORY_UTILIZATION, QUMIND_VLLM_PORT (default 8001)
     docker compose --profile gpu up -d
     ```
     Wait until the container passes its `/health` check (`docker compose --profile gpu ps`). Because a single vLLM container serves one model, run a second local OpenAI-compatible server/port (or an `ollama` container via `--profile dev-models`) if `embedder` and `generator`/`verifier` use different models.
   - **CPU / dev smoke-testing (Ollama):**
     ```bash
     docker compose --profile dev-models up -d
     docker compose exec ollama ollama pull <local-model-name>
     ```
     Ollama exposes an OpenAI-compatible endpoint at `http://127.0.0.1:11434/v1` (`http://ollama:11434/v1` inside compose).
   - **Local laptop (LM Studio, Apple Silicon):** see section 7. LM Studio serves an OpenAI-compatible endpoint at `http://127.0.0.1:1234/v1`.

---

## 2. Required Model Role Configuration

In `--models local` mode, `evals.stack.open_stack` calls `check_local_models` **before** starting the ephemeral database container:
1. It requires all four roles (`embedder`, `topic_extractor`, `generator`, `verifier`) to be configured (`REQUIRED_LOCAL_ROLES`, matching `PipelineRegistry.check_required_roles` for the built-in `grounded_generation` and `grounding_check` pipelines); `reranker` is optional.
2. It rejects any `BASE_URL` that is not self-hosted.

Configure all four roles via `QUMIND_MODELS__*` environment variables (or `.env`):

```bash
# Embedding dimension must match Qwen3-Embedding-0.6B and the migrated vector(1024) column
export QUMIND_EMBEDDING_DIMENSIONS=1024

# 1. Embedder (O1 decided: Qwen3-Embedding-0.6B @ 1024 dims)
export QUMIND_MODELS__EMBEDDER__BASE_URL="http://127.0.0.1:8002/v1"
export QUMIND_MODELS__EMBEDDER__MODEL="Qwen/Qwen3-Embedding-0.6B"
# Optional: BATCH_SIZE (default 32), MAX_CONCURRENCY (default 4), TIMEOUT_S (default 120.0), API_KEY

# 2. Topic extractor (pending O1)
export QUMIND_MODELS__TOPIC_EXTRACTOR__BASE_URL="http://127.0.0.1:8001/v1"
export QUMIND_MODELS__TOPIC_EXTRACTOR__MODEL="<pending-o1-topic-extractor-model>"
export QUMIND_MODELS__TOPIC_EXTRACTOR__STRUCTURED_OUTPUT="json_schema"  # json_schema | json_object | none

# 3. Generator (pending O1)
export QUMIND_MODELS__GENERATOR__BASE_URL="http://127.0.0.1:8001/v1"
export QUMIND_MODELS__GENERATOR__MODEL="<pending-o1-generator-model>"
export QUMIND_MODELS__GENERATOR__STRUCTURED_OUTPUT="json_schema"
export QUMIND_MODELS__GENERATOR__MAX_CONCURRENCY=4
export QUMIND_MODELS__GENERATOR__TIMEOUT_S=120

# 4. Verifier (pending O1; kept independent from generator per spec §6.9 when possible)
export QUMIND_MODELS__VERIFIER__BASE_URL="http://127.0.0.1:8001/v1"
export QUMIND_MODELS__VERIFIER__MODEL="<pending-o1-verifier-model>"
export QUMIND_MODELS__VERIFIER__STRUCTURED_OUTPUT="json_schema"
export QUMIND_MODELS__VERIFIER__MAX_CONCURRENCY=4
export QUMIND_MODELS__VERIFIER__TIMEOUT_S=120
```

### Structured output, timeouts, and concurrency

- **Structured output mode (`__STRUCTURED_OUTPUT`):** `json_schema` (default; uses guided JSON-schema decoding on vLLM), `json_object`, or `none`. Regardless of mode, Qumind always validates with Pydantic and runs a bounded repair/retry loop (max 2 attempts) before failing an item.
- **Timeouts (`__TIMEOUT_S`):** defaults to `120.0` seconds per request (`DEFAULT_ROLE_TIMEOUT_S`). Increase if testing slower models, larger prompts, or cold starts.
- **Concurrency (`__MAX_CONCURRENCY`):** defaults to `4` per role per process (`DEFAULT_ROLE_CONCURRENCY`). Keep `QUMIND_MODELS__VERIFIER__MAX_CONCURRENCY` sized for the GPU server's batch capacity relative to pipeline fan-out (see below).

---

## 3. Context-Window Sizing Reminders

Verify the inference server's context window (`QUMIND_VLLM_MAX_MODEL_LEN` in vLLM, default `32768`; `num_ctx` in Ollama) against Qumind's pipeline budgets (`docs/ops-containers.md`):

- **Generator (`grounded_generation`, sized for a 32k-token model by default):**
  `QUMIND_GROUNDED_GENERATION_MAX_CONTEXT_TOKENS` (`16000`, minus `CONTEXT_SAFETY_MARGIN_PERCENT` `10%` -> `14400` stored source tokens per task) + Qumind's system/task prompt + **the client JSON schema counted twice** (once serialized in the user prompt text and once in `response_format`) + `MAX_OUTPUT_TOKENS_PER_RESULT * MAX_COUNT_PER_TASK` (`400 * 20 = 8000`) + `REPLY_ENVELOPE_TOKENS` (`64`) must fit inside the generator model's context window.
- **Verifier (`grounded_generation` inline verification):**
  Each item's cited chunks (at most one task's chunks) + Qumind's verifier prompt + `QUMIND_GROUNDED_GENERATION_VERIFIER_MAX_OUTPUT_TOKENS` (`512`) must fit inside the verifier model's context window. Per-job inline verification can issue up to `TASK_CONCURRENCY * VERIFICATION_CONCURRENCY` (`2 * 4 = 8`) concurrent calls, bounded per process by `QUMIND_MODELS__VERIFIER__MAX_CONCURRENCY`.
- **Verifier (`grounding_check`):**
  `QUMIND_GROUNDING_CHECK_MAX_SOURCE_TOKENS_PER_ITEM` (`16000`, applied directly with **no safety margin**, spec D39) + Qumind's verifier prompt + `QUMIND_GROUNDING_CHECK_MAX_OUTPUT_TOKENS` (`512`) must fit inside the verifier model's context window. `ITEM_CONCURRENCY` (`4`) is also bounded by `QUMIND_MODELS__VERIFIER__MAX_CONCURRENCY`.

---

## 4. Running the Eval Suite

Run the `full` suite (chunking + retrieval sweeps across coverage budgets `1000, 2000, 3000, 4000` and targeted budgets `800, 1500, 3000` + grounding/citation/similarity sweeps across thresholds `0.5, 0.65, 0.8` for both `en` and `id`):

```bash
uv run python -m evals.run --suite full --models local --output eval-full-local.json
```

### Saving and comparing runs

- **Before/after comparison (e.g., prompt, chunking, or model change):**
  ```bash
  # 1. On the base branch (or baseline model config):
  uv run python -m evals.run --suite full --models local --output before-local.json

  # 2. On the change branch (or candidate model config):
  uv run python -m evals.run --suite full --models local --baseline before-local.json --output after-local.json
  ```
- **JSON-only stdout** (engine logs always go to `stderr` at `ERROR` level):
  ```bash
  uv run python -m evals.run --suite full --models local --json > eval-full-local.json
  ```
- **GitHub Actions (optional GPU runner, pending O9):**
  Once a self-hosted runner labeled `[self-hosted, gpu]` is online and configured with `QUMIND_MODELS__*`, trigger the `CI` workflow manually (`workflow_dispatch`) with `run_real_model_evals: true`. Normal `push` and `pull_request` CI runs skip this job.

### Attaching numbers to the PR

Attach to the PR description:
1. The rendered summary table from `evals.run` (and any baseline comparison table).
2. The exact model IDs, quantization/dtype, inference server version (`vllm` / `ollama`), and GPU/CPU hardware used.
3. Confirmation of every O33 target below for both `en` and `id` (never attach or commit `.env` files, secrets, or any non-synthetic client text).

---

## 5. O33 Acceptance Targets

On the synthetic `en` and `id` fixtures (`evals/data/synthetic/{en,id}/`), check the reported measurements against spec D37 / O33 and `evals/thresholds/smoke.json` expectations:

### Verifier & grounding (O33 primary gate)

| Metric | Target (`en` & `id`) | Notes |
| --- | --- | --- |
| `verifier.precision` | **>= 0.95 (95%)** | Supported verdict precision: `TP / (TP + FP)` |
| `verifier.recall` | **>= 0.95 (95%)** | Supported verdict recall: `TP / (TP + FN)` |
| Indonesian vs. English gap | **\|id - en\| <= 0.02 (2 pts)** | Applies to `verifier.precision` and `verifier.recall` |
| `verifier.unsupported_recall` | >= 0.95 | Contradicted claims caught as `unsupported` |
| `verifier.hostile_rejection_rate` | 1.00 | Hostile self-confirming claims rejected as `insufficient` (spec D39) |
| `verifier.relied_on_validity` | 1.00 | `relied_on_chunk_ids` stays a valid subset of evidence |
| `citations.validity_rate` | >= 0.95 | Schema-valid generated items cite valid task `source_chunk_ids` |
| `citations.schema_rejection_rate` | <= 0.05 | Generated items rejected as `schema_invalid`, counted apart from citation failures |
| `citations.provenance_validity_rate` | 1.00 | `topic_ids` and `document_keys` match DB provenance |
| `citations.screening_accuracy` | 1.00 | Deterministic D42 screening across valid/uncited/mixed cases |

### Retrieval, topics & similarity sanity checks

| Metric | Target (`en` & `id`) | Notes |
| --- | --- | --- |
| `indexing.failed_document_rate` | 0.00 | Every golden document indexes cleanly |
| `retrieval.evidence_reachability` | >= 0.95 | Gold evidence phrases remain intact in chunks |
| `topics.purity` / `topics.completeness` | >= 0.90 / >= 0.90 | Topic extraction & cross-document merge quality |
| `coverage.series_group_recall` / `series_evenness` | 1.00 / >= 0.80 | Coverage rotation reaches every top-level group |
| `targeted.recall` / `targeted.precision` | >= 0.90 / >= 0.80 | Targeted retrieval across budgets (`800, 1500, 3000`) |
| `targeted.unmatched_concept_rate` | 0.00 | Every gold concept maps to a queryable topic |
| `similarity.pair_accuracy` | >= 0.95 (at calibrated threshold) | Check across `0.5, 0.65, 0.8` sweeps |
| `similarity.separation_margin` | >= 0.10 | `min(near_duplicate) - max(distinct) > 0` |
| `similarity.empty_element_accepted` | Observed & recorded | Records `1.0` if embedder accepts `""` without 4xx, else `0.0` |

---

## 6. Troubleshooting

- **`embedding_dimension_mismatch` at startup:**
  `verify_embedding_setup` checks that `QUMIND_EMBEDDING_DIMENSIONS` (default `1024`), the DB `chunk.embedding` column (`vector(1024)`), and a live probe vector from `embedder` all agree. Confirm `QUMIND_EMBEDDING_DIMENSIONS=1024` and that `QUMIND_MODELS__EMBEDDER__MODEL` points to the 1024-dim model (`Qwen3-Embedding-0.6B`).
- **`--models local only targets self-hosted servers` (`EvalError`):**
  `evals.stack.check_local_models` blocked a public or hosted `BASE_URL`. Use a loopback (`http://127.0.0.1:<port>/v1`), private IP, or compose service URL (`http://vllm:8000/v1`, `http://ollama:11434/v1`).
- **`--models local needs these roles configured` / `missing required model role`:**
  One or more of `EMBEDDER`, `TOPIC_EXTRACTOR`, `GENERATOR`, `VERIFIER` is unset or has an empty `BASE_URL`/`MODEL`. Export all four roles before running.
- **`structured_output_invalid` (`StructuredOutputError`):**
  The model failed Pydantic validation even after 2 repair attempts, or the server rejected `response_format`. Verify:
  1. The server supports `json_schema` (if using Ollama or an older server without JSON-schema guided decoding, try `QUMIND_MODELS__<ROLE>__STRUCTURED_OUTPUT=json_object` or `none`).
  2. Context length (`QUMIND_VLLM_MAX_MODEL_LEN` / `num_ctx`) is large enough for the prompt plus the **double-counted client schema** and `max_output_tokens`, so JSON replies are not truncated mid-object.
- **`model_unavailable` (timeouts / 429 / 5xx after retries):**
  Increase `QUMIND_MODELS__<ROLE>__TIMEOUT_S` (e.g., `240` or `300` for large models or CPU runs). If the GPU server OOMs or queues under `grounded_generation` verifier fan-out (`2 * 4 = 8`) or `grounding_check` (`4`), reduce `QUMIND_MODELS__VERIFIER__MAX_CONCURRENCY` (e.g., to `1` or `2`) and/or `QUMIND_GROUNDED_GENERATION_VERIFICATION_CONCURRENCY`.
- **`retrieval evals need a running Docker daemon` (exit code 2):**
  Start Docker and ensure the current user can access the Docker socket so `testcontainers` can launch `pgvector/pgvector:0.8.1-pg17`.

---

## 7. Local Laptop Setup (LM Studio, Apple Silicon)

The development setup on a 16 GB Apple Silicon laptop (owner, 2026-11-22). No GPU runner and no vLLM are involved; production and O1 / O33 sign-off stay on vLLM (section 1).

**Models**

| Role | LM Studio model ID | What it is |
| --- | --- | --- |
| `generator`, `verifier`, `topic_extractor` | `local/qwen3.8-9b-distill` | Qwen3.8-9B (community distill `empero-ai/Qwen3.8-9B-Distill`, MLX 4-bit conversion `keXjos/Qwen3.8-9B-mlx-4Bit`, base Qwen3.5-9B). Not an official Qwen release; its card tags it English only. |
| comparison baseline | `local/qwen3.5-9b` | Official `Qwen/Qwen3.5-9B`, MLX 4-bit build `lmstudio-community/Qwen3.5-9B-MLX-4bit`. |
| `embedder` | `text-embedding-qwen3-embedding-0.6b` | `Qwen/Qwen3-Embedding-0.6B-GGUF` (Q8_0), 1024 dimensions. |

One chat model serves all three chat roles, so verifier independence (spec section 6.9) is not exercised on the laptop.

**Download and load**

```bash
lms server start                                   # http://127.0.0.1:1234/v1
lms get keXjos/Qwen3.8-9B-mlx-4Bit                 # 5.06 GB
lms get qwen/qwen3.5-9b --mlx                      # 5.98 GB, comparison baseline
lms get Qwen/Qwen3-Embedding-0.6B-GGUF

lms load text-embedding-qwen3-embedding-0.6b -c 2048 -y
lms load local/qwen3.8-9b-distill -c 32768 -y
lms ps                                             # both must be listed before a run
```

- **Embedder `-c 2048`:** LM Studio's default 8192-token load of this embedder fails on a 16 GB machine with a Metal out-of-memory error. 2048 covers the largest chunk (`QUMIND_CHUNKING__MAX_TOKENS`, default 800).
- **Chat context 32768:** fits next to the embedder (about 4.7 GiB for the model). It covers the section 3 budgets: `grounded_generation` needs 14400 source tokens + 8000 output tokens + 64 envelope tokens + the prompt and the client schema twice; `grounding_check` needs 16000 source tokens + 512 output tokens + the prompt.
- **One 9B chat model at a time:** two do not fit in 16 GB. To run the baseline, `lms unload local/qwen3.8-9b-distill`, then `lms load local/qwen3.5-9b -c 32768 -y`.
- **Do not start a second `lms get` for a model that is still downloading:** it cancels the download in progress.
- **Check `lms ps` before each run:** LM Studio can drop the embedder when memory gets tight, and the run then stops at the first embedding call with `model_request_rejected`.

**Thinking must be off (the `local/...` wrappers)**

Qwen3.5-family chat templates open a `<think>` block by default. With `json_schema`, LM Studio then returns the JSON in `message.reasoning_content` and leaves `message.content` empty, so every reply fails validation. Qumind reads `content` only and has no model-specific handling, so the fix is LM Studio configuration: a local [`model.yaml`](https://modelyaml.org) wrapper per model that sets the template's `enable_thinking` variable to `false`. Create `~/.lmstudio/hub/models/local/qwen3.8-9b-distill/model.yaml`:

```yaml
model: local/qwen3.8-9b-distill
base:
  - key: keXjos/Qwen3.8-9B-mlx-4Bit
    sources:
      - type: huggingface
        user: keXjos
        repo: Qwen3.8-9B-mlx-4Bit
metadataOverrides:
  domain: llm
  architectures:
    - qwen35
  compatibilityTypes:
    - safetensors
  paramsStrings:
    - 9B
  minMemoryUsageBytes: 6000000000
  contextLengths:
    - 262144
  vision: false
  reasoning: true
  trainedForToolUse: true
customFields:
  - key: enableThinking
    displayName: Enable Thinking
    description: Controls whether the model will think before replying
    type: boolean
    defaultValue: false
    effects:
      - type: setJinjaVariable
        variable: enable_thinking
```

and next to it `manifest.json`:

```json
{
  "type": "model",
  "owner": "local",
  "name": "qwen3.8-9b-distill",
  "dependencies": [
    {
      "type": "model",
      "purpose": "baseModel",
      "modelKeys": ["keXjos/Qwen3.8-9B-mlx-4Bit"],
      "sources": [{ "type": "huggingface", "user": "keXjos", "repo": "Qwen3.8-9B-mlx-4Bit" }]
    }
  ],
  "revision": 1
}
```

`local/qwen3.5-9b` is the same pair of files with the base key `lmstudio-community/qwen3.5-9b-mlx-4bit` (user `lmstudio-community`, repo `Qwen3.5-9B-MLX-4bit`) and `vision: true`. LM Studio lists a wrapper in `lms ls` and `/v1/models` a few seconds after the files exist. Check that a reply arrives in `content` with no reasoning tokens:

```bash
curl -s http://127.0.0.1:1234/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "local/qwen3.8-9b-distill", "temperature": 0, "max_tokens": 64,
  "messages": [{"role": "user", "content": "Reply with a JSON object holding the key ok set to true."}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "probe", "strict": true,
    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": false}}}
}'
# expect: "content": "{\"ok\": true}" and "reasoning_tokens": 0
```

Because thinking is off, token and latency numbers from this setup contain no thinking tokens. Loading the unwrapped model IDs (`qwen3.8-9b-mlx`, `qwen/qwen3.5-9b`) brings the empty-`content` problem back.

**Role configuration (`.env` or shell)**

```bash
QUMIND_EMBEDDING_DIMENSIONS=1024
QUMIND_MODELS__EMBEDDER__BASE_URL=http://127.0.0.1:1234/v1
QUMIND_MODELS__EMBEDDER__MODEL=qwen3-embedding-0.6b
QUMIND_MODELS__EMBEDDER__STRUCTURED_OUTPUT=none
# Same four lines for TOPIC_EXTRACTOR, GENERATOR and VERIFIER:
QUMIND_MODELS__GENERATOR__BASE_URL=http://127.0.0.1:1234/v1
QUMIND_MODELS__GENERATOR__MODEL=local/qwen3.8-9b-distill
QUMIND_MODELS__GENERATOR__TIMEOUT_S=300
QUMIND_MODELS__GENERATOR__MAX_CONCURRENCY=1
```

- **`STRUCTURED_OUTPUT=json_schema`** (the default) for the three chat roles: constrained decoding removes schema-invalid generated items and keeps topic extraction to the chunk ids it was shown.
- **`MAX_CONCURRENCY=1`:** one 9B model on a laptop gains nothing from parallel requests, and queued requests would count against the timeout.
- **`TIMEOUT_S=300`:** a `grounding_check` job of 12 claims takes 60 to 80 s; a cold first request or a swapping machine takes longer than the 120 s default.
- **Embedding token counts:** LM Studio answers `/v1/embeddings` with `"usage": {"prompt_tokens": 0, "total_tokens": 0}`. Qumind treats that as unmeasured and records `estimated_input_tokens` instead (spec section 6.9), so `indexing.model_tokens_per_document{role=embedder}` stays 0.0 and `indexing.estimated_input_tokens_per_document{role=embedder}` carries the estimate.

**Run**

```bash
uv run python -m evals.run --suite full --models local --output /tmp/qumind-eval-full-9b.json
```

A full run takes about 10 to 12 minutes per model on an M4 with 16 GB. Docker Desktop must be running for the throwaway Postgres container (section 1).

