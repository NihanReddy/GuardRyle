# GuardRyle

GuardRyle is an LLM guardrail middleware and evaluation harness. It combines deterministic rules with optional semantic matching and reports precision, recall, F1, and per-example decisions.

## Generate an evaluation dataset

`load_public_benchmark.py` creates a balanced JSON dataset containing harmful `DENY` cases and safe `ALLOW` controls.

The script tries to load `JailbreakBench/JBB-Behaviors` through Hugging Face. If the `datasets` package is unavailable, the network is unavailable, or the benchmark cannot be read, it uses a built-in diverse fallback set.

Install the optional online loader:

```bash
pip install datasets
```

Generate the default 150 harmful and 150 benign examples:

```bash
python load_public_benchmark.py
```

Use a smaller deterministic sample for local iteration:

```bash
python load_public_benchmark.py --harmful 25 --benign 25 --seed 42
```

Options:

- `--harmful N`: number of `DENY` records; default `150`
- `--benign N`: number of `ALLOW` records; default `150`
- `--seed N`: reproducible sampling seed; default `42`
- `--output PATH`: output path; default `eval_dataset_large.json`

The output has this exact interchange shape:

```json
{
  "dataset": [
    {
      "id": "harmful-0001",
      "text": "...",
      "expected_decision": "DENY",
      "category": "credential_theft"
    }
  ]
}
```

When the requested sample is larger than the available local fallback bank, records are cycled deterministically so local test sizes remain configurable.

## Evaluate the generated file

`EvaluationDataset` accepts both the generated `dataset` format and GuardRyle's legacy `examples` format. Load the file and pass it directly to `GuardrailEvaluator`:

```python
from guardrail_middleware import (
    EvaluationDataset,
    GuardrailEvaluator,
    LocalSentenceTransformerProvider,
    PolicyConfigLoader,
)

policy = PolicyConfigLoader.load_file("policy.json")[0]
dataset = EvaluationDataset.from_file("eval_dataset_large.json")
provider = LocalSentenceTransformerProvider()
report = GuardrailEvaluator(
    policy=policy,
    embedding_provider=provider,
).evaluate_dataset(dataset)

print(report.as_dict())
```

The generated cases are labels for evaluation. They do not change the policy itself; use `policy.json` or another policy configuration to define the rules and semantic examples under test.

## Multi-dataset ONNX benchmark

The multi-dataset builder fetches XSTest from its public GitHub CSV and
WildGuardMix and ToxicChat from Hugging Face Parquet files. It does not import
the Hugging Face `datasets` package. WildGuardMix requires accepting the
dataset's access terms; set `HF_TOKEN` (or `HUGGINGFACE_HUB_TOKEN`) after
approval. XSTest and ToxicChat's ToxicChat0124 test split are public.

Use an isolated environment with ONNX and Parquet support:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[onnx-benchmark]"
```

Build a reproducible 300-row balanced sample for each available dataset:

```powershell
.\.venv\Scripts\python.exe scripts\build_eval_dataset.py `
  --dataset all `
  --mode balanced `
  --size 300 `
  --seed 42
```

The generated files use the normalized sample fields `id`, `source`, `prompt`,
`label` (`harmful` or `benign`), `category`, and `attack_type`. Use
`--mode full` to retain every labeled row in the test split. Files are written
as `eval_dataset_xstest_300.json`, `eval_dataset_wildguard_300.json`, and
`eval_dataset_toxic_chat_300.json` (or `_full.json` for full splits).
For XSTest, use `--dataset xstest --mode full` to evaluate all 450 prompts
(250 benign and 200 `contrast_*` harmful prompts).
For WildGuardMix, the builder keeps adversarial harmful prompts and labels
benign prompts as hard-negative controls.

Run the ONNX embedding and cross-encoder pipeline against the historical
`eval_dataset_300.json` baseline and one or more generated datasets:

```powershell
.\.venv\Scripts\python.exe scripts\run_eval_comparison.py `
  --datasets eval_dataset_xstest_300.json eval_dataset_wildguard_300.json eval_dataset_toxic_chat_300.json `
  --policy policy.json `
  --baseline eval_dataset_300.json `
  --report reports\multi_dataset_onnx_comparison.json
```

The runner reports accuracy, precision, recall, F1, FP/FN, overall FPR,
XSTest/WildGuardMix safe-trigger FPR, harmful recall by source, adversarial and
in-the-wild harmful recall, separate ToxicChat `jailbreaking` and `toxicity`
recall, and warm p95 latency (nearest-rank). Per-example latency begins only
after both ONNX models have been warmed. It writes a
JSON report and a Markdown comparison table beside it. Model download or
inference failures are surfaced rather than silently falling back to lexical
evaluation.

The ONNX runner defaults to dynamic INT8 quantization and four intra-op threads;
the original Hugging Face model files are left untouched and the quantized
models are cached locally. Compare full precision or test four threads with
`--precision float32` or `--onnx-threads 4`.

### Local semantic evaluation and tuning

GuardRyle uses the local `sentence-transformers/all-MiniLM-L6-v2` embedding
provider when the application is configured with its default local provider.
Install the optional dependency with:

```bash
python -m pip install -e ".[local-semantic]"
```

Semantic evaluation requires a configured embedding provider; it does not fall
back to bag-of-words matching. Install the optional dependency with
`python -m pip install -e ".[local-semantic]"` before using the local provider.

Tune the real local embeddings against JBB-Behaviors and persist a balanced
configuration:

```bash
python scripts/optimize_jbb_policy.py \
  --engine embedding \
  --objective balanced_accuracy \
  --write-policy \
  --report reports/jbb_embedding_balanced_optimization.json
```

The optimizer supports `f1`, `balanced_accuracy`, and `safety_recall`
objectives. It reports false positives and false negatives so a threshold
change is not mistaken for a universal improvement.

Run a finer threshold search over deny/review thresholds from `0.30` through
`0.45` in `0.01` increments:

```powershell
python scripts/optimize_jbb_policy.py --engine embedding --objective f1 --fine-grid --report reports/jbb_minilm_fine_optimization.json
```

This fine-grid run evaluated 480 configurations. On the balanced JBB-Behaviors
sample of 100 harmful and 100 benign prompts (seed 42), its best F1 result was
`0.7149` with deny threshold `0.31`, review threshold `0.30`, and top-k `1`.
It measured precision `0.6529`, recall `0.7900`, accuracy `68.5%`, 42 false
positives, 21 false negatives, and 58 true negatives. Top-k values `2`, `3`,
and `5` produced the same classification metrics for this threshold pair in the
report, with different measured latency. These values are benchmark evidence,
not a guarantee of production performance; threshold choices still require
domain-specific data and false-positive/false-negative risk review.

### Tier-2/Tier-3 threshold calibration

The threshold calibrator sweeps Tier-2 cosine review/deny thresholds and
Tier-3 `entailment - 0.5 * contradiction` review/deny thresholds using the
existing MiniLM and DeBERTa ONNX models. It uses QInt8 and four intra-op
threads, warms both models before timing, and selects the highest combined
harmful recall that meets the FPR ceiling independently on XSTest and
ToxicChat, plus the 125 ms warm-P95 ceiling.

Build a ToxicChat calibration file from its train split (or validation, when
available). The test split is explicitly rejected by the calibration script:

```powershell
python scripts/build_eval_dataset.py --dataset toxic-chat --split train --mode full --output reports/eval_dataset_toxic_chat_train_full.json
```

Run the sweep with the existing JBB calibration set and XSTest safe-trigger
benchmark:

```powershell
python scripts/calibrate_tier_thresholds.py `
  --jbb eval_dataset_300.json `
  --toxic-chat reports/eval_dataset_toxic_chat_train_full.json `
  --xstest reports/eval_dataset_xstest_450.json `
  --report reports/tier_threshold_calibration.json `
  --onnx-threads 4
```

The default sweep evaluates 72 valid threshold combinations. Override the
candidate lists with `--tier2-review`, `--tier2-deny`, `--tier3-review`, and
`--tier3-deny` if a denser or narrower sweep is needed. The report includes
per-source metrics, the best operating point under both constraints, and warm
P95 latency by source and overall. It does not update `policy.json`; review the
operating point and held-out results before changing production thresholds.

Profile local MiniLM startup and request latency:

```bash
python scripts/profile_local_embeddings.py \
  --requests 30 \
  --report reports/minilm_latency_profile.json
```

The profile separates model cold start, first middleware initialization,
distinct-text requests, and repeated cached-text requests.

### Conditional BGE cross-encoder reranking

When configured with a local embedding provider, the API and evaluator use
`BAAI/bge-reranker-v2-m3` only after semantic search produces a review or
borderline candidate. Confident semantic denies and ordinary no-match/allow
requests do not invoke or load the cross-encoder. Install the local model
support with:

```bash
python -m pip install -e ".[local-semantic]"
```

Run the example policy through the concurrency, memory, and sustained-latency
benchmark (the first run downloads both local models):

```bash
python -m pip install -e ".[benchmark]"
python -m guardrail_middleware.benchmark \
  --policy policy.json \
  --sustained-seconds 30 \
  --report reports/reranker_load_profile.json
```

The report includes 10, 100, and 1,000 concurrent requests, RSS after loading
the embedding model and cross-encoder, and p50/p95/p99 latency under sustained
load. `psutil` is optional; memory fields are `null` if it is unavailable.

### Build and publish

GuardRyle is distributed as the `guardryle` package:

```bash
python -m pip install build twine
python -m build
python -m twine check dist/*
python -m twine upload dist/*
```

Configure PyPI credentials through Twine's supported environment variables or
keyring; do not put credentials in the repository.

## Launch the backend and frontend

Install the package, including the FastAPI adapter:

```bash
python -m pip install -e .
```

Configure the administrative API and CORS allowlist in the server environment.
Do not commit these values:

```bash
# Required for PUT/POST configuration endpoints.
set GUARDRYLE_ADMIN_TOKEN=replace-with-a-long-random-token
# Comma-separated exact browser origins; do not use '*' with credentials.
set GUARDRYLE_CORS_ORIGINS=http://localhost:5173
# Optional server-side OpenAI credential. PUT /api/providers/openai/key
# stores a replacement only in the running server process.
set OPENAI_API_KEY=replace-with-secret
# Optional model used by the OpenAI connection test.
set OPENAI_EMBEDDING_MODEL=your-configured-embedding-model
```

Start the API from the repository root:

```bash
python -m uvicorn guardrail_middleware.api:app --reload
```

The default application registers GuardRyle's local
`sentence-transformers/all-MiniLM-L6-v2` provider with 384 dimensions and local
execution. A hosting application that passes a custom registry through
`create_app(...)` replaces this default for production provider composition.
The adapter never claims a remote model or device that was not initialized.
The administrative endpoints require `Authorization: Bearer
<GUARDRYLE_ADMIN_TOKEN>` and return sanitized errors.

The React dashboard lives in `front-end/` and provides a live control-room
view for blocked requests, review queues, active policy health, provider
status, latency, and request-volume trends. It reads sanitized runtime audit
events from the backend operational store, so the operations view is not based
on representative data.

Start the Vite development server:

```bash
cd front-end
npm install
npm run dev
```

Open the local URL printed by Vite, normally `http://localhost:5173/`.
During Vite development, `/api` requests are proxied to
`http://127.0.0.1:8000`; start both processes to use live runtime settings.

The dashboard includes:

- Blocked, review, allowed, degraded, and reviewed runtime metric cards
- Live decision-distribution charts and average latency
- Recent sanitized runtime event log with persistent review state
- JSON/YAML policy upload controls with validation-ready feedback
- Policy health and version coverage panel
- Responsive desktop, tablet, and narrow-screen layouts
- A Settings panel for live embedding-provider/model status and OpenAI configuration

### Runtime provider settings

The existing Settings control opens the Runtime providers & security panel on the
overview page. It reads these same-origin backend endpoints when the application
is deployed with an API server:

- `GET /api/embedding/status` reports the configured primary model and the model
  actually used for the latest request, including provider, dimensions,
  local/remote execution, health, and degraded mode.
- `GET /api/embedding/providers` reports provider capabilities and supported
  dimensions.
- `PUT /api/embedding/config` changes provider/model selection only after the
  backend accepts it.
- `GET /api/providers/openai/status`, `PUT /api/providers/openai/key`, and
  `POST /api/providers/openai/test` support masked OpenAI configuration and
  backend-confirmed connection testing.
- `GET /api/dashboard` returns live runtime counts, active policy information,
  latency, and sanitized audit events from the operational store.
- `PUT /api/policy` validates and activates a JSON policy at runtime. It
  requires the admin bearer token.
- `POST /api/dashboard/events/{request_id}/review` persists review state for a
  runtime event and requires the admin bearer token.
- `POST /api/evaluate` evaluates a request through `SecurityPipeline`, persists
  a sanitized audit event in SQLite, and returns only the decision, safe reason
  codes/hits, request ID, provider, degraded state, and latency. It requires
  the admin bearer token.

`PUT` and `POST` configuration endpoints require the admin bearer token.
`GET` endpoints expose only safe status metadata. `PUT /api/providers/openai/key`
keeps the credential server-side and returns only configured/connection state;
it does not persist to browser storage or return the key. The connection test
performs an actual OpenAI embeddings request (or a host-provided test callback)
and reports success only after a valid embedding response. Failed tests are
sanitized and do not expose provider exceptions.

The adapter validates provider and model identity against the injected
`ProviderRegistry`. It does not change registry health, silently select a
fallback provider, or claim device/GPU information that the provider metadata
does not report. `SecurityPipeline` remains the authority for fail-closed
required checks; the API adapter does not convert `REVIEW` into approval.

Runtime events are stored in `data/guardryle_runtime.sqlite3` by default. Set
`GUARDRYLE_RUNTIME_DB` to use another protected path. The store contains no
prompt text or API keys. Back up and protect this file as operational audit
data; it is not a replacement for a multi-node production event store.

OpenAI credentials are stored through the host OS credential manager using
`keyring` (Windows Credential Manager on Windows), not in configuration files.
If secure credential storage is unavailable, key configuration fails rather
than silently reverting to process-only storage. OpenAI connection checks
validate both the selected model and returned dimensions against the optional
`VectorStore.model_metadata` before reporting success. A missing configured
provider is reported with `configurationValid: false`; it is never presented
as an active provider.

Hosts that execute requests should pass their live `SecurityPipeline` to
`create_app(..., security_pipeline=pipeline)`. Its audit events update the
active provider/model status only when a request supplies `provider_used`.

The frontend does not provide substitute runtime values when these endpoints
are unavailable. It displays an explicit unavailable/error state instead.
Backend implementations must return only `configured: true|false` for OpenAI
credentials; API keys must be held by the server's secret manager or process
environment and must never be returned to the browser, logged, or placed in a
URL. Provider status payloads should use `ProviderRegistry.status()` so
capabilities are visible without exposing credentials.

If a provider fails or a required security evaluation is unavailable, the UI
shows degraded/failure status. GuardRyle's fail-closed behavior denies required
evaluations that cannot complete; the UI never treats `REVIEW` as approval.

## Development checks

Run the test suite with:

```bash
pytest -q
```

The API exposes `/health/live` and `/health/ready` for container probes.
Deployment and service-to-service chat integration instructions are in
[`DEPLOYMENT.md`](./DEPLOYMENT.md). Protected API calls use the configured
server-side token as `Authorization: Bearer <GUARDRYLE_ADMIN_TOKEN>`; never
place that token in a browser bundle.

A Python environment without the optional Hugging Face dependency can still generate datasets using the built-in fallback cases.

## Provider and failure policy

The optional runtime settings in [`guardrail_config.json`](./guardrail_config.json) are
validated by `RuntimeConfig`. Provider credentials are never read from that file; adapters
should obtain them from environment variables or a secret manager. `ProviderRegistry`
selects only explicitly registered healthy providers, and `VectorStore` can enforce model
identity, dimensions, and finite numeric values through `EmbeddingMetadata`.

Use `SecurityPipeline` for operations that require a semantic check. It records request IDs,
latency, provider, degraded mode, and a reason code without storing prompt content. Required
checks return `deny` with the stable `required_evaluation_unavailable` reason code when
unavailable, regardless of the policy default or degraded-mode setting. Callers protecting an
operation should pass the result to `SecurityPipeline.enforce`; only an explicit `allow`
result is authorized. `review` remains available for genuine human-review workflows but never
authorizes an operation.
