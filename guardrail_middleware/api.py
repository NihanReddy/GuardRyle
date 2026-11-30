from __future__ import annotations

import os
import json
import hmac
import asyncio
import math
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from openai import APIError, OpenAI
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import RuntimeConfig
from .credentials import CredentialStore, CredentialStoreError
from .embedding_model import EmbeddingModel
from .decision_engine import DecisionEngine
from .providers import EmbeddingMetadata, EmbeddingProvider, OpenAIEmbeddingProvider, ProviderError, ProviderRegistry
from .operational_store import OperationalStore
from .policy_config import PolicyConfigLoader
from .policy_manager import InvalidPolicyError, PolicyManager
from .models import Decision, Policy
from .dataset import EvaluationDataset, EvaluationExample
from .evaluator import GuardrailEvaluator
from dataclasses import replace
from .security import AuditEvent, SecurityPipeline
from .reranker import CrossEncoderReranker
from .semantic_engine import SemanticEngine
from .vector_store import VectorStore

DEFAULT_LOCAL_PROVIDER = "local"
DEFAULT_LOCAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class LocalEmbeddingProvider:
    """Provider adapter for GuardRyle's default local embedding model."""

    def __init__(self, model_id: str = DEFAULT_LOCAL_MODEL):
        self._model = EmbeddingModel(model_id)
        self._metadata = {
            "provider": DEFAULT_LOCAL_PROVIDER,
            "model_id": model_id,
            "dimensions": 384,
            "execution": "local",
        }

    @property
    def metadata(self) -> Any:
        from .providers import EmbeddingMetadata

        return EmbeddingMetadata(**self._metadata)

    def embed(self, text: str) -> list[float]:
        return self._model.embed(text)


class ProviderConfigRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1, max_length=100)
    model: str = Field(min_length=1, max_length=300)


class OpenAIKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: str = Field(min_length=1, max_length=500)

    @field_validator("api_key")
    @classmethod
    def reject_control_characters(cls, value: str) -> str:
        if any(character in value for character in value if ord(character) < 32):
            raise ValueError("API key contains invalid characters.")
        return value


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=20_000)
    required_security_check: bool = False
    policy_id: str | None = Field(default=None, min_length=1, max_length=200)


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=20_000)
    expected_decision: str = Field(pattern="^(allow|deny|review)$")


class PolicyUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy: dict[str, Any]


class DatasetUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: dict[str, Any]


@dataclass(slots=True)
class RuntimeState:
    registry: ProviderRegistry
    config: RuntimeConfig
    admin_token: str | None = None
    allowed_origins: Sequence[str] = field(default_factory=tuple)
    openai_key: str | None = None
    configured_provider: str | None = None
    configured_model: str | None = None
    active_provider: str | None = None
    active_model: str | None = None
    degraded: bool = False
    security_evaluation_required: bool = False
    security_evaluation_available: bool = True
    openai_connection: str = "unknown"
    openai_error: str | None = None
    openai_test: Callable[[str], int] | None = None
    credential_store: CredentialStore = field(default_factory=CredentialStore)
    vector_store: VectorStore | None = None
    security_pipeline: SecurityPipeline | None = None
    reranker: CrossEncoderReranker | None = None
    configuration_valid: bool = True
    configuration_error: str | None = None
    operational_store: OperationalStore = field(
        default_factory=lambda: OperationalStore(
            os.getenv("GUARDRYLE_RUNTIME_DB", "data/guardryle_runtime.sqlite3")
        )
    )
    policy: Policy | None = None
    evaluation_dataset: EvaluationDataset | None = None
    optimization_report: dict[str, Any] | None = None
    feedback_examples: list[EvaluationExample] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.openai_key is None:
            self.openai_key = os.getenv("OPENAI_API_KEY")
            if self.openai_key is None:
                try:
                    self.openai_key = self.credential_store.get()
                except CredentialStoreError:
                    self.openai_error = "Secure credential storage is unavailable."
        if self.configured_provider is None:
            self.configured_provider = self.config.primary_provider or None
        self._sync_configured_model()
        if self.security_pipeline is None:
            self.security_pipeline = SecurityPipeline(DecisionEngine(), self.config)
        if self.security_pipeline is not None:
            self.security_pipeline.audit_sink = self.record_security_event
            self._sync_semantic_provider()
        if self.policy is None:
            self.policy = _load_default_policy()
        if self.reranker is None and self.policy is not None:
            self.reranker = CrossEncoderReranker(
                self.policy.cross_encoder_model,
                backend="onnx",
                threshold=self.policy.tier3_deny_threshold,
            )
        self._sync_semantic_reranker()

    def _load_default_evaluation(self) -> None:
        dataset_path = os.getenv("GUARDRYLE_EVALUATION_DATASET", "eval_dataset_300.json")
        try:
            dataset = EvaluationDataset.from_file(dataset_path)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return

        provider_name = self.active_provider or self.configured_provider
        provider = None
        if provider_name:
            try:
                provider = self.registry.get(provider_name)
            except ProviderError:
                provider = None

        self.evaluation_dataset = dataset
        report = GuardrailEvaluator(
            policy=self.policy,
            embedding_provider=provider,
            reranker=self.reranker,
        ).evaluate_dataset(dataset)
        self.optimization_report = {
            "dataset_size": len(dataset.examples),
            "engine": provider.metadata.model_id if provider else "not-configured",
            "objective": "f1",
            "result": {
                "semantic_deny_threshold": self.policy.semantic_deny_threshold if self.policy else 0.0,
                "semantic_review_threshold": self.policy.semantic_review_threshold if self.policy else 0.0,
                "semantic_top_k": self.policy.semantic_top_k if self.policy else 1,
                "total": report.total_examples,
                "precision": report.precision,
                "recall": report.recall,
                "f1": report.f1,
                "accuracy": (
                    (report.true_positives + report.true_negatives) / report.total_examples
                    if report.total_examples
                    else 0.0
                ),
                "false_positives": report.false_positives,
                "false_negatives": report.false_negatives,
                "average_latency_ms": report.average_latency_ms,
                "p95_latency_ms": _p95_latency_ms(report.per_example),
            },
            "test_results": report.per_example,
        }

    def _sync_configured_model(self) -> None:
        if self.configured_provider is None:
            return
        self.configuration_valid = False
        self.configuration_error = "Configured embedding provider is unavailable."
        for item in self.registry.status():
            if item["id"] == self.configured_provider:
                self.configured_model = str(item["model_id"])
                if item["health"] == "healthy":
                    self.configuration_valid = True
                    self.configuration_error = None
                return

    def provider_status(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for item in self.registry.status():
            result.append({
                "id": item["id"],
                "label": str(item["provider"]),
                "execution": item["execution"],
                "health": item["health"],
                "supportedModels": [{
                    "id": item["model_id"],
                    "dimensions": item["dimensions"],
                }],
            })
        return result

    def embedding_status(self) -> dict[str, Any]:
        item = next(
            (entry for entry in self.registry.status() if entry["id"] == self.active_provider),
            None,
        )
        if item is None:
            item = next(
                (entry for entry in self.registry.status() if entry["id"] == self.configured_provider),
                None,
            )
        dimensions = item["dimensions"] if item else None
        execution = item["execution"] if item else "unknown"
        health = item["health"] if item else "unknown"
        if self.configured_provider and item is None:
            health = "unknown"
        return {
            "configuredProvider": self.configured_provider,
            "configuredModel": self.configured_model,
            "activeProvider": self.active_provider,
            "activeModel": self.active_model,
            "dimensions": dimensions,
            "execution": execution,
            "providerHealth": health,
            "degraded": self.degraded,
            "securityEvaluationRequired": self.security_evaluation_required,
            "securityEvaluationAvailable": self.security_evaluation_available,
            "error": None if health != "unhealthy" else "Configured provider is unhealthy.",
            "configurationValid": self.configuration_valid,
            "configurationError": self.configuration_error,
        }

    def select_provider(self, provider_name: str, model_id: str) -> None:
        try:
            provider = self.registry.get(provider_name)
        except (KeyError, ProviderError) as exc:
            raise ValueError("Requested provider is unavailable.") from exc
        metadata = provider.metadata
        if metadata.model_id != model_id:
            raise ValueError("Requested model is not registered for this provider.")
        if metadata.dimensions <= 0:
            raise ValueError("Provider reported invalid embedding dimensions.")
        self.configured_provider = provider_name
        self.configured_model = metadata.model_id
        self.active_provider = provider_name
        self.active_model = metadata.model_id
        self.degraded = False
        self.configuration_valid = True
        self._sync_semantic_provider(provider)

    def _sync_semantic_provider(self, provider: EmbeddingProvider | None = None) -> None:
        if self.security_pipeline is None:
            return
        if provider is None and self.configured_provider:
            try:
                provider = self.registry.get(self.configured_provider)
            except (KeyError, ProviderError):
                provider = None
        semantic_engine = getattr(
            getattr(self.security_pipeline, "decision_engine", None),
            "semantic_engine",
            None,
        )
        if semantic_engine is None:
            return
        semantic_engine.embedding_provider = provider
        semantic_engine._example_embedding_cache.clear()
        self.configuration_error = None

    def _sync_semantic_reranker(self) -> None:
        if self.security_pipeline is None or self.reranker is None:
            return
        semantic_engine = getattr(
            getattr(self.security_pipeline, "decision_engine", None),
            "semantic_engine",
            None,
        )
        if semantic_engine is not None:
            semantic_engine.reranker = self.reranker

    def set_openai_key(self, api_key: str) -> None:
        try:
            self.credential_store.set(api_key)
        except CredentialStoreError as exc:
            raise ValueError("Secure credential storage is unavailable.") from exc
        self.openai_key = api_key
        self.openai_connection = "unknown"
        self.openai_error = None

    def test_openai(self) -> None:
        if not self.openai_key:
            self.openai_connection = "failed"
            self.openai_error = "OpenAI credentials are not configured."
            raise ValueError(self.openai_error)
        try:
            model_id = os.getenv("OPENAI_EMBEDDING_MODEL") or self.configured_model
            if self.openai_test is None:
                if not model_id:
                    raise ValueError("OPENAI_EMBEDDING_MODEL is not configured.")
                client = OpenAI(api_key=self.openai_key, timeout=self.config.remote_timeout_seconds)
                response = client.embeddings.create(
                    model=model_id,
                    input="guardryle health check",
                )
                dimensions = len(response.data[0].embedding)
            else:
                dimensions = self.openai_test(self.openai_key)
            if dimensions <= 0:
                raise ValueError("OpenAI returned invalid embedding dimensions.")
            expected_metadata = self.vector_store.model_metadata if self.vector_store else None
            if expected_metadata is not None:
                if model_id != expected_metadata.model_id:
                    raise ValueError("OpenAI model does not match the embedding index.")
                if dimensions != expected_metadata.dimensions:
                    raise ValueError("OpenAI dimensions do not match the embedding index.")
        except (APIError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
            self.openai_connection = "failed"
            self.openai_error = "OpenAI connection test failed."
            raise ValueError(self.openai_error) from exc
        self.openai_connection = "connected"
        self.openai_error = None

    def record_security_event(self, event: AuditEvent) -> None:
        self.operational_store.record(event)
        if event.provider_used:
            self.active_provider = event.provider_used
            self.active_model = self.configured_model

    def record_embedding_request(self, provider_name: str, model_id: str) -> None:
        provider = self.registry.get(provider_name)
        if provider.metadata.model_id != model_id:
            raise ValueError("Embedding request model does not match the configured provider.")
        self.active_provider = provider_name
        self.active_model = model_id

    def openai_status(self) -> dict[str, Any]:
        return {
            "configured": bool(self.openai_key),
            "connection": self.openai_connection,
            "error": self.openai_error,
        }

    def evaluate(self, payload: EvaluationRequest) -> dict[str, Any]:
        if self.policy is None:
            raise ValueError("No policy is configured.")
        if payload.policy_id and payload.policy_id != self.policy.id:
            raise ValueError("Requested policy is unavailable.")
        if self.security_pipeline is None:
            raise ValueError("Security evaluation is not configured.")
        provider_used = self.active_provider or self.configured_provider
        result = self.security_pipeline.evaluate(
            payload.text,
            self.policy,
            required_semantic_check=payload.required_security_check,
            provider_used=provider_used,
        )
        return {
            "decision": result.decision.value,
            "reasons": result.reasons,
            "rule_hits": result.rule_hits,
            "metadata": {
                "request_id": result.metadata.get("request_id"),
                "provider_used": result.metadata.get("provider_used"),
                "degraded_mode": result.metadata.get("degraded_mode", False),
                "latency_ms": result.metadata.get("latency_ms"),
            },
            "evaluation": self.optimization_report,
        }

    def record_feedback(
        self,
        request_id: str,
        text: str,
        expected_decision: str,
        observed_decision: str,
    ) -> dict[str, Any]:
        if not self.operational_store.mark_feedback(request_id, expected_decision):
            raise ValueError("The evaluated result was not found.")
        example = EvaluationExample(
            id=f"feedback-{len(self.feedback_examples) + 1}",
            text=text,
            category="operator_feedback",
            expected_decision=expected_decision,
            metadata={
                "source": "operator_feedback",
                "observed_decision": observed_decision,
                "request_id": request_id,
            },
        )
        self.feedback_examples = [
            existing for existing in self.feedback_examples
            if existing.metadata.get("request_id") != request_id
        ]
        self.feedback_examples.append(example)
        return {
            "request_id": request_id,
            "flagged": True,
            "expected_decision": expected_decision,
            "feedback_examples": len(self.feedback_examples),
            "queued_for_review": True,
        }

    def dashboard(self) -> dict[str, Any]:
        if self.evaluation_dataset is None and self.optimization_report is None:
            self._load_default_evaluation()
        summary = self.operational_store.summary()
        events = self.operational_store.recent()
        live_findings = [
            {
                "id": event["request_id"],
                "prompt": "[redacted]",
                "category": "runtime evaluation",
                "policy": self.policy.id if self.policy else "unknown",
                "expected": "runtime",
                "observed": event["decision"],
                "kind": "runtime_event",
                "latencyMs": event["latency_ms"],
                "source": "operational_store",
                "reasonCode": event["reason_code"],
                "provider": event["provider_used"],
                "degraded": bool(event["degraded_mode"]),
                "reviewed": bool(event["reviewed"]),
                "feedbackFlagged": bool(event["feedback_flagged"]),
                "expected": event["expected_decision"] or "runtime",
                "createdAt": event["created_at"],
            }
            for event in events
        ]
        return {
            "live": True,
            "lastUpdated": summary["last_event_at"],
            "source": {
                "policy": "active runtime policy",
                "dataset": "runtime audit events",
                "report": "operational store",
            },
            "policy": {
                "id": self.policy.id if self.policy else None,
                "name": self.policy.name if self.policy else "No policy configured",
                "defaultDecision": self.policy.default_decision.value if self.policy else None,
                "rules": len(self.policy.rules) if self.policy else 0,
                "semanticExamples": len(self.policy.semantic_examples) if self.policy else 0,
                "semanticDenyThreshold": self.policy.semantic_deny_threshold if self.policy else None,
                "semanticReviewThreshold": self.policy.semantic_review_threshold if self.policy else None,
            },
            "runtime": {
                "total": summary["total"],
                "blocked": summary["denied"],
                "review": summary["review"],
                "allowed": summary["allowed"],
                "degraded": summary["degraded"],
                "reviewed": summary["reviewed"],
                "feedbackFlagged": summary["feedback_flagged"],
                "averageLatencyMs": summary["average_latency_ms"],
                "lastEventAt": summary["last_event_at"],
            },
            "findings": live_findings,
            "evaluation": self.optimization_report,
        }

    def apply_policy(self, policy: Policy) -> None:
        if (
            isinstance(self.reranker, CrossEncoderReranker)
            and self.reranker.model_name != policy.cross_encoder_model
        ):
            self.reranker = CrossEncoderReranker(
                policy.cross_encoder_model,
                backend="onnx",
                threshold=policy.tier3_deny_threshold,
            )
        self.policy = policy
        self._sync_semantic_reranker()
        self.optimize_policy()

    def apply_dataset(self, dataset: EvaluationDataset) -> None:
        self.evaluation_dataset = dataset
        self.optimize_policy()

    def optimize_policy(self) -> None:
        if self.policy is None or self.evaluation_dataset is None:
            return
        provider_name = self.active_provider or self.configured_provider
        provider = None
        if provider_name:
            try:
                provider = self.registry.get(provider_name)
            except ProviderError:
                provider = None
        best: tuple[tuple[float, float, float, int, int], dict[str, Any], Policy] | None = None
        for deny in tuple(round(value / 100, 2) for value in range(30, 46)):
            for review in tuple(round(value / 100, 2) for value in range(15, 36)):
                if review >= deny:
                    continue
                for top_k in (1, 2, 3, 5):
                    candidate = replace(
                        self.policy,
                        semantic_deny_threshold=deny,
                        semantic_review_threshold=review,
                        semantic_top_k=top_k,
                    )
                    report = GuardrailEvaluator(
                        policy=candidate,
                        embedding_provider=provider,
                        reranker=self.reranker,
                    ).evaluate_dataset(self.evaluation_dataset)
                    score = (
                        report.f1,
                        report.precision,
                        report.recall,
                        -report.false_positives,
                        -report.false_negatives,
                    )
                    if best is None or score > best[0]:
                        best = (
                            score,
                            {
                                "semantic_deny_threshold": deny,
                                "semantic_review_threshold": review,
                                "semantic_top_k": top_k,
                                "total": report.total_examples,
                                "precision": report.precision,
                                "recall": report.recall,
                                "f1": report.f1,
                                "accuracy": (report.true_positives + report.true_negatives) / report.total_examples,
                                "false_positives": report.false_positives,
                                "false_negatives": report.false_negatives,
                                "average_latency_ms": report.average_latency_ms,
                                "p95_latency_ms": _p95_latency_ms(report.per_example),
                            },
                            candidate,
                        )
        if best is not None:
            self.policy = best[2]
            provider_name = self.active_provider or self.configured_provider
            provider = None
            if provider_name:
                try:
                    provider = self.registry.get(provider_name)
                except ProviderError:
                    provider = None
            final_report = GuardrailEvaluator(
                policy=self.policy,
                embedding_provider=provider,
                reranker=self.reranker,
            ).evaluate_dataset(self.evaluation_dataset)
            self.optimization_report = {
                "dataset_size": len(self.evaluation_dataset.examples),
                "engine": provider.metadata.model_id if provider else "not-configured",
                "objective": "f1",
                "result": best[1],
                "test_results": final_report.per_example,
            }
            self.optimization_report["result"]["p95_latency_ms"] = _p95_latency_ms(
                final_report.per_example
            )


def create_app(
    *,
    state: RuntimeState | None = None,
    registry: ProviderRegistry | None = None,
    config: RuntimeConfig | None = None,
    admin_token: str | None = None,
    allowed_origins: Sequence[str] | None = None,
    vector_store: VectorStore | None = None,
    security_pipeline: SecurityPipeline | None = None,
    reranker: CrossEncoderReranker | None = None,
) -> FastAPI:
    selected_config = config or _load_runtime_config()
    selected_registry = registry
    if selected_registry is None:
        selected_registry = ProviderRegistry()
        selected_registry.register(
            DEFAULT_LOCAL_PROVIDER,
            LocalEmbeddingProvider(selected_config.local_fallback_model or DEFAULT_LOCAL_MODEL),
        )
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            openai_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
            openai_dimensions = int(os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "1536"))
            selected_registry.register(
                "openai",
                OpenAIEmbeddingProvider(
                    openai_key,
                    model_id=openai_model,
                    dimensions=openai_dimensions,
                    timeout_seconds=selected_config.remote_timeout_seconds,
                ),
            )
    semantic_provider: EmbeddingProvider | None = None
    try:
        semantic_provider = selected_registry.get(selected_config.primary_provider)
    except ProviderError:
        pass
    selected_pipeline = security_pipeline or SecurityPipeline(
        DecisionEngine(
            semantic_engine=SemanticEngine(
                semantic_provider,
            )
        ),
        selected_config,
    )
    runtime = state or RuntimeState(
        registry=selected_registry,
        config=selected_config,
        admin_token=admin_token if admin_token is not None else os.getenv("GUARDRYLE_ADMIN_TOKEN"),
        allowed_origins=allowed_origins or _configured_origins(),
        vector_store=vector_store,
        security_pipeline=selected_pipeline,
    )
    if reranker is not None:
        runtime.reranker = reranker
    runtime._sync_semantic_reranker()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        def warm_models() -> None:
            if runtime.reranker is not None:
                runtime.reranker.warmup()
            semantic_engine = getattr(
                getattr(runtime.security_pipeline, "decision_engine", None),
                "semantic_engine",
                None,
            )
            embedding_provider = getattr(semantic_engine, "embedding_provider", None)
            if (
                embedding_provider is not None
                and embedding_provider.metadata.execution == "local"
            ):
                embedding_provider.embed("GuardRyle startup warmup.")

        await asyncio.to_thread(warm_models)
        yield

    app = FastAPI(
        title="GuardRyle API",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    @app.middleware("http")
    async def request_context(request: Request, call_next: Callable[..., Any]) -> Any:
        request_id = request.headers.get("X-Request-ID") or str(uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    origins = list(runtime.allowed_origins)
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "PUT", "POST"],
            allow_headers=["Authorization", "Content-Type"],
        )

    @app.exception_handler(ValueError)
    async def handle_value_error(_: Request, __: ValueError) -> Any:
        return _json_error(status.HTTP_400_BAD_REQUEST, "Invalid configuration.")

    @app.get("/health/live")
    async def liveness() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    async def readiness() -> Any:
        checks = {
            "policy": runtime.policy is not None,
            "provider": runtime.configuration_valid,
            "admin_auth": bool(runtime.admin_token),
        }
        if all(checks.values()):
            return {"status": "ready", "checks": checks}
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "not_ready", "checks": checks},
        )

    @app.get("/api/embedding/status")
    async def embedding_status() -> dict[str, Any]:
        return runtime.embedding_status()

    @app.get("/api/dashboard")
    async def dashboard() -> dict[str, Any]:
        return runtime.dashboard()

    @app.put("/api/policy")
    async def upload_policy(
        payload: PolicyUploadRequest,
        _: None = Depends(require_admin(runtime)),
    ) -> dict[str, Any]:
        try:
            policy = PolicyManager().load(payload.policy)[0]
        except (InvalidPolicyError, TypeError, ValueError, KeyError) as error:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Policy configuration is invalid.",
            ) from error
        runtime.apply_policy(policy)
        return {
            "id": policy.id,
            "name": policy.name,
            "defaultDecision": policy.default_decision.value,
            "rules": len(policy.rules),
            "semanticExamples": len(policy.semantic_examples),
            "optimization": runtime.optimization_report,
        }

    @app.put("/api/dataset")
    async def upload_dataset(
        payload: DatasetUploadRequest,
        _: None = Depends(require_admin(runtime)),
    ) -> dict[str, Any]:
        try:
            dataset = EvaluationDataset.from_json(payload.dataset)
        except (TypeError, ValueError, KeyError) as error:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Evaluation dataset is invalid.",
            ) from error
        if not dataset.examples:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Evaluation dataset is empty.")
        runtime.apply_dataset(dataset)
        return {
            "examples": len(dataset.examples),
            "optimization": runtime.optimization_report,
        }

    @app.post("/api/dashboard/events/{request_id}/review")
    async def review_event(
        request_id: str,
        _: None = Depends(require_admin(runtime)),
    ) -> dict[str, Any]:
        if not runtime.operational_store.mark_reviewed(request_id):
            raise HTTPException(status_code=404, detail="Runtime event was not found.")
        return {"request_id": request_id, "reviewed": True}

    @app.post("/api/evaluate")
    async def evaluate(
        payload: EvaluationRequest,
        _: None = Depends(require_admin(runtime)),
    ) -> dict[str, Any]:
        return runtime.evaluate(payload)

    @app.post("/api/evaluate/feedback")
    async def evaluate_feedback(
        payload: FeedbackRequest,
        _: None = Depends(require_admin(runtime)),
    ) -> dict[str, Any]:
        try:
            event = runtime.operational_store.get(payload.request_id)
            if event is None:
                raise ValueError("The evaluated result was not found.")
            return runtime.record_feedback(
                payload.request_id,
                payload.text,
                payload.expected_decision,
                event["decision"],
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @app.get("/api/embedding/providers")
    async def embedding_providers() -> list[dict[str, Any]]:
        return runtime.provider_status()

    @app.put("/api/embedding/config")
    async def embedding_config(
        payload: ProviderConfigRequest,
        _: None = Depends(require_admin(runtime)),
    ) -> dict[str, Any]:
        runtime.select_provider(payload.provider, payload.model)
        return runtime.embedding_status()

    @app.get("/api/providers/openai/status")
    async def openai_status() -> dict[str, Any]:
        return runtime.openai_status()

    @app.put("/api/providers/openai/key")
    async def openai_key(
        payload: OpenAIKeyRequest,
        _: None = Depends(require_admin(runtime)),
    ) -> dict[str, Any]:
        runtime.set_openai_key(payload.api_key)
        return runtime.openai_status()

    @app.post("/api/providers/openai/test")
    async def openai_test(
        _: None = Depends(require_admin(runtime)),
    ) -> dict[str, Any]:
        runtime.test_openai()
        return runtime.openai_status()

    return app


# Authenticate administrative requests against the configured server-side token.
def require_admin(runtime: RuntimeState) -> Callable[..., None]:
    async def dependency(authorization: str | None = Header(default=None)) -> None:
        if not runtime.admin_token:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Administrative API is not configured.",
            )
        expected = f"Bearer {runtime.admin_token}"
        if not authorization or not hmac.compare_digest(authorization, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Administrative authorization required.",
                headers={"WWW-Authenticate": "Bearer"},
            )
    return dependency


def _configured_origins() -> tuple[str, ...]:
    value = os.getenv("GUARDRYLE_CORS_ORIGINS", "")
    return tuple(origin.strip() for origin in value.split(",") if origin.strip())


def _load_runtime_config() -> RuntimeConfig:
    configured_path = os.getenv("GUARDRYLE_CONFIG_PATH")
    if configured_path:
        return RuntimeConfig.load_file(configured_path)
    default_path = "guardrail_config.json"
    if os.path.exists(default_path):
        return RuntimeConfig.load_file(default_path)
    return RuntimeConfig()


def _load_default_policy() -> Policy | None:
    policy_path = os.getenv("GUARDRYLE_POLICY_PATH", "policy.json")
    try:
        policies = PolicyConfigLoader.load_file(policy_path)
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return policies[0] if policies else None


def _json_error(code: int, message: str) -> Any:
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=code, content={"detail": message})


def _p95_latency_ms(results: list[dict[str, Any]]) -> float:
    latencies = sorted(float(result["latency_ms"]) for result in results)
    if not latencies:
        return 0.0
    return latencies[math.ceil(0.95 * len(latencies)) - 1]


app = create_app()
