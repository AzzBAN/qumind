"""Model wiring for integration tests that index documents end to end: a fake server answering
the ``embedder`` and ``topic_extractor`` roles, and the topic extractor over its gateway."""

import httpx

from qumind.core.config import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    ModelRetrySettings,
    ModelRole,
    ModelRoleSettings,
    TopicSettings,
)
from qumind.core.llm.gateway import ModelGateway
from qumind.core.topics.extractor import TopicExtractor
from tests.fakes.embedder import FakeEmbedder
from tests.fakes.model_server import DEFAULT_BASE_URL, DEFAULT_ROLE_MODELS, FakeModelServer
from tests.fakes.topic_extractor import TopicExtractorResponder

EMBEDDER_MODEL = DEFAULT_ROLE_MODELS[ModelRole.EMBEDDER]
EXTRACTOR_MODEL = DEFAULT_ROLE_MODELS[ModelRole.TOPIC_EXTRACTOR]


def role_models() -> dict[ModelRole, ModelRoleSettings]:
    return {
        role: ModelRoleSettings(base_url=DEFAULT_BASE_URL, model=DEFAULT_ROLE_MODELS[role])
        for role in (ModelRole.EMBEDDER, ModelRole.TOPIC_EXTRACTOR)
    }


def indexing_server(topic_count: int = 3) -> FakeModelServer:
    """Embeddings from the hash embedder; ``topic_count`` scripted topics per extraction."""
    return FakeModelServer(
        chat_models={EXTRACTOR_MODEL: TopicExtractorResponder(topic_count=topic_count)},
        embedding_models={EMBEDDER_MODEL: FakeEmbedder(DEFAULT_EMBEDDING_DIMENSIONS)},
    )


def gateway_for(client: httpx.AsyncClient) -> ModelGateway:
    return ModelGateway(models=role_models(), retry=ModelRetrySettings(), client=client)


def topic_extractor(gateway: ModelGateway) -> TopicExtractor:
    return TopicExtractor(gateway, TopicSettings())
