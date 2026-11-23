"""Per-document topic extraction through the ``topic_extractor`` role (spec §6.5, plan B20).

``TopicExtractor.extract`` is extraction only: no database, no collection-level merge (P1-33).
It turns the chunks of one document into 3 to 10 ``ExtractedTopic`` values:

1. ``plan_windows`` cuts the chunks into windows of whole chunks within
   ``TopicSettings.window_tokens`` (one window for most documents), repeating the last
   ``window_overlap_chunks`` chunks of each window at the start of the next. A single chunk
   larger than the budget gets a window of its own: nothing is dropped.
2. Each window is one structured-output call (``generate_structured``: schema validation,
   bounded repair, one metered gateway call per attempt). Windows run one after another so the
   result does not depend on completion order. The chunks go in as ``<source id="<ordinal>">``
   blocks, so the model cites chunks by ordinal. The reply schema of each call offers only
   that window's ordinals (``topics_reply_model``), so constrained decoding cannot cite a
   chunk that was not shown.
3. Cited ordinals the model was not shown in that window are dropped (a server without
   constrained decoding can still send them); a topic left without any ordinal is dropped
   with them. Topics are never repaired by guessing.
4. Topics from all windows are merged in the document: equal labels (case and spacing ignored)
   fold into the first one seen, ordinals are united. If more than ``MAX_TOPICS`` remain, the
   ones covering the most chunks are kept. Fewer than ``MIN_TOPICS`` fails the document.

A document extracted in one call must get 3 to 10 topics from the model (otherwise it is asked
again, up to the structured-output repair limit). A window of a longer document may return as
few as 1, because its last window can be very short; the 3-topic floor then applies to the
merged result.

Logs carry counts only, never chunk text or topic labels.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

from qumind.core.config import ModelRole, TopicSettings
from qumind.core.llm.gateway import ModelGateway
from qumind.core.llm.prompts import PromptLibrary, PromptTemplate, SourceText
from qumind.core.llm.schemas import ChatMessage
from qumind.core.llm.structured import generate_structured
from qumind.core.llm.tokens import TokenEstimator, estimate_tokens
from qumind.core.llm.usage import UsageRecorder
from qumind.core.observability import get_logger
from qumind.core.topics.errors import TopicExtractionFailed
from qumind.core.topics.schemas import (
    MAX_TOPICS,
    MIN_TOPICS,
    ChunkText,
    DocumentTopics,
    ExtractedTopic,
    ModelTopic,
    TopicExtraction,
    WindowTopics,
    topics_reply_model,
)

PROMPT_NAME: Final = "extract_topics"
PROMPT_VERSION: Final = 1
PROMPT_PACKAGE: Final = "qumind.core.topics"
MIN_WINDOW_TOPICS: Final = 1
EXTRACTION_TEMPERATURE: Final = 0.0

_WHITESPACE = re.compile(r"\s+")
_log = get_logger(__name__)


def plan_windows(
    chunks: Sequence[ChunkText], *, budget: int, overlap: int, count: Callable[[str], int]
) -> list[tuple[ChunkText, ...]]:
    """Cut ``chunks`` into windows of at most ``budget`` tokens (B20); see the module doc.

    Every window after the first starts with up to ``overlap`` chunks of the previous one,
    fewer when they would leave no room for a new chunk, and always ends in a chunk the
    previous window did not hold, so the plan terminates.
    """
    sizes = [count(chunk.text) for chunk in chunks]
    windows: list[tuple[ChunkText, ...]] = []
    start = 0
    while True:
        end, used = start, 0
        while end < len(chunks) and (end == start or used + sizes[end] <= budget):
            used += sizes[end]
            end += 1
        windows.append(tuple(chunks[start:end]))
        if end >= len(chunks):
            return windows
        start = _next_window_start(sizes, start, end, overlap=overlap, budget=budget)


def _next_window_start(
    sizes: Sequence[int], start: int, end: int, *, overlap: int, budget: int
) -> int:
    begin = max(end - overlap, start + 1)
    while begin < end and sum(sizes[begin:end]) + sizes[end] > budget:
        begin += 1
    return begin


@dataclass(frozen=True, slots=True)
class _Candidate:
    label: str
    description: str
    ordinals: frozenset[int]


class TopicExtractor:
    def __init__(
        self,
        gateway: ModelGateway,
        settings: TopicSettings,
        *,
        prompts: PromptLibrary | None = None,
        count_tokens: TokenEstimator = estimate_tokens,
    ) -> None:
        self._gateway = gateway
        self._settings = settings
        library = prompts or PromptLibrary.from_package(PROMPT_PACKAGE)
        self._prompt = library.get(PROMPT_NAME, PROMPT_VERSION)
        self._count_tokens = count_tokens

    async def extract(
        self, chunks: Sequence[ChunkText], *, recorder: UsageRecorder
    ) -> TopicExtraction:
        """Topics of one document. ``chunks`` are in document order with unique ordinals.

        Raises ``TopicExtractionFailed`` for no or invalid chunks, or fewer than 3 usable
        topics; gateway and structured-output errors propagate unchanged.
        """
        _check_chunks(chunks)
        windows = plan_windows(
            chunks,
            budget=self._settings.window_tokens,
            overlap=self._settings.window_overlap_chunks,
            count=self._count_tokens,
        )
        is_single = len(windows) == 1
        candidates: list[_Candidate] = []
        for window in windows:
            candidates.extend(await self._extract_window(window, is_single, recorder))
        topics = _merge(candidates)
        _log.debug(
            "topics_extracted",
            prompt=self._prompt.ref,
            window_count=len(windows),
            candidate_count=len(candidates),
            topic_count=len(topics),
        )
        if len(topics) < MIN_TOPICS:
            raise TopicExtractionFailed(reason="too_few_topics")
        return TopicExtraction(
            topics=tuple(topics), prompt_ref=self._prompt.ref, window_count=len(windows)
        )

    async def _extract_window(
        self, window: Sequence[ChunkText], is_single: bool, recorder: UsageRecorder
    ) -> list[_Candidate]:
        schema = topics_reply_model(
            DocumentTopics if is_single else WindowTopics, tuple(c.ordinal for c in window)
        )
        reply = await self._ask(window, schema, is_single, recorder)
        shown = {chunk.ordinal for chunk in window}
        candidates = [_validated(topic, shown) for topic in reply.topics]
        return [c for c in candidates if c.ordinals]

    async def _ask(
        self,
        window: Sequence[ChunkText],
        schema: type[WindowTopics],
        is_single: bool,
        recorder: UsageRecorder,
    ) -> WindowTopics:
        prompt = _render(self._prompt, window, MIN_TOPICS if is_single else MIN_WINDOW_TOPICS)
        return await generate_structured(
            self._gateway,
            schema,
            prompt,
            ModelRole.TOPIC_EXTRACTOR,
            recorder=recorder,
            max_tokens=self._settings.max_output_tokens,
            temperature=EXTRACTION_TEMPERATURE,
        )


def _check_chunks(chunks: Sequence[ChunkText]) -> None:
    if not chunks:
        raise TopicExtractionFailed(reason="no_chunks")
    ordinals = [chunk.ordinal for chunk in chunks]
    if min(ordinals) < 0 or len(set(ordinals)) != len(ordinals):
        raise TopicExtractionFailed(reason="invalid_chunks")


def _render(
    prompt: PromptTemplate, window: Sequence[ChunkText], min_topics: int
) -> tuple[ChatMessage, ChatMessage]:
    rendered = prompt.render(
        {"min_topics": min_topics, "max_topics": MAX_TOPICS},
        sources=[SourceText(id=str(chunk.ordinal), text=chunk.text) for chunk in window],
    )
    return rendered.messages


def _validated(topic: ModelTopic, shown: set[int]) -> _Candidate:
    return _Candidate(
        label=topic.label,
        description=topic.description,
        ordinals=frozenset(topic.chunk_ordinals) & shown,
    )


def _merge(candidates: Sequence[_Candidate]) -> list[ExtractedTopic]:
    """Fold equal labels, keep the widest ``MAX_TOPICS``, order by first chunk then appearance."""
    merged: dict[str, _Candidate] = {}
    for candidate in candidates:
        key = _WHITESPACE.sub(" ", candidate.label).strip().casefold()
        seen = merged.get(key)
        merged[key] = (
            candidate
            if seen is None
            else _Candidate(seen.label, seen.description, seen.ordinals | candidate.ordinals)
        )
    first_seen = {key: index for index, key in enumerate(merged)}
    widest = sorted(merged, key=lambda k: (-len(merged[k].ordinals), first_seen[k]))
    kept = sorted(widest[:MAX_TOPICS], key=lambda k: (min(merged[k].ordinals), first_seen[k]))
    return [
        ExtractedTopic(
            label=c.label, description=c.description, chunk_ordinals=tuple(sorted(c.ordinals))
        )
        for c in (merged[key] for key in kept)
    ]
