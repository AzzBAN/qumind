"""Pure retrieval and topic metrics over gold concepts (no I/O, no model calls).

* ``concepts_in`` labels a text with the concepts whose evidence it contains.
* ``evidence_recall``: share of a concept's evidence phrases present in retrieved text.
* ``purity`` / ``concept_completeness``: topic merge quality against gold concepts, over
  **mentions**: a topic in a document, labelled with the concepts its linked chunks there
  carry. Purity is high when every document a topic spans shares one concept (no wrong
  merges); completeness is high when one topic reaches every document carrying a concept (no
  missed merges, and no concept left without a topic). Each alone is easy to max out; read
  them together. Chunks are the unit of evidence, so concepts that share every chunk cannot
  be told apart.
* ``best_match``: the topic a client would pick for a concept (highest Jaccard of chunk sets).
* ``group_evenness``: ``normalized_entropy`` of retrieved tokens across top-level groups.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence

from evals.golden import Concept
from evals.metrics import contains_phrase, jaccard, normalized_entropy, normalized_words

type Membership = tuple[str, frozenset[str]]  # (cluster key, gold labels of the member)
type Mention = tuple[str, str, frozenset[str]]  # (topic, document, concepts it carries there)


def concepts_in(text: str, concepts: Iterable[Concept]) -> frozenset[str]:
    words = normalized_words(text)
    return frozenset(
        concept.id
        for concept in concepts
        if any(contains_phrase(words, normalized_words(p)) for p in concept.evidence)
    )


def evidence_recall(texts: Sequence[str], phrases: Sequence[str]) -> float:
    if not phrases:
        raise ValueError("evidence_recall needs at least one of the concept's phrases")
    words = [normalized_words(text) for text in texts]
    found = sum(
        any(contains_phrase(w, normalized_words(phrase)) for w in words) for phrase in phrases
    )
    return found / len(phrases)


def _labelled(memberships: Iterable[Membership]) -> list[Membership]:
    return [(cluster, labels) for cluster, labels in memberships if labels]


def purity(memberships: Iterable[Membership]) -> float:
    """Share of labelled members that carry their cluster's majority label (ties: by name)."""
    members = _labelled(memberships)
    if not members:
        return 1.0
    by_cluster: defaultdict[str, list[frozenset[str]]] = defaultdict(list)
    for cluster, labels in members:
        by_cluster[cluster].append(labels)
    pure = 0
    for label_sets in by_cluster.values():
        counts = Counter(label for labels in label_sets for label in labels)
        majority = min(counts, key=lambda label: (-counts[label], label))
        pure += sum(majority in labels for labels in label_sets)
    return pure / len(members)


def concept_completeness(
    mentions: Iterable[Mention], documents_by_concept: Mapping[str, frozenset[str]]
) -> float:
    """Per concept, documents its best topic reaches over documents carrying it; pooled."""
    reached: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    for topic, document, concepts in mentions:
        for concept in concepts:
            reached[(concept, topic)].add(document)
    best = 0
    for concept, documents in documents_by_concept.items():
        best += max(
            (len(docs & documents) for (c, _), docs in reached.items() if c == concept),
            default=0,
        )
    total = sum(len(documents) for documents in documents_by_concept.values())
    return best / total if total else 1.0


def best_match(clusters: Mapping[str, frozenset[str]], target: frozenset[str]) -> str | None:
    """The cluster whose members best overlap ``target`` (Jaccard), ties by key; None if none."""
    scored = [(jaccard(members, target), key) for key, members in clusters.items()]
    overlapping = [(score, key) for score, key in scored if score > 0]
    if not overlapping:
        return None
    return min(overlapping, key=lambda item: (-item[0], item[1]))[1]


def group_evenness(tokens_by_group: Mapping[str, int], groups: Sequence[str]) -> float:
    unknown = sorted(set(tokens_by_group) - set(groups))
    if unknown:
        raise ValueError(f"tokens for unknown groups: {unknown}")
    return normalized_entropy([tokens_by_group.get(group, 0) for group in groups])
