"""Test doubles at the model-server boundary (plan B4), importable by ``tests`` and ``evals``.

- ``tests.fakes.model_server``: in-process OpenAI-compatible fake server (``FakeModelServer``).
- ``tests.fakes.responders``: deterministic, rule-based chat responders.
- ``tests.fakes.embedder``: deterministic feature-hashing embedder (``FakeEmbedder``).

Nothing is re-exported here, so ``python -m tests.fakes.model_server`` does not import the
module twice.
"""
