"""Model gateway (spec §6.9): every model call goes through here, selected by role.

``gateway.ModelGateway`` is the entry point (``chat``, ``embed``); ``usage.UsageRecorder``
is the metering hook every call reports to. Only OpenAI-compatible self-hosted servers are
supported; role URLs and model names come from configuration.
"""
