"""Settings for server-side outbound HTTP: URL fetch and webhook delivery."""

import ipaddress
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_PORT = 65535
DEFAULT_FETCH_PORT = 443
DEFAULT_FETCH_CONNECT_TIMEOUT_S = 5.0
DEFAULT_FETCH_READ_TIMEOUT_S = 30.0
DEFAULT_FETCH_TOTAL_TIMEOUT_S = 120.0
DEFAULT_FETCH_MAX_REDIRECTS = 3
MAX_FETCH_REDIRECTS = 10
MAX_FETCH_DNS_THREADS = 64
DEFAULT_FETCH_MAX_CONCURRENCY = 4
DEFAULT_FETCH_USER_AGENT = "Qumind-Fetch/1"
DEFAULT_WEBHOOK_MAX_ATTEMPTS = 6
MAX_WEBHOOK_ATTEMPTS = 20
DEFAULT_WEBHOOK_RETRY_BASE_S = 30.0
DEFAULT_WEBHOOK_RETRY_MAX_S = 3600.0
DEFAULT_WEBHOOK_CONNECT_TIMEOUT_S = 5.0
DEFAULT_WEBHOOK_READ_TIMEOUT_S = 15.0
DEFAULT_WEBHOOK_TOTAL_TIMEOUT_S = 30.0
DEFAULT_WEBHOOK_MAX_CONCURRENCY = 4
DEFAULT_WEBHOOK_USER_AGENT = "Qumind-Webhook/1"


class FetchSettings(BaseModel):
    """Egress policy and limits for server-side HTTP requests to client-supplied URLs (D30).

    Environment: ``QUMIND_FETCH__<FIELD>``; list fields are JSON, e.g. ``[443]``.
    ``allowed_hosts`` empty means any public host; when set, only those exact host names pass.
    ``deny_cidrs`` adds to the built-in non-public address checks, never replaces them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed_ports: tuple[int, ...] = Field(default=(DEFAULT_FETCH_PORT,), min_length=1)
    deny_cidrs: tuple[str, ...] = ()
    allowed_hosts: tuple[str, ...] = ()
    connect_timeout_s: float = Field(default=DEFAULT_FETCH_CONNECT_TIMEOUT_S, gt=0)
    read_timeout_s: float = Field(default=DEFAULT_FETCH_READ_TIMEOUT_S, gt=0)
    total_timeout_s: float = Field(default=DEFAULT_FETCH_TOTAL_TIMEOUT_S, gt=0)
    max_redirects: int = Field(default=DEFAULT_FETCH_MAX_REDIRECTS, ge=0, le=MAX_FETCH_REDIRECTS)
    max_concurrency: int = Field(default=DEFAULT_FETCH_MAX_CONCURRENCY, ge=1)
    dns_max_threads: int = Field(
        default=DEFAULT_FETCH_MAX_CONCURRENCY,
        ge=1,
        le=MAX_FETCH_DNS_THREADS,
        description=(
            "Threads dedicated to name resolution; abandoned lookups keep theirs until the "
            "system call returns, so this also caps stuck lookups"
        ),
    )
    user_agent: str = Field(default=DEFAULT_FETCH_USER_AGENT, min_length=1)

    @field_validator("allowed_ports")
    @classmethod
    def _check_ports(cls, ports: tuple[int, ...]) -> tuple[int, ...]:
        if any(not 1 <= port <= MAX_PORT for port in ports):
            raise ValueError(f"fetch ports must be between 1 and {MAX_PORT}")
        return ports

    @field_validator("deny_cidrs")
    @classmethod
    def _check_cidrs(cls, cidrs: tuple[str, ...]) -> tuple[str, ...]:
        for cidr in cidrs:
            ipaddress.ip_network(cidr, strict=False)  # raises ValueError on garbage
        return cidrs

    @field_validator("allowed_hosts")
    @classmethod
    def _normalize_hosts(cls, hosts: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(h.strip().lower().rstrip(".") for h in hosts)


class WebhookSettings(BaseModel):
    """Webhook delivery policy (spec §6.7, D30; plan P1-43). Environment: ``QUMIND_WEBHOOK__*``.

    Delivery uses its own egress policy, separate from ``FetchSettings``. Ruling: HTTPS and
    public addresses only in every environment (the guard has no plain-HTTP or private-target
    mode); ``allowed_ports`` defaults to 443 and is the only knob. ``max_attempts`` counts the
    first try. The delay before the next attempt is ``retry_base_s * 2 ** (attempt - 1)`` plus
    jitter, capped at ``retry_max_s``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed_ports: tuple[int, ...] = Field(default=(DEFAULT_FETCH_PORT,), min_length=1)
    deny_cidrs: tuple[str, ...] = Field(
        default=(), description="Extra denied ranges; the built-in non-public checks stay on"
    )
    max_attempts: int = Field(default=DEFAULT_WEBHOOK_MAX_ATTEMPTS, ge=1, le=MAX_WEBHOOK_ATTEMPTS)
    retry_base_s: float = Field(default=DEFAULT_WEBHOOK_RETRY_BASE_S, ge=0)
    retry_max_s: float = Field(default=DEFAULT_WEBHOOK_RETRY_MAX_S, ge=0)
    connect_timeout_s: float = Field(default=DEFAULT_WEBHOOK_CONNECT_TIMEOUT_S, gt=0)
    read_timeout_s: float = Field(default=DEFAULT_WEBHOOK_READ_TIMEOUT_S, gt=0)
    total_timeout_s: float = Field(default=DEFAULT_WEBHOOK_TOTAL_TIMEOUT_S, gt=0)
    max_concurrency: int = Field(default=DEFAULT_WEBHOOK_MAX_CONCURRENCY, ge=1)
    user_agent: str = Field(default=DEFAULT_WEBHOOK_USER_AGENT, min_length=1)

    @field_validator("allowed_ports")
    @classmethod
    def _check_ports(cls, ports: tuple[int, ...]) -> tuple[int, ...]:
        if any(not 1 <= port <= MAX_PORT for port in ports):
            raise ValueError(f"webhook ports must be between 1 and {MAX_PORT}")
        return ports

    @field_validator("deny_cidrs")
    @classmethod
    def _check_cidrs(cls, cidrs: tuple[str, ...]) -> tuple[str, ...]:
        for cidr in cidrs:
            ipaddress.ip_network(cidr, strict=False)  # raises ValueError on garbage
        return cidrs

    @model_validator(mode="after")
    def _check_backoff(self) -> Self:
        if self.retry_max_s < self.retry_base_s:
            raise ValueError("webhook retry_max_s must not be below retry_base_s")
        return self

    def egress_settings(self) -> FetchSettings:
        """The guard's settings type, built from webhook values only (never from ``fetch``)."""
        return FetchSettings(
            allowed_ports=self.allowed_ports,
            deny_cidrs=self.deny_cidrs,
            connect_timeout_s=self.connect_timeout_s,
            read_timeout_s=self.read_timeout_s,
            total_timeout_s=self.total_timeout_s,
            max_concurrency=self.max_concurrency,
            dns_max_threads=self.max_concurrency,
            user_agent=self.user_agent,
        )
