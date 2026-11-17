"""Operator commands: client apps, API keys, webhook configuration (D14).

Thin adapter: parse arguments, call ``AdminAuthService``, print. Connects with the ADMIN
database URL because the runtime role has SELECT only on these tables. Secrets (raw API
keys, webhook secrets) are printed once to stdout and never logged.
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from typing import Annotated

import typer
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from qumind.core.auth.admin_service import AdminAuthService
from qumind.core.config import Settings
from qumind.core.db.engine import create_admin_engine
from qumind.core.db.session import Database
from qumind.core.errors import QumindError
from qumind.core.net import AddressPolicy

EXIT_FAILURE = 1

client_app_app = typer.Typer(help="Manage client apps.", no_args_is_help=True)
api_key_app = typer.Typer(help="Manage API keys.", no_args_is_help=True)

ClientAppId = Annotated[uuid.UUID, typer.Option("--client-app", help="Client app ID (UUID).")]


def fail(message: str) -> typer.Exit:
    typer.echo(f"Error: {message}", err=True)
    return typer.Exit(EXIT_FAILURE)


def load_settings() -> Settings:
    try:
        return Settings()  # type: ignore[call-arg]  # values come from env
    except ValidationError as e:
        # Field names only: error details can echo secret values.
        fields = sorted({".".join(str(p) for p in err["loc"]) for err in e.errors()})
        raise fail(f"invalid configuration; check: {', '.join(fields)}") from None


async def _run[T](action: Callable[[AdminAuthService], Awaitable[T]]) -> T:
    settings = load_settings()
    db = Database(create_admin_engine(settings))
    service = AdminAuthService(
        db.control_plane_session,
        settings.api_key_pepper,
        settings.secret_encryption_key,
        webhook_policy=AddressPolicy.from_settings(settings.webhook.egress_settings()),
    )
    try:
        return await action(service)
    finally:
        await db.dispose()


def run_admin[T](action: Callable[[AdminAuthService], Awaitable[T]]) -> T:
    try:
        return asyncio.run(_run(action))
    except QumindError as e:
        raise fail(e.message) from None
    except (SQLAlchemyError, OSError):
        raise fail("the database is unavailable or rejected the request") from None


@client_app_app.command("create")
def create_client_app(
    name: Annotated[str, typer.Option("--name", help="Display name for the client app.")],
) -> None:
    """Create a client app and print its ID."""
    app = run_admin(lambda service: service.create_client_app(name))
    typer.echo(f"client_app_id: {app.id}")
    typer.echo(f"name: {app.name}")


@client_app_app.command("set-webhook")
def set_webhook(
    client_app: ClientAppId,
    url: Annotated[str, typer.Option("--url", help="Public HTTPS webhook URL.")],
) -> None:
    """Set the webhook URL and generate a new signing secret (shown once)."""
    result = run_admin(lambda service: service.set_webhook(client_app, url))
    typer.echo(f"client_app_id: {result.client_app.id}")
    typer.echo(f"webhook_url: {result.client_app.webhook_url}")
    typer.echo(f"webhook_secret: {result.secret}")
    typer.echo("Store the webhook secret now; it cannot be shown again.", err=True)


@api_key_app.command("create")
def create_api_key(
    client_app: ClientAppId,
    label: Annotated[str | None, typer.Option("--label", help="Optional label.")] = None,
) -> None:
    """Create an API key and print it once."""
    created = run_admin(lambda service: service.create_api_key(client_app, label))
    typer.echo(f"api_key_id: {created.record.id}")
    typer.echo(f"api_key: {created.raw}")
    typer.echo("Store the API key now; it cannot be shown again.", err=True)


@api_key_app.command("list")
def list_api_keys(client_app: ClientAppId) -> None:
    """List key metadata (never key material)."""
    records = run_admin(lambda service: service.list_api_keys(client_app))
    for r in records:
        status = f"revoked {r.revoked_at.isoformat()}" if r.revoked_at else "active"
        typer.echo(
            f"{r.id}\t{r.key_prefix}\t{status}\tcreated {r.created_at.isoformat()}"
            f"\tclient_app {r.client_app_id}\t{r.label or '-'}"
        )


@api_key_app.command("revoke")
def revoke_api_key(
    client_app: ClientAppId,
    key_id: Annotated[uuid.UUID, typer.Option("--key-id", help="API key ID (UUID).")],
) -> None:
    """Revoke an active API key."""
    run_admin(lambda service: service.revoke_api_key(client_app, key_id))
    typer.echo(f"revoked: {key_id}")
