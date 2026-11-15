"""``qumind-cli`` entry point. Later subcommands (ingest, assess) register here."""

import typer

from qumind.cli.admin import api_key_app, client_app_app

app = typer.Typer(help="Qumind operator and local-harness CLI.", no_args_is_help=True)
app.add_typer(client_app_app, name="client-app")
app.add_typer(api_key_app, name="api-key")


def main() -> None:
    app()
