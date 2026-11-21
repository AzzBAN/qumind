"""``qumind-cli`` entry point: operator commands (admin) and the local harness."""

import typer

from qumind.cli.admin import api_key_app, client_app_app
from qumind.cli.harness import ingest, retrieve, run, similarity, topics

app = typer.Typer(help="Qumind operator and local-harness CLI.", no_args_is_help=True)
app.add_typer(client_app_app, name="client-app")
app.add_typer(api_key_app, name="api-key")
app.command("ingest")(ingest)
app.command("topics")(topics)
app.command("retrieve")(retrieve)
app.command("run")(run)
app.command("similarity")(similarity)


def main() -> None:
    app()
