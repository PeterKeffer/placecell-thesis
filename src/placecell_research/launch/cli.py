"""Typer CLI for canonical stage runners."""

from __future__ import annotations

import multiprocessing as mp
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated

import typer

from placecell_research.launch.commands import (
    doctor,
    downstream,
    measures,
    pipeline,
    remote,
    reproduce,
    study,
)

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)


def _package_version() -> str:
    try:
        return version("placecell-research")
    except PackageNotFoundError:
        return "0.1.0"


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"placecell-research {_package_version()}")
        raise typer.Exit()


@app.callback()
def configure_process_runtime(
    _version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show the package version and exit.",
        ),
    ] = False,
) -> None:
    mp.set_start_method("spawn", force=True)


for command_group in (pipeline, downstream, measures, remote, study, reproduce, doctor):
    command_group.register(app)


def main() -> None:
    configure_process_runtime()
    app()


if __name__ == "__main__":
    main()
