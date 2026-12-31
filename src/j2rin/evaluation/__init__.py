"""Evaluate material stress histories or structural component responses."""

from collections.abc import Sequence
from importlib import import_module

from j2rin.common.command import select_workflow

_DOMAINS = {
    "material": "Simulate stress-strain histories and compare them with measured stresses.",
    "component": "Score force-displacement curves from CSVs or run Abaqus with `--run`.",
}


def cli(argv: Sequence[str] | None = None) -> int:
    """Run `j2rin evaluate` for the selected response domain.

    Args:
        argv: Domain and options after `evaluate`. Defaults to the command line.

    Returns:
        Exit code of the selected workflow.
    """
    domain, options = select_workflow(argv, group="evaluate", selector="domain", choices=_DOMAINS)
    return import_module(f".{domain}", __name__).cli(options)
