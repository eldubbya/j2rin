"""Dispatch the installed `j2rin` command and `python -m j2rin`."""

from collections.abc import Sequence
from importlib import import_module

from j2rin.common.command import select_workflow

# Public names map to workflow modules. Load only the requested workflow.
_COMMANDS = {
    "init": ("initialize", "Create a project with a runnable synthetic calibration."),
    "calibrate": ("calibrate", "Fit material parameters using one of four calibration strategies."),
    "evaluate": (
        "evaluation",
        "Evaluate material or component responses. Add `--plot` for figures.",
    ),
    "sample": ("sampling", "Inspect loading histories and sampling without a simulation."),
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run a workflow or display the command list when called without arguments.

    Args:
        argv: Subcommand followed by its arguments. Defaults to the command line.

    Returns:
        Zero on success or one on workflow failure.

    Raises:
        SystemExit: Help was requested (0) or command-line input was invalid (2).
    """
    selected, options = select_workflow(
        argv,
        group="",
        selector="command",
        choices={name: summary for name, (_, summary) in _COMMANDS.items()},
    )
    if not selected:
        return 0
    module, _ = _COMMANDS[selected]
    return import_module(f"j2rin.{module}").cli(options)


if __name__ == "__main__":
    raise SystemExit(main())
