"""Shared Cyclopts menus, argument binding and console diagnostics."""

import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import wraps
from io import TextIOWrapper
from subprocess import CalledProcessError
from typing import Any, NoReturn, ParamSpec
from zipfile import BadZipFile

from cyclopts import App, CycloptsError, Group, Parameter

from j2rin.common.mappings import ParameterLookupError

Params = ParamSpec("Params")

_HELP_OPTIONS = Group("Help", sort_key=120)


def _app(name: str, description: str, target: Callable[..., Any] | None = None) -> App:
    """Keep usage, option spelling, help panels and flags uniform across commands."""
    return App(
        name=name,
        help=description,
        help_format="markdown",
        default_command=target,
        group_commands=_HELP_OPTIONS,
        default_parameter=Parameter(
            name_transform=lambda name: name,
            negative=(),
            allow_repeating=True,
        ),
        version_flags=(),
    )


@dataclass(frozen=True)
class CommandSpec[T]:
    """Define a workflow once for both argument binding and documentation.

    Attributes:
        workflow: Command path after ``j2rin``.
        options: Dataclass or callable defining the command signature.
        description: Help text including an example.
    """

    workflow: str
    options: Callable[..., T]
    description: str

    def app(self) -> App:
        """Create a fresh Cyclopts application without executing the workflow."""
        return _app(f"j2rin {self.workflow}", self.description, self.options)

    def parse(self, argv: Sequence[str] | None) -> T:
        """Bind workflow arguments, using process arguments when argv is None.

        Returns:
            The result of calling the command with the validated arguments.

        Raises:
            SystemExit: Status 0 for help or 2 for invalid command-line input.
        """
        try:
            target, bound, _ = self.app().parse_args(argv, exit_on_error=False)
        except CycloptsError as error:
            raise SystemExit(2) from error
        result = target(*bound.args, **bound.kwargs)
        if target is not self.options:
            raise SystemExit(0)
        return result


def cli_error(message: str) -> NoReturn:
    """Report a cross-option or workflow selection error and exit with status 2."""
    print(f"j2rin: error: {message}", file=sys.stderr)
    raise SystemExit(2)


@contextmanager
def _redirected_output() -> Iterator[None]:
    """Keep Unicode column names intact in pipes, including on Windows."""
    with ExitStack() as restore:
        for stream in (sys.stdout, sys.stderr):
            if (
                not isinstance(stream, TextIOWrapper)
                or stream.isatty()
                or stream.encoding == "utf-8"
            ):
                continue
            restore.callback(stream.reconfigure, encoding=stream.encoding, errors=stream.errors)
            stream.reconfigure(encoding="utf-8", errors=stream.errors)
        yield


@_redirected_output()
def select_workflow(
    argv: Sequence[str] | None, *, group: str, selector: str, choices: Mapping[str, str]
) -> tuple[str, list[str]]:
    """Select a command without importing or parsing its sibling workflows.

    Args:
        argv: Tokens after the group name. Defaults to the process arguments.
        group: Command group, or an empty string for the top-level menu.
        selector: Name of the required choice used in diagnostics.
        choices: Accepted names and their help descriptions.

    Returns:
        Selected name and the remaining tokens. An empty root invocation
        displays the command list and returns an empty selection.

    Raises:
        SystemExit: Status 0 for explicit help or 2 for invalid input.
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    name = f"j2rin {group}" if group else "j2rin"
    description = (
        f"Choose a {selector} before supplying options."
        if group
        else "Simulate and calibrate uniaxial J2 plasticity models."
    )
    app = _app(name, f"{description}\n\nExample\n\n{name} {next(iter(choices))} --help")
    commands = Group("Commands", sort_key=10)
    for key, summary in choices.items():
        app.command(App(name=key, help=summary, group=commands, version_flags=()))

    if not tokens and not group:
        app.help_print([])
        return "", []
    # Only the first token belongs to this menu. In particular, leave a
    # following --help and multi-value options to the selected workflow.
    if tokens and tokens[0] in app.help_flags:
        app.help_print([])
        raise SystemExit(0)
    selected, _, _ = app.parse_commands(tokens[:1])
    if not selected or selected[0] not in choices:
        invalid = f"unknown {selector} {tokens[0]!r}. " if tokens else ""
        cli_error(f"{name}: {invalid}choose a {selector} first: {', '.join(choices)}")
    if group and len(tokens) > 1 and tokens[1] in choices:
        cli_error(f"choose one {selector}, received {tokens[0]!r} and {tokens[1]!r}")
    return selected[0], tokens[1:]


def command(run: Callable[Params, int | None]) -> Callable[Params, int]:
    """Report expected input and solver failures without hiding programming errors.

    Args:
        run: A workflow entry point accepting optional argument tokens.

    Returns:
        A console entry point. Parser exits are preserved. Expected workflow
        failures return 1.
    """

    @wraps(run)
    @_redirected_output()
    def cli(*args: Params.args, **kwargs: Params.kwargs) -> int:
        try:
            return run(*args, **kwargs) or 0
        except (
            ParameterLookupError,
            ValueError,
            OSError,
            RuntimeError,
            BadZipFile,
            CalledProcessError,
        ) as error:
            print(f"j2rin: {error}", file=sys.stderr)
            return 1

    return cli
