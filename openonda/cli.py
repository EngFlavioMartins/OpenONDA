"""The ``openonda`` command."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
from pathlib import Path
import pydoc
import sys
from typing import TYPE_CHECKING

import openonda

if TYPE_CHECKING:
    from openonda.fvm import FVMCase


def _show_api(name: str) -> int:
    """Print the docstrings of a public object, named relative to ``openonda``."""
    target = "openonda" if not name else f"openonda.{name.removeprefix('openonda.')}"
    value = pydoc.locate(target)
    if value is None:
        raise ValueError(f"Could not find public API object {target!r}")
    print(pydoc.render_doc(value, title="OpenONDA help on %s", renderer=pydoc.plaintext))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the parser of the ``openonda`` command."""
    parser = argparse.ArgumentParser(
        prog="openonda",
        description="Inspect the installed OpenONDA package and its public API.",
    )
    parser.add_argument("--version", action="version", version=f"OpenONDA {openonda.__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    info = commands.add_parser("info", help="show the installed version and package location")
    info.set_defaults(handler=lambda _arguments: _print_info())

    api = commands.add_parser("api", help="show Python docstrings for a public API object")
    api.add_argument("name", nargs="?", default="", help="for example: vpm.DirectInduction")
    api.set_defaults(handler=lambda arguments: _show_api(arguments.name))

    motion = commands.add_parser(
        "check-motion",
        help="apply the mesh motion of a case over a cycle and report the mesh quality",
    )
    motion.add_argument("case", help="the case's setup.py, or the folder that holds it")
    motion.add_argument(
        "--builder", default="build_case", help="function of setup.py that returns the case"
    )
    motion.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="argument of the builder, a Python literal; repeat for several",
    )
    motion.add_argument("--period", type=float, help="cycle length in s; the motion's own period")
    motion.add_argument("--samples", type=int, default=40, help="placements per cycle")
    motion.add_argument("--travel-limit", type=float, help="largest wall travel in m per step")
    motion.add_argument("--json", metavar="FILE", help="write the report and its history there")
    motion.add_argument("--no-reuse", action="store_true", help="ignore a stored report")
    motion.add_argument("--strict", action="store_true", help="exit with status 1 on a warning")
    motion.set_defaults(handler=_check_motion)

    return parser


def _load_flow_case(path: str, builder: str, settings: list[str]) -> FVMCase:
    """Return the FVM case that ``builder`` of a case's setup.py builds."""
    from openonda.fvm import FVMCase

    script = Path(path).resolve()
    script = script / "setup.py" if script.is_dir() else script
    if not script.is_file():
        raise ValueError(f"{script} does not exist")
    arguments = {}
    for item in settings:
        name, separator, value = item.partition("=")
        if not separator:
            raise ValueError(f"--set expects NAME=VALUE, not {item!r}")
        arguments[name] = ast.literal_eval(value)
    sys.path.insert(0, str(script.parent))
    spec = importlib.util.spec_from_file_location("openonda_case_setup", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, builder):
        raise ValueError(f"{script.name} has no function {builder!r}")
    built = getattr(module, builder)(**arguments)
    for item in built if isinstance(built, tuple) else (built,):
        if isinstance(item, FVMCase):
            return item
    raise ValueError(f"{builder}() returned no FVMCase")


def _check_motion(arguments: argparse.Namespace) -> int:
    """Check the mesh motion of a case; the exit status is 1 when it fails."""
    from openonda.fvm import check_mesh_motion

    case = _load_flow_case(arguments.case, arguments.builder, arguments.set)
    report = check_mesh_motion(
        case,
        period=arguments.period,
        samples_per_period=arguments.samples,
        travel_limit=arguments.travel_limit,
        reuse=not arguments.no_reuse,
    )
    if arguments.json:
        Path(arguments.json).write_text(json.dumps(report.to_dict(), indent=1))
    return 1 if report.status == "fail" or (arguments.strict and report.status == "warn") else 0


def _print_info() -> int:
    """Print the version and the folder of the package."""
    print(f"OpenONDA {openonda.__version__}")
    print(Path(openonda.__file__).resolve())
    return 0


def main(arguments: list[str] | None = None) -> int:
    """Run the ``openonda`` command and return its exit status."""
    parser = build_parser()
    try:
        parsed = parser.parse_args(arguments)
        return int(parsed.handler(parsed))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
