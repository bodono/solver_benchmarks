"""Keep the README's reference sections in step with the code.

The README is the user documentation for the CLI, the config fields and the
solver adapters. These checks compare its tables with what the package
registers, so a new command, option, config field or solver cannot ship
undocumented.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from solver_benchmarks.solvers import list_solvers

README = (Path(__file__).resolve().parent.parent / "README.md").read_text()


def _section(heading: str) -> str:
    start = README.index(f"\n{heading}\n")
    level = heading.split(" ", 1)[0]
    match = re.compile(rf"\n{re.escape(level)} ").search(README, start + len(heading) + 2)
    return README[start:match.start() if match else len(README)]


@pytest.mark.parametrize("solver_name", list_solvers())
def test_every_registered_solver_has_a_supported_solvers_row(solver_name):
    rows = re.findall(r"^\| [^|]+ \| `([a-z0-9_]+)` \|", _section("## Supported Solvers"), flags=re.MULTILINE)
    assert solver_name in rows


def test_list_solvers_sample_output_names_every_solver():
    installation = _section("## Installation")
    sample = installation[installation.index("```text"):]
    sample = sample[:sample.index("```", 3)]
    listed = [line.split()[0] for line in sample.splitlines()[1:] if line.strip()]
    assert listed == list(list_solvers())  # the order `bench list solvers` prints


def _cli_commands():
    import click

    from solver_benchmarks.cli import main

    def walk(group, prefix):
        for name, command in sorted(group.commands.items()):
            path = f"{prefix} {name}".strip()
            if isinstance(command, click.Group):
                yield from walk(command, path)
            else:
                yield path, command

    return list(walk(main, ""))


def _cli_row(path: str) -> str | None:
    for line in _section("## CLI Reference").splitlines():
        if re.match(rf"^\| `bench {re.escape(path)}[ `]", line):
            return line
    return None


@pytest.mark.parametrize("path, command", _cli_commands(), ids=lambda value: value if isinstance(value, str) else "")
def test_every_cli_command_and_option_is_in_the_cli_reference(path, command):
    import click

    row = _cli_row(path)
    assert row is not None, f"README CLI Reference has no row for `bench {path}`"
    for param in command.params:
        if isinstance(param, click.Option) and not param.hidden:
            for flag in [*param.opts, *param.secondary_opts]:
                assert flag in row, f"`bench {path}` row does not mention {flag}"


def test_every_run_config_field_is_in_the_field_table():
    import dataclasses

    from solver_benchmarks.core.config import RunConfig

    table = _section("## Configuration Files")
    for field in dataclasses.fields(RunConfig):
        if field.name in {"datasets", "solvers"}:
            continue  # documented as run.dataset / run.datasets and solvers[].*
        assert f"| `run.{field.name}` |" in table, f"run.{field.name} is missing from the config field table"


def test_readme_states_the_default_solver_verbosity():
    # A user diagnosing a failed solve looks in stdout.log; with quiet
    # solvers it is empty unless the config says verbose: true.
    from solver_benchmarks.solvers.base import DEFAULT_VERBOSE

    match = re.search(r"Solvers run (quietly|verbosely) by default \(`verbose: (true|false)`\)", README)
    assert match, "the README should state the default solver verbosity"
    assert match.group(2) == str(DEFAULT_VERBOSE).lower()
    assert (match.group(1) == "verbosely") == DEFAULT_VERBOSE
    assert "verbose by default" not in README


@pytest.mark.parametrize("field", ["solve_time_seconds", "setup_time_seconds"])
def test_solve_times_table_says_which_adapters_record_each_time(field):
    """The README's Solve Times table marks a time "not reported" exactly for
    the adapters whose SolverResult never sets it."""
    import inspect

    from solver_benchmarks.solvers import get_solver

    section = _section("### Solve Times")
    header = next(line for line in section.splitlines() if line.startswith("| Solver |"))
    column = [cell.strip() for cell in header.strip("|").split("|")].index(f"`{field}`")
    rows = {}
    for line in section.splitlines():
        match = re.match(r"^\| `([a-z0-9_]+)` \|", line)
        if match:
            rows[match.group(1)] = [cell.strip() for cell in line.strip("|").split("|")][column]
    assert sorted(rows) == list_solvers()
    for name, cell in rows.items():
        source = inspect.getsource(inspect.getmodule(get_solver(name)))
        assert (cell != "not reported") == (f"{field}=" in source), name


def _tolerance_text(value) -> str:
    mantissa, exponent = f"{float(value):e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


@pytest.mark.parametrize("solver_name", list_solvers())
def test_every_solver_has_a_verification_tolerance_row(solver_name):
    """The adapter table of Independent KKT verification lists each solver's
    knobs and the request its defaults make, as the adapter computes them."""
    from solver_benchmarks.solvers import get_solver

    section = _section("### Independent KKT verification")
    rows = [line for line in section.splitlines() if line.startswith(f"| `{solver_name}` |")]
    assert len(rows) == 1, f"no single verification row for {solver_name}"
    row = rows[0]
    requested = get_solver(solver_name).requested_tolerance({}, problem_kind="qp")
    for knob in requested.knobs:
        assert f"`{knob}`" in row, f"{solver_name} row does not name {knob}"
    expected = f"| `{_tolerance_text(requested.optimality)}` |"
    assert expected in row, f"{solver_name} row does not give its default request {expected}"


def _make_campaign():
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "tools" / "make_campaign.py"
    spec = importlib.util.spec_from_file_location("make_campaign_for_readme", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("solver_name", list_solvers())
def test_every_solver_row_says_which_infeasibility_knobs_campaigns_set(solver_name):
    """The last column of the verification table names the infeasibility
    knobs make_campaign sets (CERTIFICATE_RULE), says "none" for
    a campaign solver that has none, and "not in campaigns" otherwise."""
    section = _section("### Independent KKT verification")
    (row,) = [line for line in section.splitlines() if line.startswith(f"| `{solver_name}` |")]
    cell = row.rstrip().removesuffix("|").rsplit("|", 1)[-1].strip()
    knobs = _make_campaign().CERTIFICATE_RULE
    if solver_name not in knobs:
        assert cell == "not in campaigns", solver_name
    elif not knobs[solver_name]:
        assert cell.startswith("none"), solver_name
    else:
        named = re.findall(r"`([a-z_]+)`", cell.split("(", 1)[0])
        assert named == list(knobs[solver_name]), solver_name


def test_the_example_adapter_solves_and_its_rows_can_be_verified(tmp_path, monkeypatch):
    """The class of "Adding a New Solver" as written, on a stand-in for its solver."""
    import pandas as pd

    from solver_benchmarks.analysis.verify import verify_frame
    from solver_benchmarks.datasets import get_dataset
    from solver_benchmarks.solvers.registry import SOLVERS

    (example,) = [code for code in re.findall(r"```python\n(.*?)```", _section("## Adding a New Solver"), re.DOTALL)
                  if "class MySolverAdapter" in code]
    namespace: dict = {"__name__": "my_solver_adapter"}
    exec(compile(example, "README.md", "exec"), namespace)
    adapter = namespace["MySolverAdapter"]
    my_solver = ModuleType("my_solver")
    # min x with 1 <= x <= 2, solved to the 1e-4 asked for below and no further.
    my_solver.solve = lambda P, q, A, l, u, **settings: SimpleNamespace(
        x=l - 1e-4, y=-q, status="solved", objective=0.9999, iterations=3, runtime=0.01, trace=[])
    monkeypatch.setitem(sys.modules, "my_solver", my_solver)
    monkeypatch.setitem(SOLVERS, "my_solver", adapter)
    settings = {"eps_abs": 1e-4}

    result = adapter(settings).solve(get_dataset("synthetic_qp")().load_problem("one_variable_lp"), tmp_path)

    row = {"dataset": "synthetic_qp", "problem": "one_variable_lp", "problem_kind": "qp", "solver": "my_solver",
           "solver_id": "mine", "status": result.status, "objective_value": result.objective_value,
           **{f"kkt.{name}": value for name, value in result.kkt.items()}}
    manifest = {"config": {"solvers": [{"id": "mine", "solver": "my_solver", "settings": settings}]}}
    (verified,) = verify_frame(pd.DataFrame([row]), manifest).to_dict("records")
    assert verified["status"] == "optimal" and verified["verify.verdict"] == "kept"
    assert verified["verify.requested_tol"] == 1e-4
