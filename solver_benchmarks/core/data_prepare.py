"""Helpers for data-preparation command selection and messages."""

from __future__ import annotations

import shlex
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from solver_benchmarks.core.config import DatasetConfig, RunConfig
from solver_benchmarks.core.problem import ProblemSpec


def data_prepare_selection(
    config: RunConfig,
    dataset_config: DatasetConfig,
) -> tuple[list[str] | None, bool]:
    """Return ``(problem_names, all_problems)`` for auto-preparing a dataset."""
    include, _ = config.effective_filters(dataset_config)
    if include:
        return list(include), False
    return subset_selection(dataset_config)


def subset_selection(dataset_config: DatasetConfig) -> tuple[list[str] | None, bool]:
    """``(problem_names, all_problems)`` as the dataset's ``subset`` option gives them."""
    subset = dataset_config.dataset_options.get("subset")
    if isinstance(subset, str):
        normalized = subset.strip()
        if normalized.lower() == "all":
            return None, True
        if "," in normalized:
            return [item.strip() for item in normalized.split(",") if item.strip()], False
        if normalized and normalized.lower() != "default" and _subset_lists_problems(
            dataset_config.name
        ):
            return [normalized], False
    if isinstance(subset, (list, tuple, set)):
        return [str(item) for item in subset], False
    return None, False


def _subset_lists_problems(dataset_name: str) -> bool:
    from solver_benchmarks.datasets import DATASETS, get_dataset

    # An error importing the loader (a KeyError included) is raised as it is.
    if dataset_name not in DATASETS:
        return False
    return bool(getattr(get_dataset(dataset_name), "subset_lists_problems", False))


def unlisted_files(
    dataset: Any, names: Iterable[str], listed: list[ProblemSpec]
) -> dict[str, Path]:
    """The file of each of ``names`` that the data directory holds although
    ``listed``, the dataset's problems, has no such problem.

    Preparing the data again does not change that. A dataset leaves out a file
    it cannot read, one whose problem it does not take (CBLIB's mixed-integer
    and semidefinite instances) and one that its options exclude.
    """
    # libsvm_qp's subset names a data set, a1a, whose problem is svm_dual_a1a.
    subset_name = getattr(dataset, "subset_name", str)
    present = {name for problem in listed for name in (problem.name, subset_name(problem.name))}
    names = [name for name in names if name not in present]
    folder = getattr(dataset, "data_dir", None)
    if not names or folder is None or not Path(folder).is_dir():
        return {}
    used = {problem.path for problem in listed}
    files = [path for path in sorted(Path(folder).iterdir()) if path not in used and path.is_file()]
    found = {}
    for name in names:
        path = next((path for path in files if path.name.startswith(f"{name}.")), None)
        if path is not None:
            found[name] = path
    return found


def unlisted_files_message(dataset_name: str, files: dict[str, Path]) -> str:
    several = len(files) > 1
    return (
        f"{dataset_name} does not list {', '.join(repr(name) for name in files)}, although "
        f"{', '.join(str(path) for path in files.values())} {'are' if several else 'is'} there: "
        "the dataset does not take that kind of problem, its options leave it out, or the file "
        "is damaged. Preparing it again changes nothing; delete a damaged file first."
    )


def data_prepare_command(
    dataset_config: DatasetConfig,
    *,
    problem_names: list[str] | None = None,
    all_problems: bool = False,
    repo_root: str | Path | None = None,
) -> str:
    parts: list[str] = ["bench", "data", "prepare", dataset_config.name]
    if repo_root is not None:
        parts.extend(["--repo-root", str(repo_root)])
    for key, value in sorted(dataset_config.dataset_options.items()):
        # The command line has no null: it would read the text "None".
        if value is not None:
            parts.extend(["--option", f"{key}={_format_option_value(value)}"])
    if all_problems:
        parts.append("--all")
    for problem in problem_names or []:
        parts.extend(["--problem", problem])
    return shell_join(parts)


def run_with_prepare_command(
    config_path: str | Path,
    *,
    run_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> str:
    parts = ["bench", "run", str(config_path), "--prepare-data"]
    if run_dir is not None:
        parts.extend(["--run-dir", str(run_dir)])
    if repo_root is not None:
        parts.extend(["--repo-root", str(repo_root)])
    if data_root is not None:
        parts.extend(["--data-root", str(data_root)])
    return shell_join(parts)


def shell_join(parts: list[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def _format_option_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple, set)):
        return ",".join(str(item) for item in value)
    return str(value)
