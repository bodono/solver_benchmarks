"""Generate the sharded run configs for the SCS performance campaign.

One shard = one (dataset, solver variant, tolerance) so that every shard can
run in its own container with ``parallelism: 1`` (uncontended timings) and
the shards can fan out across as many machines as there are shards. The
output is a JSON spec consumed by tools/bench_modal.py; the same YAML
configs can be run locally with ``bench run``.

Usage: python tools/make_campaign.py OUT_DIR [--families qp,lp,sdp] [--tols 1e-4,1e-6] [--threads 4]

Families: qp, lp, sdp, lpbig (the Mittelmann LP set) and infeas (the
infeasible NETLIB LPs, with the LP solvers). Solver ids end in the tolerance
tag (``clarabel_1e-4``, ``clarabel_5e-5``), which is how tools/make_figures.py
tells the tolerances apart; HiGHS's ends in the tolerance it requests, which
is 1e-7 at every tag from 1e-7 up (``highs_1e-7``, one shard per dataset
however many such tags; see ``solver_variants``).

``--threads`` is the thread count of every CPU solver with a thread setting
(``THREADED_SOLVERS``). The default is what tools/bench_modal.py gives the
solvers threaded through OpenMP or a BLAS (the 4 cores of its CPU containers;
its own ``--threads`` changes that), so that all run on equal terms. For a
run without it, export ``OMP_NUM_THREADS``, ``MKL_NUM_THREADS`` and
``OPENBLAS_NUM_THREADS`` with the same count.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import yaml

QP_LP_TIMEOUT = 300.0
SDP_TIMEOUT = 900.0
LPBIG_TIMEOUT = 1800.0

# Mittelmann LP benchmark set (plato.asu.edu/ftp/lptestset), largest first by
# download size, dealt round-robin into three chunks so that no shard can run
# longer than ~13 x (LPBIG_TIMEOUT + 60 s) and every chunk carries a mix of
# large and small instances.
MITTELMANN_LP = [
    "Dual2_5000", "dlr2", "L2CTA3D", "thk_48", "thk_63", "set-cover-model", "a2864", "dlr1",
    "L1_sixm1000obs", "fhnw-binschedule1", "tpl-tub-ws1617", "s82", "scpm1", "Primal2_1000",
    "square41", "supportcase19", "bharat", "L1_sixm250obs", "neos-3025225", "neos-5052403-cygnet",
    "woodlands09", "neos-5251015", "s100", "savsched1", "graph40-40", "datt256_lp", "s250r10",
    "ex10", "physiciansched3-3", "rmine15", "bdry2", "supportcase10", "Linf_520c",
    "chromaticindex1024-7", "irish-electricity", "brazil3", "qap15",
]
MITTELMANN_CHUNKS = [sorted(MITTELMANN_LP[i::3]) for i in range(3)]

# Datasets per family. `id` is the result-table label; options select subsets.
FAMILIES: dict[str, list[dict]] = {
    "qp": [
        {"name": "maros_meszaros", "id": "maros_meszaros"},
        {"name": "qplib", "id": "qplib", "dataset_options": {"subset": "all"}},
    ],
    "lp": [
        {"name": "netlib", "id": "netlib", "dataset_options": {"subset": "feasible"}},
        {"name": "kennington", "id": "kennington"},
        {"name": "miplib", "id": "miplib_relax", "dataset_options": {"max_size_mb": 20}},
    ],
    "sdp": [
        {"name": "sdplib", "id": "sdplib"},
        {"name": "mittelmann_sdp", "id": "mittelmann_sdp", "dataset_options": {"subset": "all"}},
    ],
    # Large LPs, 1800 s limit, 64 GB containers (see bench_modal --cpu-kind cpu_big). The
    # published campaign ran this family at 1e-4 only: generate it with --tols 1e-4.
    "lpbig": [
        {"name": "mittelmann", "id": f"mittelmann{k}", "include": chunk}
        for k, chunk in enumerate(MITTELMANN_CHUNKS)
    ],
    # Infeasible NETLIB LPs: success is a verified infeasibility certificate.
    "infeas": [
        {"name": "netlib", "id": "netlib_infeasible", "dataset_options": {"subset": "infeasible"}},
    ],
}


def tolerance_tag(tol: float) -> str:
    """The suffix of a solver id: ``1e-4`` for 1e-4, ``1.5e-5`` for 1.5e-5."""
    mantissa, exponent = f"{float(tol):e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


class CertificateKnob(NamedTuple):
    """One infeasibility (certificate) tolerance of a solver: its default in
    the library version named in ``CERTIFICATE_RULE``, and whether a larger
    value is the tighter test (a margin the certificate must clear) rather
    than a smaller one (a bound its residuals must stay under)."""

    default: float
    larger_is_tighter: bool = False

    def at(self, tol: float) -> float:
        """The tighter of ``tol`` and the default."""
        tol = float(tol)
        return max(tol, self.default) if self.larger_is_tighter else min(tol, self.default)


# SCS's eps_infeas is the tighter of the tag and SCS's default, 1e-7: 1e-7
# at the 1e-4 to 1e-6 tags and the tag at 1e-8, in every family and on
# every problem. SCS's default is 1e-7 whatever eps_abs and eps_rel
# are, and a certificate threshold looser than the default is not how users
# run SCS; at 1e-4 the tag also cost SCS feasible solves (README, "The
# tolerance"). SCS still looks for a certificate on every problem (detection
# stays on), and its certificates are verified at 10 x the tag like every
# solver's.
SCS_EPS_INFEAS_DEFAULT = 1e-7

# HiGHS's default primal and dual feasibility tolerances (and those of its
# other tests, below; checked on highspy 1.15.1 and 1.16.1).
HIGHS_DEFAULT_TOLERANCE = 1e-7
# The other tolerances HiGHS stops at, with their defaults. No certificate
# rests on them, so they are not in CERTIFICATE_RULE; a tag below a default
# sets it to the tag, so that highs_<tag> asks for its tag in every test.
HIGHS_SOLUTION_TOLERANCES = {
    "primal_residual_tolerance": HIGHS_DEFAULT_TOLERANCE,
    "dual_residual_tolerance": HIGHS_DEFAULT_TOLERANCE,
    "optimality_tolerance": HIGHS_DEFAULT_TOLERANCE,
    "ipm_optimality_tolerance": 1e-8,
}

# The CPU solvers whose adapter has a thread setting; their variants get
# --threads. OSQP and ProxQP are single-threaded. SCS, QTQP's MKL Pardiso and
# CVXOPT take the count of the OpenMP, MKL and BLAS they are built on, which
# the environment sets (module docstring), so ``threads`` would not reach them.
THREADED_SOLVERS = frozenset({"clarabel", "highs", "piqp", "pdlp", "sdpa", "cpo3"})
DEFAULT_THREADS = 4

# The infeasibility (certificate) tolerances of each campaign solver. Every
# variant sets each of them to the tighter of the variant's tag and the
# solver's own default (``CertificateKnob.at``), the rule SCS's eps_infeas
# had first (above) and the SCS 3.4.0 baseline ran every solver under (since
# 2026-12-04; before, the other solvers' knobs were at the tag). A knob looser
# than the solver's default is not how users run it, and it can end solves
# early, though on a feasible problem a certificate is always a failure:
# with its knobs at the 1e-4 to 1e-6 tags, PDLP's test (a bare ratio)
# accepted ordinary iterates of feasible LPs, and 165 of its 167 claims on
# the NETLIB, Kennington and MIPLIB LPs of that baseline were on problems
# another solver verified optimal. A tighter test passes at a subset of the
# checks a looser one passes at, so a run the looser test never stopped
# follows the same path.
# Verification still holds a row's certificates to 10 x its tag, like its
# solutions (README, "The tolerance"), so the request is never looser than
# that check; it is not the same test, since each solver measures
# certificates in its own units. The knobs are set in every family, the
# feasible ones included.
# Defaults are those of the versions named; directions:
# - scs: eps_infeas 1e-7 (SCS 3.x documentation).
# - clarabel 0.11.1, qtqp 0.0.7 and cpo3 0.0.1 (cpo3's Settings, also at
#   its main branch of 2026-12-07): tol_infeas_rel (1e-8) is the residual
#   test; tol_infeas_abs (1e-8) is the margin a certificate's objective term
#   must clear (b'y < -tol_infeas_abs), where larger is tighter, so it stays
#   at the tag at every tag from 1e-8 up.
# - osqp 1.1.3: eps_prim_inf, eps_dual_inf 1e-4, residual bounds.
# - proxqp (proxsuite 0.8.4) and piqp 0.8.1: eps_primal_inf, eps_dual_inf
#   1e-4. Each is both a residual bound and an objective margin, so neither
#   direction is tighter in both parts; they take the smaller value, which
#   keeps the residual part (the one verification checks) never looser than
#   the default, and is the tag at every tag up to 1e-4. PIQP has had them
#   since 0.7.0 (piqp 0.6 declared infeasibility from eps_abs / eps_rel and
#   infeasibility_threshold, a threshold on its proximal-point residuals).
# - pdlp (OR-Tools 9.15): TerminationCriteria eps_primal_infeasible,
#   eps_dual_infeasible 1e-8, set through parameters_text.
# - cuopt 26.08 and 26.10 (source): its PDLP's primal_infeasible_tolerance,
#   dual_infeasible_tolerance 1e-10; they act only with PDLP's infeasibility
#   detection, which solver_variants turns on.
# - highs: none of its own; its infeasibility verdicts use its primal and
#   dual feasibility tolerances (default 1e-7), which are its solution
#   tolerances too. Under the rule they are 1e-7 at every tag from 1e-7 up,
#   and HiGHS runs at its defaults there (see solver_variants).
# - cvxopt 1.3.3: none of its own; feastol (default 1e-7) is its
#   certificate test, and its solution feasibility tolerance too. abstol
#   and reltol stay at the tag.
# - sdpa: none.
# A solver missing here is a KeyError in certificate_settings, so a new
# campaign solver needs a decision.
CERTIFICATE_RULE: dict[str, dict[str, CertificateKnob]] = {
    "scs": {"eps_infeas": CertificateKnob(SCS_EPS_INFEAS_DEFAULT)},
    "clarabel": {"tol_infeas_abs": CertificateKnob(1e-8, larger_is_tighter=True),
                 "tol_infeas_rel": CertificateKnob(1e-8)},
    "osqp": {"eps_prim_inf": CertificateKnob(1e-4), "eps_dual_inf": CertificateKnob(1e-4)},
    "cpo3": {"tol_infeas_abs": CertificateKnob(1e-8, larger_is_tighter=True),
             "tol_infeas_rel": CertificateKnob(1e-8)},
    "qtqp": {"tol_infeas_abs": CertificateKnob(1e-8, larger_is_tighter=True),
             "tol_infeas_rel": CertificateKnob(1e-8)},
    "cuopt": {"primal_infeasible_tolerance": CertificateKnob(1e-10),
              "dual_infeasible_tolerance": CertificateKnob(1e-10)},
    "pdlp": {"eps_primal_infeasible": CertificateKnob(1e-8), "eps_dual_infeasible": CertificateKnob(1e-8)},
    "proxqp": {"eps_primal_inf": CertificateKnob(1e-4), "eps_dual_inf": CertificateKnob(1e-4)},
    "piqp": {"eps_primal_inf": CertificateKnob(1e-4), "eps_dual_inf": CertificateKnob(1e-4)},
    "highs": {"primal_feasibility_tolerance": CertificateKnob(HIGHS_DEFAULT_TOLERANCE),
              "dual_feasibility_tolerance": CertificateKnob(HIGHS_DEFAULT_TOLERANCE)},
    "cvxopt": {"feastol": CertificateKnob(1e-7)},
    "sdpa": {},
}


def certificate_settings(solver: str, tol: float) -> dict:
    """The settings that ask ``solver`` for certificates at the tighter of
    ``tol`` and its own default, per knob (``CERTIFICATE_RULE``; a solver
    missing there is a KeyError, so a new campaign solver needs a
    decision)."""
    values = {knob: spec.at(tol) for knob, spec in CERTIFICATE_RULE[solver].items()}
    if solver == "pdlp":
        fields = " ".join(f"{knob}: {value!r}" for knob, value in values.items())
        return {"parameters_text": f"termination_criteria {{ {fields} }}"}
    return values


def with_certificate_settings(variant: dict, tol: float) -> dict:
    """``variant`` with its solver's ``certificate_settings`` at ``tol``
    added to its settings. A variant that sets one of those keys itself (a
    PDLP variant's own ``parameters_text``) is refused rather than silently
    overwritten: merge the two by hand."""
    extra = certificate_settings(variant["solver"], tol)
    clash = sorted(set(extra) & set(variant["settings"]))
    if clash:
        raise ValueError(f"campaign variant {variant['id']} sets {', '.join(clash)} itself, which its "
                         "certificate settings would overwrite; merge them by hand")
    variant["settings"].update(extra)
    return variant


def solver_variants(family: str, tol: float, timeout: float, threads: int = DEFAULT_THREADS) -> list[dict]:
    """Solver settings at a common nominal tolerance ``tol``, on ``threads``
    threads for every CPU solver with a thread setting (``THREADED_SOLVERS``).

    Every solver runs the same general settings on every problem, and none
    is told whether a problem is feasible: a user cannot know that in
    advance, and a solver that knew its problems were feasible could be
    faster by ignoring infeasibility (SCS could). So a variant's settings
    are the same in every family it runs in, apart from its time limit
    (``timeout``, the harness's budget for the family), and the same at
    every tag apart from the tolerances the tag sets; and every solver keeps
    its infeasibility detection on everywhere, cuOpt's included, which its
    default turns off. The family only picks which solvers run, by problem
    class (ProxQP on QPs, CVXOPT and SDPA on SDPs, ...), never by
    feasibility: the infeasible LPs run the LP family's solvers with the LP
    family's settings. tests/test_tools.py checks both.

    Each solver's own tolerance semantics differ, so nothing here is treated
    as proof of accuracy: every analysis of the results (``bench report``,
    tools/make_figures.py) verifies each solve against the harness's
    independent KKT residuals at 10 x the tolerance its settings request,
    for its solutions and its infeasibility certificates alike, which is
    ``tol`` for every variant but ``highs_1e-7`` (below). Every variant also asks
    its solver for certificates at the tighter of ``tol`` and the solver's
    own default, knob by knob (``certificate_settings``,
    ``CERTIFICATE_RULE``, in every family), so it never asks for them looser
    than verification accepts them, nor looser than the solver's users get
    them.

    HiGHS has no certificate knob of its own: its infeasibility verdicts use
    its primal and dual feasibility tolerances, which are also its solution
    tolerances. Under the rule it runs at its default tolerances at every tag
    from 1e-7 up, so there its variant is ``highs_1e-7`` whatever ``tol``: one
    run, which ``make_figures --use-run highs=1e-7`` shows in the other
    tolerances' figures, verified at 10 x each figure's tolerance. Below 1e-7
    it is ``highs_<tag>``, with every tolerance at the tag
    (``HIGHS_SOLUTION_TOLERANCES`` for the others). Each variant's ``tol`` is
    the tolerance its id ends in.
    """
    t = float(tol)
    tag = tolerance_tag(t)
    # HiGHS's feasibility tolerances under the certificate rule (both alike),
    # the tolerance its id ends in (see above).
    highs_tol = CERTIFICATE_RULE["highs"]["primal_feasibility_tolerance"].at(t)
    # The infeasible LPs are run with the LP family's solvers.
    if family == "infeas":
        family = "lp"
    scs_common = {"eps_abs": t, "eps_rel": t, "max_iters": 1_000_000, "time_limit_secs": timeout}
    variants = [
        {"id": f"scs_cpu_{tag}", "solver": "scs", "settings": dict(scs_common), "gpu": False},
        {"id": f"scs_cudss_{tag}", "solver": "scs", "settings": {**scs_common, "linear_solver": "cudss"}, "gpu": True},
        # On SDPs in the 64 GB containers its exclusions were measured in
        # (SOLVER_DATASET_EXCLUDE).
        {"id": f"clarabel_{tag}", "solver": "clarabel",
         "settings": {"tol_feas": t, "tol_gap_abs": t, "tol_gap_rel": t, "time_limit": timeout}, "gpu": False,
         "runner": "cpu_big" if family == "sdp" else "cpu"},
    ]
    if family in ("qp", "lp"):
        variants += [
            {"id": f"osqp_{tag}", "solver": "osqp",
             "settings": {"eps_abs": t, "eps_rel": t, "max_iter": 1_000_000, "time_limit": timeout}, "gpu": False},
        ]
    if family in ("qp", "lp", "lpbig"):
        variants += [
            {"id": f"piqp_{tag}", "solver": "piqp",
             "settings": {"eps_abs": t, "eps_rel": t, "max_iter": 1_000_000, "time_limit": timeout}, "gpu": False},
            # Its feasibility tolerances come from the certificate rule
            # (CERTIFICATE_RULE), its id from the tolerance it requests.
            {"id": f"highs_{tolerance_tag(highs_tol)}", "tol": highs_tol, "solver": "highs",
             "settings": {"time_limit": timeout,
                          **{knob: t for knob, default in HIGHS_SOLUTION_TOLERANCES.items() if t < default}},
             "gpu": False},
        ]
    if family == "qp":
        # ProxQP is a QP method; on pure LPs it declares feasible problems
        # infeasible at these tolerances (netlib afiro, adlittle), so it is
        # compared on the QP family only.
        variants.append(
            {"id": f"proxqp_{tag}", "solver": "proxqp",
             "settings": {"eps_abs": t, "eps_rel": t, "max_iter": 1_000_000, "time_limit": timeout}, "gpu": False}
        )
    if family in ("qp", "lp", "lpbig"):
        # NVIDIA cuOpt: GPU PDLP for LP, GPU barrier for QP; the like-for-like GPU comparator.
        # Its PDLP's infeasibility detection is off by cuOpt's default, which
        # is right only for a problem known in advance to be feasible; a user
        # cannot know that, so every solver keeps infeasibility detection on
        # everywhere, and cuOpt's is turned on in every family (cuOpt's
        # infeasibility_detection; the adapter's default too). Its dual
        # simplex and barrier, which run concurrently with PDLP on an LP,
        # detect infeasibility either way.
        variants.append(
            {"id": f"cuopt_{tag}", "solver": "cuopt",
             "settings": {"eps": t, "infeasibility_detection": True, "time_limit": timeout},
             "gpu": True, "runner": "cuopt"}
        )
    if family in ("qp", "lp", "lpbig"):
        # QTQP (pure-Python interior point): MKL Pardiso and cuDSS backends. Kept for
        # the record, not shown on the SCS site. No time-limit knob: the harness
        # worker timeout is the only stop.
        # QTQP 0.0.7 uses Clarabel-style termination settings.
        qtqp_common = {"tol_feas": t, "tol_gap_abs": t, "tol_gap_rel": t, "max_iter": 200, "verbose": False}
        variants += [
            {"id": f"qtqp_mkl_{tag}", "solver": "qtqp", "settings": {**qtqp_common, "linear_solver": "pardiso"},
             "gpu": False, "runner": "qtqp_cpu"},
            {"id": f"qtqp_cudss_{tag}", "solver": "qtqp", "settings": {**qtqp_common, "linear_solver": "cudss"},
             "gpu": True, "runner": "qtqp_gpu"},
        ]
    if family in ("qp", "lp", "lpbig"):
        # cpo3 (Rust interior point, Faer backend): Clarabel-style tolerances and
        # a native time limit; runs on its own image (runner cpo3_cpu).
        variants.append(
            {"id": f"cpo3_{tag}", "solver": "cpo3",
             "settings": {"tol_feas": t, "tol_gap_abs": t, "tol_gap_rel": t, "max_iters": 200,
                          "time_limit": timeout, "verbose": False},
             "gpu": False, "runner": "cpo3_cpu"}
        )
    if family in ("lp", "lpbig"):
        variants.append(
            {"id": f"pdlp_{tag}", "solver": "pdlp",
             "settings": {"eps_abs": t, "eps_rel": t, "solver_time_limit_sec": timeout}, "gpu": False, "runner": "pdlp"}
        )
    if family == "sdp":
        variants += [
            # feastol, its certificate test, comes from the certificate rule.
            {"id": f"cvxopt_{tag}", "solver": "cvxopt", "settings": {"abstol": t, "reltol": t}, "gpu": False},
            {"id": f"sdpa_{tag}", "solver": "sdpa",
             "settings": {"eps_abs": t, "eps_rel": t, "time_limit": timeout}, "gpu": False},
        ]
    for variant in variants:
        if variant["solver"] in THREADED_SOLVERS:
            variant["settings"]["threads"] = threads
    return [with_certificate_settings({"tol": t, **variant}, t) for variant in variants]


# Instances left out of a solver's shards because they take the container
# down, and the rest of the shard with it; they are counted as failures for
# it. Measured, never inferred from a problem's size: Clarabel 0.11.1 ran out
# of the 64 GB of a cpu_big container on each of these. Its other SDPLIB
# instances with a PSD block of side 500 or more run: at its defaults it
# solved six of them in 2 to 194 s (maxG11, maxG32, mcp500-1, mcp500-2, qpG11,
# thetaG11: it decomposes sparse blocks), reached the time limit on nine and
# aborted on maxG60, which costs that row only.
SOLVER_DATASET_EXCLUDE = {
    ("clarabel", "sdplib"): ["equalG11", "equalG51", "maxG55"],
    ("clarabel", "mittelmann_sdp"): ["G40mc"],
}


def shard_config(family: str, dataset: dict, variant: dict, timeout: float) -> dict:
    solver = {k: v for k, v in variant.items() if k not in ("gpu", "runner", "tol")}
    excluded = SOLVER_DATASET_EXCLUDE.get((variant["solver"], dataset["id"]))
    if excluded:
        dataset = {**dataset, "exclude": list(excluded)}
    return {
        "run": {
            "name": f"{family}_{dataset['id']}_{variant['id']}",
            "output_dir": "results",
            "parallelism": 1,
            "resume": True,
            "timeout_seconds": timeout + 60.0,
            "datasets": [dataset],
        },
        "solvers": [solver],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--families", default="qp,lp,sdp")
    ap.add_argument("--tols", default="1e-4,1e-6")
    ap.add_argument("--threads", type=int, default=DEFAULT_THREADS,
                    help="thread count of every CPU solver with a thread setting (default %(default)s, the cores of "
                         "bench_modal's CPU containers)")
    ap.add_argument("--only-solver", default=None, help="comma-separated substring filters on solver id")
    ap.add_argument("--only-dataset", default=None, help="substring filter on dataset id")
    args = ap.parse_args()
    if args.threads < 1:
        ap.error(f"--threads must be at least 1, got {args.threads}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shards = []
    written: dict[str, dict] = {}
    for family in args.families.split(","):
        timeout = {"sdp": SDP_TIMEOUT, "lpbig": LPBIG_TIMEOUT}.get(family, QP_LP_TIMEOUT)
        for dataset in FAMILIES[family]:
            if args.only_dataset and args.only_dataset not in dataset["id"]:
                continue
            for tol in (float(x) for x in args.tols.split(",")):
                for variant in solver_variants(family, tol, timeout, args.threads):
                    if args.only_solver and not any(x in variant["id"] for x in args.only_solver.split(",")):
                        continue
                    cfg = shard_config(family, dataset, variant, timeout)
                    name = cfg["run"]["name"]
                    if name in written:
                        # The same variant at another tag (HiGHS's highs_1e-7 at
                        # every tag from 1e-7 up): one shard.
                        if written[name] != cfg:
                            raise ValueError(f"two different configs named {name}")
                        continue
                    written[name] = cfg
                    path = args.out_dir / f"{name}.yaml"
                    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
                    shards.append({"name": name, "family": family, "dataset": dataset["id"],
                                   "solver_id": variant["id"], "tol": variant["tol"], "gpu": variant["gpu"],
                                   "runner": variant.get("runner", "gpu" if variant["gpu"] else "cpu"),
                                   "config": str(path)})
    spec = args.out_dir / "campaign.json"
    spec.write_text(json.dumps(shards, indent=2))
    gpu = sum(1 for s in shards if s["gpu"])
    print(f"{len(shards)} shards ({gpu} GPU) written under {args.out_dir}; spec: {spec}")


if __name__ == "__main__":
    main()
