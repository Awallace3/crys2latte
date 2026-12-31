from dataclasses import replace
from math import inf, nan, nextafter
from pathlib import Path
from runpy import run_path

import pytest
import qcelemental as qcel

import crystalatte as cle
from crystalatte.compute.backends.base import manifest_entry
from crystalatte.compute.results import IncompleteResultsError, Results, Row

HK = qcel.constants.hartree2kJmol
COCRYSTAL = Path(__file__).parents[1] / "cocrystals/salicylic_hydroxybenzamide/salicylic_hydroxybenzamide.cif"
HIGH = cle.ComputeSpec(program="psi4", method="mp2", basis="aug-cc-pvtz")
LOW = cle.ComputeSpec(program="psi4", method="mp2", basis="aug-cc-pvdz")
ML = cle.ComputeSpec(program="mace", method="small", basis="", bsse="nocp", use_defaults=False)


def results(multimers, energy):
    """Complete results with ``energy(i)`` hartree for the ``i``-th multimer"""
    rows = []
    for i, m in enumerate(multimers):
        info = manifest_entry(m)
        info["formulas"] = tuple(info["formulas"])
        rows.append(Row(id=m.id, energy=energy(i), status="complete", **info))
    return Results(rows)


@pytest.fixture(scope="module")
def dimers(ammonia):
    return cle.generate(ammonia, N=2, R=6.0, verbose=0)


@pytest.fixture(scope="module")
def near(dimers):
    return results(dimers, lambda i: -0.001 * (i + 1))


@pytest.fixture(scope="module")
def mid(dimers):
    return results(dimers, lambda i: 0.002 * (i + 1))


@pytest.fixture(scope="module")
def far(dimers):
    return results(dimers, lambda i: 1e-5 / (i + 1))


def test_split_includes_each_boundary(dimers):
    contacts = sorted(m.min_separation for m in dimers)
    for cutoffs, sizes in (
        ([contacts[1], contacts[4]], [2, 3, len(dimers) - 5]),
        ([nextafter(contacts[1], 0), nextafter(contacts[4], inf)], [1, 4, len(dimers) - 5]),
        ([0.0, inf], [0, len(dimers), 0]),
        ([contacts[1], contacts[1]], [2, 0, len(dimers) - 2]),
        ([], [len(dimers)]),
    ):
        groups = cle.split_by_contact(dimers, cutoffs)
        assert [len(g) for g in groups] == sizes
        assert sorted(m.id for g in groups for m in g) == sorted(m.id for m in dimers)


@pytest.mark.parametrize("cutoffs", [[-1.0], [nan], [4.0, 3.0], [3.0, nan]])
def test_split_rejects_bad_cutoffs(dimers, cutoffs):
    with pytest.raises(ValueError, match="ascending"):
        cle.split_by_contact(dimers, cutoffs)


def test_combine_endpoints(dimers, near, mid, far):
    empty = Results([])
    assert cle.combine_by_contact(dimers, [near], []).rows == near.rows
    assert cle.combine_by_contact(dimers, [near, empty, empty], [inf, inf]).rows == near.rows
    assert cle.combine_by_contact(dimers, [empty, mid, empty], [0.0, inf]).rows == mid.rows
    assert cle.combine_by_contact(dimers, [empty, empty, far], [0.0, 0.0]).rows == far.rows


def test_combine_changes_one_dimer_at_its_contact(dimers, near, far):
    for m, e_near, e_far in zip(dimers, near.rows, far.rows):
        d = m.min_separation
        step = (
            cle.combine_by_contact(dimers, [near, far], [d]).lattice_energy
            - cle.combine_by_contact(dimers, [near, far], [nextafter(d, 0)]).lattice_energy
        )
        assert step == pytest.approx(m.multiplicity / 2 * (e_near.energy - e_far.energy) * HK, rel=1e-9)


def test_combine_three_methods(dimers, near, mid, far):
    expected = 0.0
    for m, *rows in zip(dimers, near.rows, mid.rows, far.rows):
        level = 0 if m.min_separation <= 3.0 else 1 if m.min_separation <= 5.1 else 2
        expected += m.multiplicity / 2 * rows[level].energy * HK
    assert all(cle.split_by_contact(dimers, [3.0, 5.1]))
    combined = cle.combine_by_contact(dimers, [near, mid, far], [3.0, 5.1])
    assert combined.lattice_energy == pytest.approx(expected, rel=1e-12)


def test_combine_uses_current_weights_and_ids(dimers, near, far):
    stale = Results([replace(r, weight=99.0, multiplicity=99) for r in reversed(near.rows)])
    current = cle.combine_by_contact(dimers, [near, far], [4.0])
    assert cle.combine_by_contact(dimers, [stale, far], [4.0]).rows == current.rows


def test_combine_never_substitutes_another_method(dimers, near, mid, far):
    closest = min(dimers, key=lambda m: m.min_separation).id
    for rows, status in (
        ([r for r in near.rows if r.id != closest], "pending"),
        ([replace(r, energy=None, status="failed") if r.id == closest else r for r in near.rows], "failed"),
    ):
        combined = cle.combine_by_contact(dimers, [Results(rows), mid, far], [4.0, 5.1])
        assert combined.missing[2][status] == [closest]
        with pytest.raises(IncompleteResultsError):
            combined.lattice_energy


def test_combine_rejects_bad_methods(dimers, near, far):
    with pytest.raises(ValueError, match="more than once"):
        cle.combine_by_contact(dimers, [near, Results(far.rows * 2)], [4.0])
    for cutoffs in ([], [3.0, 4.0]):
        with pytest.raises(ValueError, match="2 methods need 1 cutoffs"):
            cle.combine_by_contact(dimers, [near, far], cutoffs)


@pytest.mark.parametrize("change", [{"energy": None}, {"energy": nan}, {"energy": inf}, {"N": 3}])
def test_combine_rejects_invalid_selected_result(dimers, near, change):
    bad = replace(near.rows[0], **change)
    with pytest.raises(ValueError, match=bad.id):
        cle.combine_by_contact(dimers, [Results([bad, *near.rows[1:]])], [])


def test_cocrystal_weights():
    multimers = cle.generate(next(cle.from_cif(str(COCRYSTAL))), N=2, R=4.0, verbose=0)
    groups = cle.split_by_contact(multimers, [2.2, 3.0])
    assert all(groups)
    combined = cle.combine_by_contact(multimers, [results(g, lambda i: -0.001) for g in groups], [2.2, 3.0])
    assert combined.lattice_energy == pytest.approx(-0.001 * sum(m.weight for m in multimers) * HK, rel=1e-12)


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Three LocalBackends whose single-point energies are the number of real atoms times a per-method constant"""
    pytest.importorskip("qcengine")
    pytest.importorskip("qcmanybody")
    from crystalatte.compute.backends import local

    calls = []

    def fake(atomic_input, program, task_config):
        model, real = atomic_input["model"], atomic_input["molecule"]["real"]
        calls.append((program, model["basis"], all(real)))
        size = {"aug-cc-pvtz": 1.0, "aug-cc-pvdz": 2.0, "": 3.0}[model["basis"]]
        return {"success": True, "energy": -size * sum(real) ** 2, "error": None, "provenance": {}}

    monkeypatch.setattr(local, "_run_task", fake)
    backends = [cle.LocalBackend(tmp_path / name, ncores=1, memory_per_task=1) for name in ("high", "low", "ml")]
    return backends, calls


@pytest.mark.parametrize("N", [2, 3])
def test_submit_runs_each_multimer_at_one_level(ammonia, run, N):
    multimers = cle.generate(ammonia, N=N, R=6.0 if N == 2 else 4.0, verbose=0)
    contacts = sorted(m.min_separation for m in multimers)
    cutoffs = [contacts[0], contacts[len(contacts) // 2]]
    sizes = [len(g) for g in cle.split_by_contact(multimers, cutoffs)]
    assert all(sizes) or N == 3
    backends, calls = run
    cle.submit_by_contact(multimers, [HIGH, LOW, ML], cutoffs, backends)

    per_multimer = 2**N - 1
    assert [sum(c[1] == basis for c in calls) for basis in ("aug-cc-pvtz", "aug-cc-pvdz", "")] == [
        n * per_multimer for n in sizes
    ]
    # counterpoise QM keeps its ghosts; without counterpoise the ML inputs have none
    assert not all(real for _, basis, real in calls if basis)
    assert all(real for _, basis, real in calls if not basis)

    expected = 0.0
    for m in multimers:
        level = sum(m.min_separation > c for c in cutoffs)
        # E = -k n^2 for n atoms: pairs leave -2 k n_a n_b, and there is no three-body term
        expected += m.multiplicity / N * (-2 * (level + 1) * 4 * 4 if N == 2 else 0.0) * HK
    collected = cle.collect_by_contact(multimers, cutoffs, backends)
    assert collected.lattice_energy == pytest.approx(expected, rel=1e-9, abs=1e-6)

    done = len(calls)
    cle.submit_by_contact(multimers, [HIGH, LOW, ML], cutoffs, backends)
    assert len(calls) == done


def test_empty_level_leaves_its_backend_untouched(dimers, run):
    backends, calls = run
    cle.submit_by_contact(dimers, [HIGH, LOW, ML], [4.0, 4.0], backends)
    assert not backends[1].workdir.exists() and {c[1] for c in calls} == {"aug-cc-pvtz", ""}
    assert cle.collect_by_contact(dimers, [4.0, 4.0], backends).complete


def test_collect_reports_incomplete(dimers, run):
    backends, _ = run
    cle.submit_by_contact(dimers, [HIGH, LOW, ML], [3.0, 5.1], backends)
    # a wider first cutoff needs multimers that the first method has not run
    with pytest.raises(IncompleteResultsError):
        cle.collect_by_contact(dimers, [4.0, 5.1], backends)
    assert len(cle.collect_by_contact(dimers, [4.0, 5.1], backends, partial=True).missing[2]["pending"]) == 1


def test_submit_checks_before_running(dimers, run):
    backends, calls = run
    with pytest.raises(ValueError, match="as many backends"):
        cle.submit_by_contact(dimers, [HIGH, ML], [4.0], backends)
    with pytest.raises(ValueError, match="need 2 cutoffs"):
        cle.submit_by_contact(dimers, [HIGH, LOW, ML], [4.0], backends)
    assert not calls


def test_multi_cutoff_example(tmp_path, monkeypatch):
    pytest.importorskip("qcengine")
    pytest.importorskip("qcmanybody")
    from crystalatte.compute.backends import local

    # Exercise the shipped main(), including both orders and its restart path.
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake(atomic_input, program, task_config):
        model = atomic_input["model"]
        atoms = atomic_input["molecule"]
        assert program == "psi4"
        if model["method"].startswith("mp2/"):
            assert atomic_input["keywords"]["r_convergence"] == 10
        calls.append((len(atoms["symbols"]), model["method"], model["basis"]))
        n = sum(atoms["real"])
        return {"success": True, "energy": -1e-6 * n**3, "error": None, "provenance": {}}

    monkeypatch.setattr(local, "_run_task", fake)
    main = run_path(str(Path(__file__).parents[2] / "scripts/run_multi_cutoff.py"))["main"]
    result = main()
    # Counterpoise keeps all atoms (including ghosts) in each of 3 or 7 subsets.
    cbs = "mp2/aug-cc-pv[tq]z + d:fno-ccsd(t)/aug-cc-pvdz"
    assert calls.count((8, cbs, "")) == 2 * 3
    assert calls.count((8, "wb97m-v", "def2-tzvpd")) == 2 * 3
    assert calls.count((8, "hf-d4", "aug-cc-pvdz")) == 4 * 3
    assert calls.count((12, cbs, "")) == 3 * 7
    assert calls.count((12, "wb97m-v", "def2-tzvpd")) == 1 * 7
    assert set(result.by_order) == {2, 3}
    assert result.lattice_energy == pytest.approx(sum(result.by_order.values()))
    assert len(calls) == sum(2**row.N - 1 for row in result.rows)
    calls.clear()
    assert main().rows == result.rows
    assert not calls
