from dataclasses import replace
from math import inf, nan, nextafter
from pathlib import Path

import numpy as np
import pytest
import qcelemental as qcel

import crystalatte as cle
from crystalatte.compute.results import IncompleteResultsError, Results

HK = qcel.constants.hartree2kJmol
COCRYSTAL = Path(__file__).parents[1] / "cocrystals/salicylic_hydroxybenzamide/salicylic_hydroxybenzamide.cif"


def lj(molecules):
    """Pairwise-additive toy interaction between fragments, in hartree"""
    return [
        sum(
            float(np.sum(1e3 / r**12 - 1.0 / r**6))
            for i in range(len(m.fragments))
            for j in range(i)
            for r in [np.linalg.norm(m.geometry[m.fragments[i]][:, None] - m.geometry[m.fragments[j]], axis=-1)]
        )
        for m in molecules
    ]


def total(molecules):
    """Many-body toy total energy: a function of the summed charge and of the size of the cluster"""
    return [1e-4 * sum(m.atomic_numbers) ** 3 + 1e-3 * np.linalg.norm(m.geometry - m.geometry.mean(0)) for m in molecules]


@pytest.fixture(scope="module")
def dimers(ammonia):
    return cle.generate(ammonia, N=2, R=6.0, verbose=0)


@pytest.fixture(scope="module")
def near(dimers):
    return cle.predict(dimers, lambda ms: [-0.001 * (i + 1) for i in range(len(ms))])


@pytest.fixture(scope="module")
def far(dimers):
    return cle.predict(dimers, lj)


def test_predict_weights_each_energy_once(dimers):
    results = cle.predict(dimers, lj)
    assert [r.id for r in results.rows] == [m.id for m in dimers]
    # Z' = 1, so the weight is multiplicity / N
    expected = sum(m.multiplicity / 2 * e for m, e in zip(dimers, lj([m.to_molecule() for m in dimers])))
    assert results.lattice_energy == pytest.approx(expected * HK, rel=1e-12)


@pytest.mark.parametrize("batch_size", [1, 3, 64])
def test_predict_batches_in_order(dimers, batch_size):
    sizes = []

    def model(molecules):
        sizes.append(len(molecules))
        return lj(molecules)

    assert cle.predict(dimers, model, batch_size=batch_size).rows == cle.predict(dimers, lj).rows
    assert sum(sizes) == len(dimers) and max(sizes) <= batch_size


def test_predict_nonfinite_energy_fails_only_its_row(dimers):
    results = cle.predict(dimers, lambda ms: [nan, *[-0.001] * (len(ms) - 1)])
    assert [r.status for r in results.rows] == ["failed"] + ["complete"] * (len(dimers) - 1)
    with pytest.raises(IncompleteResultsError, match="model returned nan"):
        results.lattice_energy


@pytest.mark.parametrize("model", [lambda ms: [0.0], lambda ms: np.zeros((len(ms), 1))])
def test_predict_rejects_wrong_shape(dimers, model):
    with pytest.raises(ValueError, match="shape"):
        cle.predict(dimers, model)
    with pytest.raises(ValueError, match="shape"):
        cle.predict(dimers, cle.nonadditive(model))


@pytest.mark.parametrize("N", [2, 3])
def test_nonadditive_matches_qcmanybody_nocp(ammonia, N):
    qcmanybody = pytest.importorskip("qcmanybody")
    multimers = cle.generate(ammonia, N=N, R=4.0, verbose=0)
    spec = cle.ComputeSpec(program="toy", method="toy", basis="", bsse="nocp", use_defaults=False)
    rows = cle.predict(multimers, cle.nonadditive(total)).rows
    for m, row in zip(multimers, rows):
        core = qcmanybody.ManyBodyCore(m.to_molecule(), **spec.manybody_kwargs(N))
        energies = {label: {"energy": total([mol])[0]} for _, label, mol in core.iterate_molecules()}
        reference = core.analyze(energies)["results"][f"nocp_corrected_{N}_body_contribution_to_energy"]
        assert row.energy == pytest.approx(reference, abs=1e-11)


def test_nonadditive_subsets_are_isolated_and_frozen(ammonia):
    trimer = cle.generate(ammonia, N=3, R=4.0, verbose=0)[0]
    seen = []

    def record(molecules):
        seen.extend(molecules)
        return np.zeros(len(molecules))

    cle.predict([trimer], cle.nonadditive(record))
    assert sorted(len(m.symbols) for m in seen) == [4, 4, 4, 8, 8, 8, 12]
    assert all(m.real.all() for m in seen)
    for monomer, molecule in zip(trimer.monomers, seen):
        np.testing.assert_allclose(molecule.geometry * qcel.constants.bohr2angstroms, monomer.cart_coords, atol=1e-7)


def test_split_includes_the_boundary(dimers):
    contact = sorted(m.min_separation for m in dimers)[2]
    assert max(m.min_separation for m in cle.split_by_contact(dimers, contact)[0]) == contact
    assert min(m.min_separation for m in cle.split_by_contact(dimers, nextafter(contact, 0))[1]) == contact
    for bad in (-1.0, nan):
        with pytest.raises(ValueError, match="cutoff"):
            cle.split_by_contact(dimers, bad)


def test_combine_endpoints(dimers, near, far):
    assert cle.combine_by_contact(dimers, inf, near, Results([])).rows == near.rows
    assert cle.combine_by_contact(dimers, 0.0, Results([]), far).rows == far.rows


def test_combine_changes_one_dimer_at_its_contact(dimers, near, far):
    for m, e_near, e_far in zip(dimers, near.rows, far.rows):
        d = m.min_separation
        step = (
            cle.combine_by_contact(dimers, d, near, far).lattice_energy
            - cle.combine_by_contact(dimers, nextafter(d, 0), near, far).lattice_energy
        )
        assert step == pytest.approx(m.multiplicity / 2 * (e_near.energy - e_far.energy) * HK, rel=1e-9)


def test_combine_uses_current_weights_and_ids(dimers, near, far):
    stale = Results([replace(r, weight=99.0, multiplicity=99) for r in reversed(near.rows)])
    assert cle.combine_by_contact(dimers, 4.0, stale, far).rows == cle.combine_by_contact(dimers, 4.0, near, far).rows


def test_combine_never_substitutes_the_other_method(dimers, near, far):
    closest = min(dimers, key=lambda m: m.min_separation).id
    for rows, status in (
        ([r for r in near.rows if r.id != closest], "pending"),
        ([replace(r, energy=None, status="failed") if r.id == closest else r for r in near.rows], "failed"),
    ):
        hybrid = cle.combine_by_contact(dimers, 4.0, Results(rows), far)
        assert hybrid.missing[2][status] == [closest]
        with pytest.raises(IncompleteResultsError):
            hybrid.lattice_energy
    with pytest.raises(ValueError, match="more than once"):
        cle.combine_by_contact(dimers, 4.0, Results(near.rows * 2), far)


def test_cocrystal_weights():
    multimers = cle.generate(next(cle.from_cif(str(COCRYSTAL))), N=2, R=4.0, verbose=0)
    near_set, far_set = cle.split_by_contact(multimers, 2.5)
    assert near_set and far_set
    hybrid = cle.combine_by_contact(multimers, 2.5, cle.predict(near_set, lj), cle.predict(far_set, lj))
    assert hybrid.lattice_energy == pytest.approx(cle.predict(multimers, lj).lattice_energy, rel=1e-12)


def test_counterpoise_qm_near_ghost_free_model_far(tmp_path, dimers, monkeypatch):
    """The near side keeps its counterpoise ghosts; the model on the far side never sees one"""
    pytest.importorskip("qcengine")
    pytest.importorskip("qcmanybody")
    from crystalatte.compute.backends import local

    ghosts = []

    def fake_qm(atomic_input, program, task_config):
        ghosts.append(not all(atomic_input["molecule"]["real"]))
        return {"success": True, "energy": -1.0, "error": None, "provenance": {}}

    def model(molecules):
        assert all(m.real.all() for m in molecules)
        return lj(molecules)

    monkeypatch.setattr(local, "_run_task", fake_qm)
    near_set, far_set = cle.split_by_contact(dimers, 4.0)
    backend = cle.LocalBackend(tmp_path, ncores=1, memory_per_task=1)
    backend.submit(near_set, cle.ComputeSpec(program="psi4", method="hf", basis="sto-3g", bsse="cp"))
    assert sum(ghosts) == 2 * len(near_set) and len(ghosts) == 3 * len(near_set)
    hybrid = cle.combine_by_contact(dimers, 4.0, backend.collect(), cle.predict(far_set, model))
    expected = sum(m.weight for m in near_set) * HK + cle.predict(far_set, lj).lattice_energy
    assert hybrid.lattice_energy == pytest.approx(expected, rel=1e-9)
