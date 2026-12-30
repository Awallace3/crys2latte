"""Batched interaction models, and switching between two methods by closest contact."""

from collections.abc import Callable, Sequence
from itertools import combinations

import numpy as np
from qcelemental.models import Molecule

from ..core.multimer import Multimer
from .backends.base import Backend, manifest_entry
from .results import Results, Row, multimer_fields

BatchModel = Callable[[list[Molecule]], Sequence[float]]


def _row(multimer: Multimer, energy: float | None, status: str, error: str | None = None) -> Row:
    info = manifest_entry(multimer)
    return Row(
        multimer.id, info["N"], info["multiplicity"], info["weight"], energy, status, error, **multimer_fields(info)
    )


def predict(multimers: list[Multimer], model: BatchModel, *, batch_size: int = 64) -> Results:
    """Evaluate a batched model on multimers from :func:`~crystalatte.generate`

    :param multimers: multimers of one crystal
    :param model: maps a list of molecules, one fragment per monomer and never a ghost atom, to
        one nonadditive energy each, in hartree and in the same order. Wrap a model of total
        energies in :func:`nonadditive`
    :param batch_size: most multimers passed to ``model`` at once
    :returns: one row per multimer; an energy that is not finite makes its row ``failed``
    :raises ValueError: if ``model`` does not return one energy per molecule
    """
    Backend._validate(multimers)
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1; got {batch_size}")
    rows = []
    for start in range(0, len(multimers), batch_size):
        batch = multimers[start : start + batch_size]
        energies = np.asarray(model([m.to_molecule() for m in batch]), dtype=float)
        if energies.shape != (len(batch),):
            raise ValueError(f"model returned shape {energies.shape} for {len(batch)} molecules")
        for m, energy in zip(batch, energies.tolist()):
            if np.isfinite(energy):
                rows.append(_row(m, energy, "complete"))
            else:
                rows.append(_row(m, None, "failed", f"model returned {energy}"))
    return Results(rows)


def nonadditive(total_energy: BatchModel) -> BatchModel:
    """Turn a batched model of total energies into one of nonadditive energies

    Every subset of the monomers is evaluated in isolation at its geometry in the multimer, without
    ghost atoms, and combined by inclusion-exclusion: ``E(AB) - E(A) - E(B)`` for a dimer, seven
    terms for a trimer. This is QCManyBody's ``nocp``.

    :param total_energy: maps a list of molecules to total energies in hartree. It gets all
        ``2^N - 1`` subsets of each multimer in one call
    :returns: a model for :func:`predict`
    """

    def model(molecules: list[Molecule]) -> np.ndarray:
        subsets, parents, signs = [], [], []
        for i, molecule in enumerate(molecules):
            n = len(molecule.fragments)
            for k in range(1, n + 1):
                for keep in combinations(range(n), k):
                    subsets.append(molecule.get_fragment(list(keep), orient=False, group_fragments=False))
                    parents.append(i)
                    signs.append((-1) ** (n - k))
        energies = np.asarray(total_energy(subsets), dtype=float)
        if energies.shape != (len(subsets),):
            raise ValueError(f"model returned shape {energies.shape} for {len(subsets)} molecules")
        return np.bincount(parents, weights=signs * energies, minlength=len(molecules))

    return model


def _is_near(multimer: Multimer, cutoff: float) -> bool:
    if not cutoff >= 0:  # also catches nan
        raise ValueError(f"cutoff must be >= 0 Angstroms; got {cutoff}")
    return multimer.min_separation <= cutoff


def split_by_contact(multimers: list[Multimer], cutoff: float) -> tuple[list[Multimer], list[Multimer]]:
    """Split multimers into ``(near, far)`` by the closest contact between any two monomers

    :param cutoff: largest ``min_separation`` in Angstroms that counts as near, inclusive
    """
    near = [m for m in multimers if _is_near(m, cutoff)]
    far = [m for m in multimers if not _is_near(m, cutoff)]
    return near, far


def combine_by_contact(multimers: list[Multimer], cutoff: float, near: Results, far: Results) -> Results:
    """Take each multimer's energy from ``near`` or ``far``, split as in :func:`split_by_contact`

    Energies are matched by multimer id and may cover more multimers than needed, so one pair of
    results serves every cutoff. Weights come from ``multimers``, never from the stored rows. A
    multimer missing from its own side is ``pending``, even if the other side has it.

    :param multimers: multimers to sum over
    :param cutoff: largest ``min_separation`` in Angstroms taken from ``near``, inclusive
    :param near: results for the close multimers, e.g. from :meth:`Backend.collect`
    :param far: results for the rest, e.g. from :func:`predict`
    :raises ValueError: if ``near`` or ``far`` holds a multimer twice
    """
    Backend._validate(multimers)
    sides = []
    for results in (near, far):
        known = {row.id: row for row in results.rows}
        if len(known) != len(results.rows):
            raise ValueError("results hold the same multimer more than once")
        sides.append(known)
    rows = []
    for m in multimers:
        row = sides[0 if _is_near(m, cutoff) else 1].get(m.id)
        rows.append(_row(m, None, "pending") if row is None else _row(m, row.energy, row.status, row.error))
    return Results(rows)
