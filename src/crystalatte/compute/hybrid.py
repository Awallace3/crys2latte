"""Batched interaction models, and switching between methods by closest contact."""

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


def _levels(multimers: list[Multimer], cutoffs: Sequence[float]) -> list[int]:
    """Index of the method for each multimer, 0 being the closest"""
    bounds = np.asarray(cutoffs, dtype=float)
    if bounds.ndim != 1 or not (bounds >= 0).all() or (bounds[1:] < bounds[:-1]).any():
        raise ValueError(f"cutoffs must be a list of ascending distances >= 0 Angstroms; got {cutoffs}")
    # side="left" puts a contact equal to a cutoff in the closer level
    return np.searchsorted(bounds, [m.min_separation for m in multimers], side="left").tolist()


def split_by_contact(multimers: list[Multimer], cutoffs: Sequence[float]) -> list[list[Multimer]]:
    """Split multimers into one group per method by the closest contact between any two monomers

    :param multimers: multimers to split
    :param cutoffs: ascending distances in Angstroms, one fewer than there are methods. Each is the
        largest ``min_separation`` of its group, inclusive; the last group has no upper limit
    :returns: one group per method from closest to farthest, any of which may be empty
    """
    groups: list[list[Multimer]] = [[] for _ in range(len(cutoffs) + 1)]
    for m, level in zip(multimers, _levels(multimers, cutoffs)):
        groups[level].append(m)
    return groups


def combine_by_contact(multimers: list[Multimer], methods: Sequence[Results], cutoffs: Sequence[float]) -> Results:
    """Take each multimer's energy from one of several methods, split as in :func:`split_by_contact`

    Energies are matched by multimer id and may cover more multimers than needed, so one set of
    results serves every choice of cutoffs. Weights come from ``multimers``, never from the stored
    rows. A multimer missing from its own method is ``pending``, even if another method has it.

    :param multimers: multimers to sum over
    :param methods: results of each method, from closest to farthest, e.g. from
        :meth:`Backend.collect` or :func:`predict`
    :param cutoffs: ascending distances in Angstroms, one fewer than ``methods``
    :raises ValueError: if the numbers of methods and cutoffs do not match, or one method holds a
        multimer twice
    """
    Backend._validate(multimers)
    if len(methods) != len(cutoffs) + 1:
        raise ValueError(f"{len(methods)} methods need {len(methods) - 1} cutoffs; got {len(cutoffs)}")
    known = [{row.id: row for row in results.rows} for results in methods]
    if any(len(rows) != len(results.rows) for rows, results in zip(known, methods)):
        raise ValueError("a method holds the same multimer more than once")
    rows = []
    for m, level in zip(multimers, _levels(multimers, cutoffs)):
        row = known[level].get(m.id)
        rows.append(_row(m, None, "pending") if row is None else _row(m, row.energy, row.status, row.error))
    return Results(rows)
