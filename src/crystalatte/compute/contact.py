"""Switch between methods by closest contact, so each multimer is computed at one level only."""

from collections.abc import Sequence

import numpy as np

from ..core.multimer import Multimer
from .backends.base import Backend, manifest_entry
from .results import Results, Row, assemble, multimer_fields
from .spec import ComputeSpec


def _levels(multimers: list[Multimer], cutoffs: Sequence[float]) -> list[int]:
    """Index of the method for each multimer, 0 being the closest"""
    bounds = np.asarray(cutoffs, dtype=float)
    if bounds.ndim != 1 or not (bounds >= 0).all() or (bounds[1:] < bounds[:-1]).any():
        raise ValueError(f"cutoffs must be a list of ascending distances >= 0 Angstroms; got {cutoffs}")
    # Count every boundary with min_separation >= cutoff, including exact ties.
    return np.searchsorted(bounds, [m.min_separation for m in multimers], side="right").tolist()


def _check_cutoffs(methods: Sequence, cutoffs: Sequence[float]) -> None:
    if len(methods) != len(cutoffs) + 1:
        raise ValueError(f"{len(methods)} methods need {len(methods) - 1} cutoffs; got {len(cutoffs)}")


def split_by_contact(multimers: list[Multimer], cutoffs: Sequence[float]) -> list[list[Multimer]]:
    """Split multimers into one group per method by the closest contact between any two monomers

    :param multimers: multimers to split
    :param cutoffs: ascending distances in Angstroms, one fewer than there are methods.
        Switch to the next method when ``min_separation >= cutoff``. For cutoffs ``[a, b]``
        the groups are ``d < a``, ``a <= d < b`` and ``d >= b``.
    :returns: one group per method from closest to farthest, any of which may be empty
    """
    groups: list[list[Multimer]] = [[] for _ in range(len(cutoffs) + 1)]
    for m, level in zip(multimers, _levels(multimers, cutoffs)):
        groups[level].append(m)
    return groups


def combine_by_contact(multimers: list[Multimer], results: Sequence[Results], cutoffs: Sequence[float]) -> Results:
    """Take each multimer's energy from one of several methods, split as in :func:`split_by_contact`

    Energies are matched by multimer id and may cover more multimers than needed, so one set of
    results serves every choice of cutoffs. Weights come from ``multimers``, never from the stored
    rows. A multimer missing from its own method is ``pending``, even if another method has it.

    :param multimers: multimers to sum over
    :param results: results of each method, from closest to farthest
    :param cutoffs: ascending distances in Angstroms, one fewer than ``results``
    :raises ValueError: if method counts do not match, a method holds a multimer twice, or a
        selected row has the wrong body order or reports completion without a finite energy
    """
    Backend._validate(multimers)
    _check_cutoffs(results, cutoffs)
    known = [{row.id: row for row in r.rows} for r in results]
    if any(len(rows) != len(r.rows) for rows, r in zip(known, results)):
        raise ValueError("a method holds the same multimer more than once")
    rows = []
    for m, level in zip(multimers, _levels(multimers, cutoffs)):
        row = known[level].get(m.id)
        info = manifest_entry(m)
        if row is not None and row.N != info["N"]:
            raise ValueError(f"wrong body order for {m.id}: got {row.N}, expected {info['N']}")
        if row is not None and row.status == "complete" and (row.energy is None or not np.isfinite(row.energy)):
            raise ValueError(f"complete result for {m.id} needs a finite energy")
        rows.append(
            Row(
                m.id,
                info["N"],
                info["multiplicity"],
                info["weight"],
                row.energy if row else None,
                row.status if row else "pending",
                row.error if row else None,
                **multimer_fields(info),
            )
        )
    return Results(rows)


def submit_by_contact(
    multimers: list[Multimer], methods: Sequence[ComputeSpec], cutoffs: Sequence[float], backends: Sequence[Backend]
) -> None:
    """Submit each multimer to one of several methods only, split as in :func:`split_by_contact`

    :param multimers: multimers returned by :func:`~crystalatte.generate`
    :param methods: one :class:`ComputeSpec` per method, from closest to farthest
    :param cutoffs: ascending distances in Angstroms, one fewer than ``methods``
    :param backends: one backend per method, each with its own workdir or name. They may be of
        different kinds, and one with no multimers is left untouched
    """
    Backend._validate(multimers)
    if len(backends) != len(methods):
        raise ValueError(f"{len(methods)} methods need as many backends; got {len(backends)}")
    _check_cutoffs(methods, cutoffs)
    for backend, spec, group in zip(backends, methods, split_by_contact(multimers, cutoffs)):
        if group:
            backend.submit(group, spec)


def collect_by_contact(
    multimers: list[Multimer], cutoffs: Sequence[float], backends: Sequence[Backend], *, partial: bool = False
) -> Results:
    """Collect what :func:`submit_by_contact` submitted, for the same multimers, cutoffs and backends

    :param partial: return incomplete results instead of raising, as in :meth:`Backend.collect`
    :raises IncompleteResultsError: if any multimer is missing or failed and ``partial`` is false
    """
    _check_cutoffs(backends, cutoffs)
    groups = split_by_contact(multimers, cutoffs)
    results = [b.collect(partial=True) if group else Results([]) for b, group in zip(backends, groups)]
    return assemble(combine_by_contact(multimers, results, cutoffs).rows, partial=partial)
