"""Two-body lattice energy with Psi4 for close dimers and a batched MLIP for the rest

The adapters below wrap FF6-DH from QCMLForge, which is not a CrystaLattE dependency: they need a
build with ``apnet_pt.ff6_dh``. Any other model works the same way, as a function from a list of
molecules to a list of energies in hartree. Run from the repository root, e.g.::

    python scripts/run_hybrid.py tests/x23/ammonia/ammonia.cif -R 10 --cutoff 4 --protocol direct
"""

import argparse

import numpy as np
import qcelemental as qcel

import crystalatte as cle


def pack_molecules(molecules, counts, charges):
    from apnet_pt.ff6_dh import pack

    return pack(
        np.concatenate([m.atomic_numbers for m in molecules]),
        np.concatenate([m.geometry for m in molecules]) * qcel.constants.bohr2angstroms,
        counts,
        charges,
    )


def direct(net):
    """Interaction energies of dimers, from one evaluation each"""

    def model(molecules):
        counts = [[len(f) for f in m.fragments] for m in molecules]
        batch = pack_molecules(molecules, counts, [m.fragment_charges for m in molecules])
        return net.direct(batch).double().sum(-1).numpy() / qcel.constants.hartree2kcalmol

    return model


def total(net):
    """Total energies of whole molecules, relative to per-element constants that cancel on subtraction"""

    def model(molecules):
        batch = pack_molecules(molecules, [len(m.symbols) for m in molecules], [m.molecular_charge for m in molecules])
        return net(batch).double().numpy() / qcel.constants.hartree2ev

    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cif", help="path to the CIF file")
    parser.add_argument("-R", type=float, default=10.0, help="generation cutoff in Angstroms (default 10)")
    parser.add_argument("--cutoff", type=float, default=4.0, help="largest contact run with Psi4 (default 4)")
    parser.add_argument("--protocol", choices=("direct", "total"), default="direct")
    parser.add_argument("--weights", help="directory with the FF6-DH weights (default: download)")
    parser.add_argument("--workdir", default="hybrid_run", help="LocalBackend workdir")
    args = parser.parse_args()

    import torch
    from apnet_pt.ff6_dh import FF6DH

    net = FF6DH.from_pretrained(args.weights)
    model = direct(net) if args.protocol == "direct" else cle.nonadditive(total(net))

    dimers = cle.generate(next(cle.from_cif(args.cif)), N=2, R=args.R)
    near, far = cle.split_by_contact(dimers, args.cutoff)

    qm = cle.Results([])
    if near:
        backend = cle.LocalBackend(args.workdir)
        backend.submit(near, cle.ComputeSpec(program="psi4", method="mp2", basis="aug-cc-pvdz", bsse="cp"))
        qm = backend.collect()
    ml = cle.Results([])
    if far:
        with torch.no_grad():
            ml = cle.predict(far, model)

    results = cle.combine_by_contact(dimers, args.cutoff, near=qm, far=ml)
    print(f"{len(near)} dimers with Psi4, {len(far)} with FF6-DH")
    print(f"two-body lattice energy: {results.lattice_energy:.4f} kJ/mol")


if __name__ == "__main__":
    main()
