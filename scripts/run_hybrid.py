"""Two-body lattice energy with three methods, switched by the closest contact between monomers

Needs Psi4, and a QCEngine with the ``qcmlforge`` program for the ML method. Choose methods and
cutoffs that were benchmarked for your kind of crystal; the ones here only show the workflow.
"""

import crystalatte as cle


def main() -> None:
    crystal = next(cle.from_cif("/path/to/ammonia.cif"))
    dimers = cle.generate(crystal, N=2, R=10.0)

    # from closest to farthest, with one fewer cutoff in Angstroms
    methods = [
        cle.ComputeSpec(program="psi4", method="mp2", basis="aug-cc-pvtz"),
        cle.ComputeSpec(program="psi4", method="mp2", basis="aug-cc-pvdz"),
        cle.ComputeSpec(program="qcmlforge", method="ff6-dh", basis="", bsse="nocp", use_defaults=False),
    ]
    cutoffs = [3.0, 6.0]
    backends = [cle.LocalBackend(f"ammonia_run/{name}") for name in ("high", "low", "ml")]

    for spec, group in zip(methods, cle.split_by_contact(dimers, cutoffs)):
        print(f"{spec.program} {spec.method}/{spec.basis}: {len(group)} dimers")

    cle.submit_by_contact(dimers, methods, cutoffs, backends)
    results = cle.collect_by_contact(dimers, cutoffs, backends)
    print(f"two-body lattice energy: {results.lattice_energy:.4f} kJ/mol")


if __name__ == "__main__":
    main()
