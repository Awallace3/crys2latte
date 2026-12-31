"""Switch methods independently for ammonia dimers and trimers.

Install the local extra, Psi4 and dftd4. Run ``python scripts/run_multi_cutoff.py`` from a checkout.
The small radii illustrate routing, not a converged lattice energy. The CBS jobs can be costly.
"""

from pathlib import Path

import crystalatte as cle


def main() -> cle.Results | None:
    # 1. Edit the calculation here. Set preview=True to count jobs without a QC program.
    cif = Path(__file__).resolve().parents[1] / "tests/x23/ammonia/ammonia.cif"
    workdir = Path("ammonia_cbs_run")
    preview = False
    ncores, memory_gib = 4, 8
    radius_2b, radius_3b = 6.0, 3.5  # Å: every monomer pair must be within the radius
    # Switch to the next method when d >= cutoff, where d is the shortest contact in Å.
    cutoffs_2b = [3.0, 5.0]  # d < 3.0: CBS; 3.0 <= d < 5.0: ωB97M-V; d >= 5.0: HF-D4
    cutoffs_3b = [2.5]       # d < 2.5: CBS; d >= 2.5: ωB97M-V

    # MP2/CBS plus [FNO-CCSD(T) - MP2]/aug-cc-pVDZ. Psi4 reads both bases from the method.
    high = cle.ComputeSpec(
        program="psi4",
        method="mp2/aug-cc-pv[tq]z + d:fno-ccsd(t)/aug-cc-pvdz",
        basis="",
        bsse="cp",
        keywords={"r_convergence": 10},
    )
    medium = cle.ComputeSpec(program="psi4", method="wb97m-v", basis="def2-tzvpd", bsse="cp")
    low = cle.ComputeSpec(program="psi4", method="hf-d4", basis="aug-cc-pvdz", bsse="cp")
    methods_2b = [high, medium, low]
    methods_3b = [high, medium]

    # 2. Generate once per order, then inspect the cost before submitting anything.
    crystal = next(cle.from_cif(str(cif)))
    dimers = cle.generate(crystal, N=2, R=radius_2b, verbose=0)
    trimers = cle.generate(crystal, N=3, R=radius_3b, verbose=0)
    for order, clusters, methods, cutoffs in (
        (2, dimers, methods_2b, cutoffs_2b),
        (3, trimers, methods_3b, cutoffs_3b),
    ):
        groups = cle.split_by_contact(clusters, cutoffs)
        for spec, group in zip(methods, groups, strict=True):
            model = f"{spec.method}/{spec.basis}" if spec.basis else spec.method
            print(f"{order}B: {len(group)} unique multimers using {spec.program} {model}")
    if preview:
        return

    # 3. One checkpoint directory per method. Reuse it when changing only the cutoffs.
    resources = {"ncores": ncores, "ncores_per_task": ncores, "memory_per_task": memory_gib}
    backends_2b = [cle.LocalBackend(workdir / f"2b-{i}", **resources) for i in range(len(methods_2b))]
    backends_3b = [cle.LocalBackend(workdir / f"3b-{i}", **resources) for i in range(len(methods_3b))]
    cle.submit_by_contact(dimers, methods_2b, cutoffs_2b, backends_2b)
    cle.submit_by_contact(trimers, methods_3b, cutoffs_3b, backends_3b)

    # 4. Each row is a nonadditive energy. Results applies the crystal weights once.
    two = cle.collect_by_contact(dimers, cutoffs_2b, backends_2b)
    three = cle.collect_by_contact(trimers, cutoffs_3b, backends_3b)
    results = cle.Results(two.rows + three.rows)
    for order, energy in results.by_order.items():
        print(f"{order}B: {energy:.4f} kJ/mol")
    print(f"2B + 3B: {results.lattice_energy:.4f} kJ/mol per formula unit")
    return results


if __name__ == "__main__":
    results = main()  # python -i scripts/run_multi_cutoff.py: inspect results.table
