"""Reference test for the Q-Chem EOM-CCSD interface (pysurf/spp/qm/qchem.py).

    python reference_test.py record    # run Q-Chem, store results in reference/
    python reference_test.py compare   # run Q-Chem again, store in current/, compare
    python reference_test.py singlets  # singlets via rem_file, checked against
                                       # separate force jobs (in singlets/)

Each run calls the interface the same way the surface-hopping propagator
does (separate energy, gradient and nacs requests) for a small water test
case (6-31G, 3 EOM-CCSD states) at two geometries. Every Q-Chem input and
output is archived in <run>/qchem_runs/ so the parsers can also be checked
offline against real output.
"""
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NSTATES = 3
ATOMIDS = [8, 1, 1]
# geometries in bohr (input_bohr = true)
GEOMETRIES = {
    "eq": np.array([[0.0, 0.0, -0.1294], [0.0, 1.4941, 1.0274], [0.0, -1.4941, 1.0274]]),
    "dist": np.array([[0.0, 0.05, -0.1500], [0.0, 1.5800, 1.0000], [0.0, -1.4200, 1.1000]]),
}
# what the propagator asks for at each step, plus all gradients for coverage
REQUESTS = [
    ("energy", ["energy"], None),
    ("gradient", ["gradient"], list(range(NSTATES))),
    ("nacs", ["nacs"], None),
]
# comparison tolerances (atomic units). The calc_nac=2 job prints each
# gradient as 2e + 1e + nuclear parts with 6 decimals, so the sum can differ
# from a force job's 'Full Analytical Gradient' by rounding (~1e-6).
TOL = {"energy": 1e-7, "gradient": 2e-6, "nacs": 1e-5}


def run(outdir):
    from pysurf.spp import SurfacePointProvider

    outdir = os.path.abspath(outdir)
    if os.path.exists(outdir):
        shutil.rmtree(outdir)
    os.makedirs(os.path.join(outdir, "qchem_runs"))
    shutil.copy(os.path.join(HERE, "spp.inp"), outdir)
    os.chdir(outdir)

    spp = SurfacePointProvider.from_questions(
        ["energy", "gradient", "nacs"], NSTATES, len(ATOMIDS),
        config="spp.inp", atomids=ATOMIDS, check_only=True,
    )
    qc = spp._interface

    # archive every Q-Chem input/output
    tag = {"name": ""}
    counter = {"n": 0}
    for name in ("submit", "submit_save"):
        orig = getattr(qc, name)

        def wrapped(*args, _orig=orig, **kwargs):
            output = _orig(*args, **kwargs)
            counter["n"] += 1
            base = os.path.join("qchem_runs", f"{counter['n']:02d}_{tag['name']}")
            shutil.copy(args[0], base + ".in")
            shutil.copy(output, base + ".out")
            return output

        setattr(qc, name, wrapped)

    results, summary = {}, {}
    for geo, crd in GEOMETRIES.items():
        n0, t0 = counter["n"], time.time()
        for label, props, states in REQUESTS:
            tag["name"] = f"{geo}_{label}"
            kw = {"states": states} if states is not None else {}
            res = spp.request(crd, props, **kw)
            if label == "energy":
                results[f"{geo}/energy"] = np.asarray(res["energy"], dtype=float)
            elif label == "gradient":
                for s in states:
                    results[f"{geo}/gradient/{s}"] = np.asarray(res["gradient"][s], dtype=float)
            else:
                for (i, j), v in res["nacs"].items():
                    results[f"{geo}/nacs/{i}-{j}"] = np.asarray(v, dtype=float)
        summary[geo] = {"qchem_jobs": counter["n"] - n0, "seconds": round(time.time() - t0, 1)}

    np.savez(os.path.join(outdir, "results.npz"), **results)
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return results


def compare(ref, cur):
    ok = True
    for key in sorted(ref):
        kind = key.split("/")[1]
        a = ref[key]
        if key not in cur:
            print(f"MISSING  {key}")
            ok = False
            continue
        b = cur[key]
        if a.shape != b.shape:
            print(f"SHAPE    {key}: {a.shape} vs {b.shape}")
            ok = False
            continue
        diff = np.abs(a - b).max()
        note = ""
        if kind == "nacs":  # phase of the states is arbitrary: allow a global sign flip
            flipped = np.abs(a + b).max()
            if flipped < diff:
                diff, note = flipped, " (sign flipped)"
        good = diff <= TOL[kind]
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'}     {key:20s} max|diff| = {diff:.2e}{note}")
    for key in sorted(set(cur) - set(ref)):
        print(f"EXTRA    {key}")
    return ok


SINGLET_REM = """$rem
method eom-ccsd
basis 6-31g
ee_singlets [3]
cc_symmetry false
sym_ignore true
cc_trans_prop 2
scf_algorithm diis_gdm
scf_convergence 8
cc_convergence 8
eom_davidson_convergence 9
mem_static 4000
mem_total 16000
$end
"""


def check_singlets(outdir):
    """Singlets via a user rem_file; check against separate force jobs."""
    from pysurf.spp import SurfacePointProvider
    from pysurf.spp.qm.qchem import QChemReader

    outdir = os.path.abspath(outdir)
    if os.path.exists(outdir):
        shutil.rmtree(outdir)
    os.makedirs(outdir)
    os.chdir(outdir)
    with open("singlet_rem.txt", "w") as fh:
        fh.write(SINGLET_REM)
    spp_inp = open(os.path.join(HERE, "spp.inp")).read()
    spp_inp = spp_inp.replace("rem_file = none", "rem_file = singlet_rem.txt")
    spp_inp = spp_inp.replace("ee_triplets = 3", "ee_triplets = 0")
    with open("spp.inp", "w") as fh:
        fh.write(spp_inp)

    spp = SurfacePointProvider.from_questions(
        ["energy", "gradient", "nacs"], NSTATES, len(ATOMIDS),
        config="spp.inp", atomids=ATOMIDS, check_only=True,
    )
    qc = spp._interface
    ok = True
    for geo, crd in GEOMETRIES.items():
        n0 = qc.ncall
        ene = spp.request(crd, ["energy"])["energy"]
        grad = spp.request(crd, ["gradient"], states=list(range(NSTATES)))["gradient"]
        nacs = spp.request(crd, ["nacs"])["nacs"]
        shutil.copy("qchem.in", f"{geo}_nac.in")
        shutil.copy("qchem.in.out", f"{geo}_nac.out")
        print(f"\n{geo}: {qc.ncall - n0} Q-Chem job(s); energies {np.round(ene, 8)}")
        print(f"{geo}: NAC pairs {sorted(nacs)}")
        # independent check: one force job per singlet
        for s in range(NSTATES):
            rem = dict(qc._nacjob_rem)
            rem["jobtype"] = "force"
            rem.pop("calc_nac")
            rem["cc_state_to_opt"] = f"[1,{s + 1}]"
            qc._write_input(f"{geo}_force{s}.in", rem.items())
            out = qc.submit(f"{geo}_force{s}.in")
            ref_g = np.array(QChemReader(out, ["EOMGradient"], {"natoms": len(ATOMIDS)})["EOMGradient"])
            ref_e = QChemReader(out, ["EOMEE"])["EOMEE"]
            ref_e = [e[0] for e in ref_e] if isinstance(ref_e, list) else [ref_e]
            de = abs(ref_e[s] - ene[s])
            dg = np.abs(ref_g - grad[s]).max()
            good = de <= TOL["energy"] and dg <= TOL["gradient"]
            ok &= good
            print(f"{'ok  ' if good else 'FAIL'}  {geo} singlet {s + 1}: "
                  f"|dE| = {de:.1e}  max|dgrad| = {dg:.1e}  (vs force job)")
    print("\nSINGLETS CONSISTENT" if ok else "\nSINGLET CHECK FAILED")
    return ok


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "singlets":
        sys.exit(0 if check_singlets(os.path.join(HERE, "singlets")) else 1)
    if mode == "record":
        run(os.path.join(HERE, "reference"))
    elif mode == "compare":
        cur = run(os.path.join(HERE, "current"))
        ref = dict(np.load(os.path.join(HERE, "reference", "results.npz")))
        with open(os.path.join(HERE, "reference", "summary.json")) as fh:
            print("reference:", json.load(fh))
        ok = compare(ref, cur)
        print("\nALL RESULTS REPRODUCED" if ok else "\nDIFFERENCES FOUND")
        sys.exit(0 if ok else 1)
    else:
        sys.exit(__doc__)
