"""Offline test of the Q-Chem ADC calc_nac=2 interface (no Q-Chem run).

Uses adc_nac_excerpt.out: 3 ADC(2) singlets of butadiene, cut after the
1-2 NAC block. With nstates = 2 the third root is a buffer state.

    python test_adc_offline.py      (or pytest)
"""
import os
import shutil
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "adc_nac_excerpt.out")
NATOMS = 10
ATOMIDS = [6, 6, 6, 6, 1, 1, 1, 1, 1, 1]

SPP_INP = """
logging = info
mode = ab-initio
use_db = no

[mode(ab-initio)]
software = QChem

[mode(ab-initio)::software(QChem)]
exe = qchem
nthreads = 8
chg = 0
mult = 1
method = adc
basis = cc-pVDZ
input_bohr = True
set_iter = 150
mem_static = 2000
mem_total = 50000
sym_ignore = True
symmetry = False
couplings = nacs
rem_file = none
spin_flip = false

[mode(ab-initio)::software(QChem)::method(adc)]
method = adc(2)
ee_singlets = 3
ee_triplets = 0
scf_convergence = 8

[mode(ab-initio)::software(QChem)::spin_flip(false)]
spin_flip = False

[use_db(no)]
"""


def test_parser():
    from pysurf.spp.qm.qchem import parse_adc_nac_output

    res = parse_adc_nac_output(OUT, NATOMS)
    assert res["states"] == [("singlets", 1), ("singlets", 2), ("singlets", 3)]
    assert np.allclose(res["energy"], [-155.1949996822, -155.1920665469, -155.1623689169])
    g1 = res["gradient"][("singlets", 1)]
    g2 = res["gradient"][("singlets", 2)]
    assert g1.shape == (NATOMS, 3) and g2.shape == (NATOMS, 3)
    assert np.isclose(g1[0, 0], -0.06866710) and np.isclose(g2[9, 2], -0.00146722)
    assert ("singlets", 3) not in res["gradient"]  # excerpt stops before pair 1-3
    d = res["nacs"][(("singlets", 1), ("singlets", 2))]
    assert np.isclose(d[0, 0], -2.52664005) and np.isclose(d[9, 2], -0.58734352)
    assert np.isclose(np.linalg.norm(d), 14.18235099, atol=1e-6)
    assert len(res["nacs"]) == 1


def test_interface():
    from pysurf.spp import SurfacePointProvider

    cwd = os.getcwd()
    tmp = tempfile.mkdtemp()
    os.environ.setdefault("QCSCRATCH", tmp)
    try:
        os.chdir(tmp)
        with open("spp.inp", "w") as fh:
            fh.write(SPP_INP)
        spp = SurfacePointProvider.from_questions(
            ["energy", "gradient", "nacs"], 2, NATOMS,
            config="spp.inp", atomids=ATOMIDS, check_only=True,
        )
        qc = spp._interface
        calls = []

        def fake_submit(filename):
            calls.append(open(filename).read())
            shutil.copy(OUT, filename + ".out")
            return filename + ".out"

        qc.submit = fake_submit
        crd = np.zeros((NATOMS, 3))
        crd[:, 0] = np.arange(NATOMS)
        ene = spp.request(crd, ["energy"])["energy"]
        grad = spp.request(crd, ["gradient"], states=[0, 1])["gradient"]
        nacs = spp.request(crd, ["nacs"])["nacs"]

        assert len(calls) == 1, "one Q-Chem job per geometry"
        rem = calls[0].lower()
        for line in ("method adc(2)", "ee_singlets 3", "n_frozen_core 0",
                     "adc_prop_es2es true", "calc_nac 2", "jobtype sp"):
            assert line in " ".join(rem.split()), line
        assert np.allclose(ene, [-155.1949996822, -155.1920665469])
        assert np.isclose(grad[1][9, 2], -0.00146722)
        assert sorted(nacs) == [(0, 1), (1, 0)]
        assert np.allclose(nacs[(1, 0)], -nacs[(0, 1)])
        print(calls[0])
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp)


if __name__ == "__main__":
    test_parser()
    test_interface()
    print("ADC OFFLINE TESTS PASSED")
