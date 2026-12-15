"""Offline tests of how the Q-Chem $rem is built for ADC / EOM-CCSD (no Q-Chem run).

$rem = defaults from spp.inp  <-  user's rem_file  <-  keys PySurf must set

    python test_rem_layering.py      (or pytest)
"""
import os
import shutil
import tempfile

import numpy as np
import pytest

from test_adc_offline import SPP_INP, OUT, NATOMS, ATOMIDS

USER_FILE = """\
! my changes to the defaults
$rem
   basis                 aug-cc-pvdz   ! bigger basis
   adc_davidson_maxiter  200
   EE_SINGLETS           3
$end

$solvent
   SolventName water
$end
"""


def written_input(rem_file_text=None, spp_changes=(), nstates=2):
    """Run one (fake) step; return the Q-Chem input PySurf wrote."""
    from pysurf.spp import SurfacePointProvider

    cwd, tmp = os.getcwd(), tempfile.mkdtemp()
    os.environ.setdefault("QCSCRATCH", tmp)
    try:
        os.chdir(tmp)
        spp_inp = SPP_INP
        if rem_file_text is not None:
            with open("my_rem.txt", "w") as fh:
                fh.write(rem_file_text)
            spp_inp = spp_inp.replace("rem_file = none", "rem_file = my_rem.txt")
        for old, new in spp_changes:
            assert old in spp_inp, old
            spp_inp = spp_inp.replace(old, new)
        with open("spp.inp", "w") as fh:
            fh.write(spp_inp)
        spp = SurfacePointProvider.from_questions(
            ["energy", "gradient", "nacs"], nstates, NATOMS,
            config="spp.inp", atomids=ATOMIDS, check_only=True,
        )
        calls = []

        def fake_submit(filename):
            calls.append(open(filename).read())
            shutil.copy(OUT, filename + ".out")
            return filename + ".out"

        spp._interface.submit = fake_submit
        spp.request(np.zeros((NATOMS, 3)), ["energy"])
        return calls[0]
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp)


def rem_of(text):
    block = text.lower().split("$rem")[1].split("$end")[0]
    pairs = (line.split(None, 1) for line in block.strip().splitlines())
    return {key: value.strip() for key, value in pairs}


def test_read_qchem_file(tmp_path):
    from pysurf.spp.qm.qchem import read_qchem_file

    f = tmp_path / "rem.txt"
    f.write_text(USER_FILE)
    rem, sections = read_qchem_file(f)
    assert rem == {"basis": "aug-cc-pvdz", "adc_davidson_maxiter": "200", "ee_singlets": "3"}
    assert sections == ["$solvent\n   SolventName water\n$end"]
    # old style: plain keyword lines, no $rem block
    f.write_text("method adc(2)\nee_singlets = 4  # four roots\n")
    assert read_qchem_file(f) == ({"method": "adc(2)", "ee_singlets": "4"}, [])


def test_read_qchem_file_errors(tmp_path):
    from pysurf.spp.qm.qchem import read_qchem_file

    f = tmp_path / "rem.txt"
    f.write_text("$molecule\n0 1\nH 0 0 0\n$end\n")
    with pytest.raises(SystemExit, match="written by PySurf"):
        read_qchem_file(f)
    f.write_text("$basis\nH 0\n")
    with pytest.raises(SystemExit, match="no \\$end"):
        read_qchem_file(f)


def test_defaults_only():
    rem = rem_of(written_input())
    assert rem["method"] == "adc(2)" and rem["basis"] == "cc-pvdz"
    assert rem["mem_static"] == "2000" and rem["ee_singlets"] == "3"
    # left out: they do not change the ADC job
    assert not {"set_iter", "scf_convergence", "purecart"} & set(rem)
    assert "spin_flip" not in rem  # PySurf's spin-flip TDDFT switch, left out


def test_user_file_overrides_and_extends_defaults():
    text = written_input(USER_FILE)
    rem = rem_of(text)
    assert rem["basis"] == "aug-cc-pvdz"            # overridden
    assert rem["adc_davidson_maxiter"] == "200"     # added
    assert rem["mem_static"] == "2000"              # default kept
    assert rem["mem_total"] == "50000"              # default kept
    assert rem["method"] == "adc(2)"                # default kept
    for key, value in [("calc_nac", "2"), ("jobtype", "sp"), ("n_frozen_core", "0"),
                       ("adc_prop_es2es", "true"), ("input_bohr", "true")]:
        assert rem[key] == value, key               # set by PySurf
    assert "$solvent\n   SolventName water\n$end" in text
    assert text.index("$solvent") > text.index("$rem")


def test_user_file_wins_over_spp_inp_states():
    # spp.inp asks for 5 roots, the user file for 3: the file wins
    rem = rem_of(written_input(USER_FILE, [("ee_singlets = 3", "ee_singlets = 5")]))
    assert rem["ee_singlets"] == "3"


def test_reserved_key_in_user_file():
    with pytest.raises(SystemExit, match="calc_nac in my_rem.txt is set by PySurf"):
        written_input("$rem\ncalc_nac 1\n$end\n")


def test_adc_frozen_core_rejected_with_source():
    with pytest.raises(SystemExit, match="n_frozen_core must be 0.*my_rem.txt"):
        written_input("$rem\nn_frozen_core fc\n$end\n")


def test_singlets_and_triplets_message_names_sources():
    with pytest.raises(SystemExit, match="ee_singlets = 3 \\(from spp.inp/default\\).*"
                                         "ee_triplets = 2 \\(from my_rem.txt\\)"):
        written_input("$rem\nee_triplets 2\n$end\n")


def test_too_few_roots():
    with pytest.raises(SystemExit, match="must be at least the number of states"):
        written_input("$rem\nee_singlets 1\n$end\n")


MINIMAL_SPP_INP = """
mode = ab-initio

[mode(ab-initio)]
software = QChem

[mode(ab-initio)::software(QChem)]
method = adc

[mode(ab-initio)::software(QChem)::method(adc)]
ee_singlets = 3
"""


def test_minimal_spp_inp_needs_no_questions(tmp_path, monkeypatch):
    """Settings missing from spp.inp take their defaults (as in a batch job,
    where nothing can be asked)."""
    from pysurf.spp import SurfacePointProvider

    def no_questions(*args):
        raise AssertionError("PySurf asked a question")

    monkeypatch.setattr("builtins.input", no_questions)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QCSCRATCH", str(tmp_path))
    (tmp_path / "spp.inp").write_text(MINIMAL_SPP_INP)
    spp = SurfacePointProvider.from_questions(
        ["energy", "gradient", "nacs"], 2, NATOMS, atomids=ATOMIDS, config="spp.inp"
    )
    rem = spp._interface._nacjob_rem
    assert rem["method"] == "adc(2)" and rem["ee_singlets"] == "3"


def build_from(spp_text, tmp_path, monkeypatch, nstates=2):
    from pysurf.spp import SurfacePointProvider

    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("PySurf asked a question"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QCSCRATCH", str(tmp_path))
    (tmp_path / "spp.inp").write_text(spp_text)
    return SurfacePointProvider.from_questions(
        ["energy", "gradient", "nacs"], nstates, NATOMS, atomids=ATOMIDS, config="spp.inp"
    )._interface


@pytest.mark.parametrize("variant", ["adc(2)", "adc(2)-x", "adc(3)"])
def test_method_given_directly(variant, tmp_path, monkeypatch):
    """method = adc(3) in one line, no second 'method' needed."""
    text = f"""
mode = ab-initio
[mode(ab-initio)]
software = QChem
[mode(ab-initio)::software(QChem)]
method = {variant}
[mode(ab-initio)::software(QChem)::method({variant})]
ee_singlets = 3
"""
    qc = build_from(text, tmp_path, monkeypatch)
    assert qc._nacjob_rem["method"] == variant
    assert qc._nacjob_rem["adc_davidson_maxiter"] == 150   # ADC defaults apply


def test_older_two_line_adc_method_still_works(tmp_path, monkeypatch):
    text = MINIMAL_SPP_INP.replace("ee_singlets = 3", "method = adc(3)\nee_singlets = 3")
    qc = build_from(text, tmp_path, monkeypatch)
    assert qc._nacjob_rem["method"] == "adc(3)"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
