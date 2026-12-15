"""Offline tests of the one-file Q-Chem input (no Q-Chem run)."""
import re

import pytest

from pysurf import qchem_input as qi

MOLDEN = """\
[Molden Format]
[Atoms] (Angs)
  O      1    8      0.00000000      0.00000000      0.12402042
  H      2    1      0.00000000      0.76320237     -0.47256021
  H      3    1      0.00000000     -0.76320237     -0.47256021
[FREQ]
   1735.53374080
   3774.99171582
   3916.32517819
[FR-COORD]
  O      0.00000000      0.00000000      0.23436462
  H      0.00000000      1.44224346     -0.89300937
  H      0.00000000     -1.44224346     -0.89300937
[FR-NORM-COORD]
vibration 1
     0.00000000      0.00000000     -0.07078553
     0.00000000      0.42659253      0.56170590
    -0.00000000     -0.42659253      0.56170590
vibration 2
     0.00000000     -0.00000000      0.04976498
     0.00000000      0.58550390     -0.39490114
    -0.00000000     -0.58550390     -0.39490114
vibration 3
     0.00000000     -0.07003284     -0.00000000
     0.00000000      0.55573307     -0.43440586
     0.00000000      0.55573307      0.43440586
"""


@pytest.fixture(autouse=True)
def no_questions(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("PySurf asked a question"))


def write(tmp_path, *changes, method="adc(2)"):
    text = qi.template(method, full=True)
    for old, new in changes:
        text, n = re.subn(old, new, text, count=1, flags=re.M)
        assert n, old
    path = tmp_path / "run.in"
    path.write_text(text)
    return path


@pytest.mark.parametrize("method", qi.METHODS)
def test_template_is_valid(method, tmp_path):
    run = qi.RunInput(write(tmp_path, method=method))
    rem, source, text = run.qchem_job()
    assert rem["method"] == method and rem["calc_nac"] == 2 and "purecart" not in rem
    assert str(rem["ee_singlets"]) == ("4" if method == "adc(2)" else "[4]")
    assert source["basis"] == "your $rem" and source["calc_nac"] == "set by PySurf"
    assert run.states == ["S1", "S2", "S3"] and run.initial_index == 2
    assert run.n_steps == 240 and "calc_nac 2" in text
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.in"]  # nothing left behind


def test_triplets(tmp_path):
    run = qi.RunInput(write(
        tmp_path, ("^ee_singlets +4", "ee_singlets 0"), ("^ee_triplets +0", "ee_triplets 3"),
        ("S1 S2 S3", "T1 T2"), ("^initial_state +S3", "initial_state T2")))
    rem, _, _ = run.qchem_job()
    assert str(rem["ee_triplets"]) == "3" and "ee_singlets" not in rem
    assert run.initial_index == 1


@pytest.mark.parametrize("old, new, message", [
    (r"^method +adc\(2\)", "method adc(3)", "switched off"),
    (r"^method +adc\(2\)", "method adc(2)-x", "switched off"),
    (r"^method +adc\(2\)", "method cis", "unknown method"),
    ("^ee_triplets +0", "ee_triplets 2", "set one of them to 0"),
    ("^ee_singlets +4", "ee_singlets 0", "number of states"),
    ("^ee_singlets +4", "ee_singlets 2", "3 active states"),
    ("S1 S2 S3", "S0 S1 S2", "S0 cannot be"),
    ("S1 S2 S3", "S1 S3", "lowest states in order"),
    ("S1 S2 S3", "T1 T2 T3", "lowest states in order"),
    ("^initial_state +S3", "initial_state S4", "not one of the active states"),
    (r"^\$dynamics", "$dynamic", "unknown section"),
    ("^dt_fs", "dt", "unknown keyword 'dt'"),
    ("^time_fs +120", "time_fs long", "not a number"),
    ("^ee_triplets +0", "mem_total 64000\nee_triplets 0", "must be below mem"),
    ("^0 1$", "0 3", "multiplicity must be 1"),
    ("^modes +run", "modes nothing.molden", "does not exist"),
])
def test_mistakes(old, new, message, tmp_path):
    with pytest.raises(SystemExit, match=re.escape(message)):
        qi.RunInput(write(tmp_path, (old, new)))


@pytest.mark.parametrize("line, message", [
    ("calc_nac 1", "set by PySurf"),
    ("n_frozen_core fc", "n_frozen_core must be 0"),
    ("purecart 2222", "purecart must be 1111"),
])
def test_rem_rejected_by_interface(line, message, tmp_path):
    run = qi.RunInput(write(tmp_path, (r"^ee_triplets", line + "\nee_triplets")))
    with pytest.raises(SystemExit, match=message):
        run.qchem_job()


def test_extra_section_reaches_qchem(tmp_path):
    section = "$basis\nH 0\nsto-3g\n****\nO 0\nsto-3g\n****\n$end"
    path = write(tmp_path, (r"(^method +adc.*\n)basis +cc-pvdz", r"\1basis gen"))
    path.write_text(path.read_text() + section + "\n")
    run = qi.RunInput(path)
    rem, _, text = run.qchem_job()
    assert rem["basis"] == "gen" and text.count(section) == 1
    assert "$basis" not in run.freq_input()  # $rem_freq uses cc-pvdz


def test_setup_with_frequency_job(tmp_path):
    _, folder = qi.setup(write(tmp_path))
    assert folder == tmp_path / "run_run"
    freq = (folder / "freq" / "freq.in").read_text()
    assert freq.index("jobtype opt") < freq.index("@@@") < freq.index("jobtype freq")
    assert "qchem -nt 16 freq.in freq.out" in (folder / "1_prepare.sh").read_text()
    assert "--array=0-99%10" in (folder / "2_run.sh").read_text()
    with pytest.raises(SystemExit, match="exists already"):
        qi.setup(tmp_path / "run.in")


@pytest.mark.parametrize("options", [
    (), (("^substeps +0", "substeps 25"), ("^rescale_velocity +nacs", "rescale_velocity momentum"))
])
def test_setup_and_prepare_from_molden(options, tmp_path, monkeypatch):
    """The whole way to the trajectory folders, read back by the dynamics code."""
    from pysurf.fssh import State

    (tmp_path / "w.molden").write_text(MOLDEN)
    path = write(tmp_path, ("^modes +run", "modes w.molden"), ("^n_trajectories +100", "n_trajectories 3"),
                 ("^! seed", "seed"), *options)
    _, folder = qi.setup(path)
    monkeypatch.chdir(folder)
    qi.prepare("input.in")
    trajs = sorted((folder / "prop").iterdir())
    assert len(trajs) == 3
    monkeypatch.chdir(trajs[1])
    state = State.from_questions(config="prop.inp")
    assert state.nstates == 3 and state.instate == 2 and list(state.ncoeff) == [0, 0, 1]
    assert state.dt * state.mdsteps == pytest.approx(120 * 41.341374575751)
    assert state.substeps is bool(options) and state.crd.shape == (3, 3)
    assert state.rescale_vel == ("momentum" if options else "nacs")
    with pytest.raises(SystemExit, match="exists already"):
        monkeypatch.chdir(folder)
        qi.prepare("input.in")


def test_prepare_stops_at_imaginary_mode(tmp_path):
    f = tmp_path / "w.molden"
    f.write_text(MOLDEN.replace("1735.5", "-1735.5"))
    with pytest.raises(SystemExit, match="imaginary"):
        qi.check_modes(f, ["O", "H", "H"])


def test_spherical_d_functions_for_pople_basis(tmp_path):
    path = write(tmp_path, (r"(^method +adc.*\n)basis +cc-pvdz", r"\1basis 6-31g*\nset_iter 300"))
    rem, _, _ = qi.RunInput(path).qchem_job()
    assert rem["purecart"] == 1111 and rem["set_iter"] == "300"


def test_short_and_full_template_give_the_same_run(tmp_path):
    files = []
    for name, full in (("a", False), ("b", True)):
        (tmp_path / name).mkdir()
        path = tmp_path / name / "run.in"
        path.write_text(qi.template(full=full))
        run, folder = qi.setup(path, tmp_path / name / "out")
        assert run.states == ["S1", "S2", "S3"] and run.n_buffer == 1
        files.append({
            f: (folder / f).read_text().replace(str(folder), "")
            for f in ("prop.inp", "spp.inp", "sampling.inp", "1_prepare.sh", "2_run.sh",
                      "freq/freq.in", "example_step.in", "summary.txt")
        })
    assert files[0] == files[1]


@pytest.mark.parametrize("roots, active", [(2, 2), (3, 2), (6, 5)])
def test_default_active_states(roots, active, tmp_path):
    path = tmp_path / "run.in"
    path.write_text(re.sub("ee_singlets +4", f"ee_singlets {roots}", qi.template())
                    .replace("S3 ", "S1 "))
    assert len(qi.RunInput(path).states) == active


def lvc_setup(tmp_path, *changes, method="adc(2)"):
    (tmp_path / "w.molden").write_text(MOLDEN)
    return qi.setup(write(
        tmp_path, ("^model +direct", "model lvc"), ("^modes +run", "modes w.molden"),
        ("^n_trajectories +100", "n_trajectories 5"), *changes, method=method))


@pytest.mark.parametrize("method", qi.METHODS)
def test_lvc_recovers_a_known_model(method, tmp_path, monkeypatch):
    """Cartesian data made from an LVC model must give the same model back, and
    the trajectories must be readable by the dynamics code."""
    import netCDF4
    import numpy as np

    from pysurf import qchem_lvc as lvc
    from pysurf.fssh import State

    run, folder = lvc_setup(tmp_path, method=method)
    monkeypatch.chdir(folder)
    modes = lvc.NormalModes("molden.in")
    rng = np.random.default_rng(3)
    w0 = np.diag([0.20, 0.22, 0.25])
    kappa = rng.normal(0, 0.004, (3, 3, 3))
    kappa = kappa + kappa.transpose(1, 0, 2)
    cart = lambda k: np.einsum("...k,kax->...ax", k, modes.dq_dx)  # noqa: E731
    energy = np.diag(w0)
    gap = energy[None, :] - energy[:, None] + np.eye(3)
    ground = rng.normal(0, 0.001, (3, 3)) + 0.01  # with a translation part
    nacs = cart(kappa) / gap[:, :, None, None]
    (folder / "lvc_point").mkdir()
    np.savez("lvc_point/point.npz", crd=modes.crd, energy=energy - 76.0, ground_energy=-76.0,
             gradient=cart(kappa[range(3), range(3)]) + ground, ground_gradient=ground,
             nacs=nacs)
    qi.prepare("input.in")
    model = lvc.load_model()
    assert np.allclose(model.W, w0) and np.allclose(model.kappa, kappa, atol=1e-7)
    with netCDF4.Dataset("sampling_xyz.db") as a, netCDF4.Dataset("sampling.db") as b:
        mass = modes.mass[None, :, None]
        e_x = 0.5 * (mass * a["veloc"][:] ** 2).sum(axis=(1, 2))
        e_q = 0.5 * (b["veloc"][:] ** 2 / modes.freq).sum(axis=1)
        assert np.allclose(e_x, e_q, rtol=1e-4)
    for traj in (folder / "prop").iterdir():
        monkeypatch.chdir(traj)
        state = State.from_questions(config="prop.inp")
        assert state.model and state.crd.shape == (3,)
        _, vectors = np.linalg.eigh(model._diab_Hel(state.crd))
        assert state.instate == np.argmax(vectors[2] ** 2) == np.argmax(state.ncoeff)


def test_lvc_frequencies_use_the_same_basis(tmp_path):
    with pytest.raises(SystemExit, match="must be the one in \\$rem"):
        qi.RunInput(write(tmp_path, ("^model +direct", "model lvc"),
                          (r"(^method +adc.*\n)basis +cc-pvdz", r"\1basis 6-31g*")))
    path = tmp_path / "short.in"
    path.write_text(qi.template().replace("! model ", "model ").replace("cc-pvdz", "6-31g*"))
    run, folder = qi.setup(path)
    freq = (folder / "freq" / "freq.in").read_text()
    assert run.lvc and "basis 6-31g*" in freq and "purecart 1111" in freq
    assert "--array" not in (folder / "2_run.sh").read_text()


def test_lvc_ground_state_job(tmp_path):
    from pysurf import qchem_lvc as lvc

    for method, name in (("adc(2)", "mp2"), ("eom-ccsd", "ccsd")):
        run = qi.RunInput(write(tmp_path, method=method))
        text = lvc.ground_state_input(run, run.crd)
        assert f"method {name}\n" in text and "ee_singlets" not in text
        assert ("n_frozen_core 0" in text) is (name == "mp2")
