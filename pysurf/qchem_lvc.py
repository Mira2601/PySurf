"""Linear vibronic coupling (LVC) model from one ADC(2) or EOM-CCSD point.

Used by qchem_input.prepare for 'model lvc'. At the ground-state minimum one
Q-Chem job gives energies E_i, gradients G_i and couplings d_ij of the excited
states, a second one the ground-state gradient G_0. In the dimensionless normal
coordinates q of the frequency job:

    H = sum_k w_k/2 (P_k^2 + q_k^2) + W0 + sum_k kappa_k q_k
    W0       = diag(E_i - E_0)
    kappa_ii = G_i - G_0          (G_0 is small but not zero: the minimum can
                                   belong to another method, e.g. MP2)
    kappa_ij = d_ij (E_j - E_i)

The model holds the active excited states only, in the same order as in a
direct run (0 = S1 or T1). The ground state is not coupled to them.
"""
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

from .constants import CM_TO_HARTREE
from .sampling.wigner import Wigner
from .spp import ModelFactory, SurfacePointProvider
from .system.atominfo import ATOMNAME_TO_ID

EV = 27.211386245988


class NormalModes:
    """Conversion between Cartesian and dimensionless normal coordinates."""

    def __init__(self, molden):
        wigner = Wigner.from_molden(str(molden))
        self.crd = np.array(wigner.system.crd, dtype=float)
        self.mass = np.array(wigner.system.masses, dtype=float)
        self.freq = np.array([mode.freq for mode in wigner.modes])
        modes = np.array([np.asarray(m.displacements, dtype=float) for m in wigner.modes])
        overlap = np.einsum("kax,lax->kl", modes, modes)
        if np.abs(overlap - np.eye(len(self.freq))).max() > 1e-3:
            raise SystemExit(f"{molden}: normal modes are not orthonormal")
        root_m, root_w = np.sqrt(self.mass)[None, :, None], np.sqrt(self.freq)[:, None, None]
        self.dq_dx = modes * root_m * root_w
        self.dx_dq = modes / root_m / root_w

    def project(self, gradient):
        """dE/dx -> dE/dq; removes translation and rotation"""
        return np.einsum("kax,ax->k", self.dx_dq, gradient)

    def to_normal(self, crd, veloc):
        """Cartesian samples (n, natoms, 3) -> q, dq/dt (n, nmodes)"""
        return (
            np.einsum("kax,nax->nk", self.dq_dx, crd - self.crd),
            np.einsum("kax,nax->nk", self.dq_dx, veloc),
        )


def read_excitation_energies(text, method):
    """Excitation energies (a.u.) of all roots, in the order of the output."""
    if method == "eom-ccsd":
        pattern = (r"EOMEE transition \d+/A\s*\n\s*Total energy = .*?"
                   r"Excitation energy = ([-\d.]+) eV")
        found = re.findall(pattern, text)
    else:
        pattern = (r"Excited state\s+\d+ \((?:singlet|triplet).*?"
                   r"Excitation energy:\s+([-\d.]+) eV")
        found = re.findall(pattern, text, re.S)
    return np.array([float(x) for x in found]) / EV


def read_full_gradient(text, natoms):
    """Last 'Full Analytical Gradient' of a force job, (natoms, 3)."""
    lines = text.splitlines()
    start = [k for k, line in enumerate(lines) if "Full Analytical Gradient" in line]
    if not start:
        raise SystemExit("LVC: no ground-state gradient in the Q-Chem output")
    i, columns = start[-1] + 1, []
    while len(columns) < natoms:  # blocks of atoms: header, then x, y, z rows
        rows = [[float(x) for x in lines[i + r].split()[1:]] for r in (1, 2, 3)]
        columns += list(zip(*rows))
        i += 4
    return np.array(columns)


def ground_state_input(run, crd):
    """Force job: the ground state the excited states are built on."""
    skip = ("method", "jobtype", "cc_trans_prop")
    rem = {
        "method": "ccsd" if run.method == "eom-ccsd" else "mp2",
        "jobtype": "force", "input_bohr": "true", "sym_ignore": "true",
        "scf_convergence": "10", "mem_static": "4000",
    }
    if run.method == "eom-ccsd":
        rem.update({"symmetry": "false", "cc_convergence": "10"})
    else:
        rem["n_frozen_core"] = "0"
    if run.needs_purecart():
        rem["purecart"] = "1111"
    rem.update({
        k: v for k, v in run.rem.items()
        if k not in skip and not k.startswith(("ee_", "adc_", "eom_"))
    })
    atoms = "\n".join(
        f"{a} {x:.12f} {y:.12f} {z:.12f}" for a, (x, y, z) in zip(run.atoms, crd)
    )
    return (
        f"$molecule\n{run.charge} 1\n{atoms}\n$end\n\n$rem\n"
        + "\n".join(f"{k} {v}" for k, v in rem.items()) + "\n$end\n"
        + "".join(f"\n{text}\n" for text in run.extra.values())
    )


def reference_point(run, modes, folder):
    """Run the two Q-Chem jobs in folder; saves and returns point.npz."""
    folder = Path(folder)
    if (folder / "point.npz").exists():
        return dict(np.load(folder / "point.npz"))
    folder.mkdir(exist_ok=True)
    cwd, n, natoms = os.getcwd(), len(run.states), len(run.atoms)
    config = Path("spp_qchem.inp").resolve()
    try:
        os.chdir(folder)
        spp = SurfacePointProvider.from_questions(
            ["energy", "gradient", "nacs"], n, natoms, config=str(config),
            atomids=[ATOMNAME_TO_ID[a] for a in run.atoms], check_only=True,
        )
        res = spp.request(modes.crd, ["energy", "gradient", "nacs"], states=list(range(n)))
        energy = np.array(res["energy"])
        gradient = np.array([res["gradient"][i] for i in range(n)])
        nacs = np.zeros((n, n, natoms, 3))
        for (i, j), value in res["nacs"].items():
            nacs[i, j] = value

        omega = read_excitation_energies(Path("qchem.in.out").read_text(), run.method)[:n]
        if len(omega) != n or np.ptp(energy - omega) > 1e-5:
            raise SystemExit("LVC: cannot get the ground-state energy from qchem.in.out")
        Path("ground_state.in").write_text(ground_state_input(run, modes.crd))
        subprocess.run(
            ["qchem", "-nt", str(run.slurm["cpus"]), "ground_state.in", "ground_state.out"],
            check=True,
        )
        ground = read_full_gradient(Path("ground_state.out").read_text(), natoms)
        point = {"crd": modes.crd, "energy": energy, "ground_energy": (energy - omega).mean(),
                 "gradient": gradient, "ground_gradient": ground, "nacs": nacs}
        np.savez("point.npz", **point)
        return point
    finally:
        os.chdir(cwd)


def build(point, modes):
    """W0 (n, n) and kappa (n, n, nmodes) of the model, a.u."""
    if np.abs(point["crd"] - modes.crd).max() > 1e-4:
        raise SystemExit("LVC: point.npz belongs to another geometry than molden.in")
    energy, n = point["energy"], len(point["energy"])
    kappa = np.zeros((n, n, len(modes.freq)))
    for i in range(n):
        kappa[i, i] = modes.project(point["gradient"][i] - point["ground_gradient"])
        for j in range(i + 1, n):
            kappa[i, j] = modes.project(point["nacs"][i, j] * (energy[j] - energy[i]))
            kappa[j, i] = kappa[i, j]
    return np.diag(energy - point["ground_energy"]), kappa


def write_parameters(filename, freq, w0, kappa):
    lines = ["[LVC]", f"freq = {json.dumps(freq.tolist())}", f"W0 = {json.dumps(w0.tolist())}"]
    for i in range(len(w0)):
        for j in range(i, len(w0)):
            lines.append(f"kappa_{i}_{j} = {json.dumps(kappa[i, j].tolist())}")
    Path(filename).write_text("\n".join(lines) + "\n")


def describe(run, modes, w0, kappa, ground_gradient):
    cm = modes.freq / CM_TO_HARTREE
    off = np.abs(modes.project(ground_gradient)).max() * EV
    lines = [
        f"LVC model from {run.method}/{run.rem['basis']}, {len(cm)} modes",
        "Vertical excitation energies (eV): "
        + ", ".join(f"{s} {e * EV:.3f}" for s, e in zip(run.states, np.diag(w0))),
        f"Largest ground-state gradient at the minimum: {off:.4f} eV (should be small)",
        "Largest linear terms (eV):",
    ]
    for i, a in enumerate(run.states):
        for j in range(i, len(run.states)):
            k = kappa[i, j]
            top = ", ".join(
                f"mode {b + 1} ({cm[b]:.0f} cm-1) {k[b] * EV:+.4f}" for b in np.argsort(-np.abs(k))[:4]
            )
            lines.append(f"  {a if i == j else a + '-' + run.states[j]:6s} {top}")
    if cm.min() < 150:
        lines.append(f"Warning: soft mode ({cm.min():.0f} cm-1); a linear model may fail for it.")
    return "\n".join(lines)


def start_states(model, q, diabat):
    """For every sample the adiabatic state with the largest weight of diabat."""
    states, weights = [], []
    for x in q:
        _, vectors = np.linalg.eigh(model._diab_Hel(x))
        weight = vectors[diabat] ** 2
        states.append(int(weight.argmax()))
        weights.append(float(weight.max()))
    return np.array(states), np.array(weights)


def load_model(filename="lvc.ini"):
    return ModelFactory._models["LVC"].from_parameter_file(str(filename))
