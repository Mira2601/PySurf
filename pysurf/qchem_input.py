"""One input file for a whole Q-Chem surface hopping run.

Needed are $molecule, $rem and $dynamics; $sampling, $rem_freq and $slurm are
optional and only change defaults. The file is checked here and translated into the input files the
rest of PySurf already reads (sampling.inp, spp.inp, prop.inp, ...).
Command line: bin/pysurf_qchem.py
"""
import contextlib
import io
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .system.atominfo import ATOMNAME_TO_ID
from .utils.constants import angstrom2bohr, fs2au

ROOT = Path(__file__).resolve().parent.parent
METHODS = ("adc(2)", "eom-ccsd")
# Q-Chem sections copied unchanged into every Q-Chem input
QCHEM_SECTIONS = ("basis", "aux_basis", "ecp", "solvent", "pcm", "smx")

# keyword -> (type, default, allowed values); REQUIRED = must be given
REQUIRED = object()
KEYWORDS = {
    "sampling": {
        "modes": (str, "run", None),
        "seed": (int, None, None),
    },
    "dynamics": {
        "n_trajectories": (int, REQUIRED, None),
        "active_states": (str, None, None),  # default: all roots but one
        "initial_state": (str, REQUIRED, None),
        "model": (str, "direct", ("direct", "lvc")),
        "time_fs": (float, REQUIRED, None),
        "dt_fs": (float, 0.5, None),
        "substeps": (int, 0, None),
        "decoherence": (str, "EDC", ("EDC", "IDC_A", "IDC_S", "No_DC")),
        "rescale_velocity": (str, "nacs", ("nacs", "momentum")),
        "reverse_velocity": (str, "true", ("true", "false")),
    },
    "slurm": {
        "partition": (str, "epyc9", None),
        "cpus": (int, 16, None),
        "mem": (str, "64g", None),
        "time": (str, "7-00:00:00", None),
        "max_running": (int, 10, None),
        "qc": (str, "$HOME/nac_adc_branch", None),
        "qcaux": (str, "$HOME/qcaux", None),
        "scratch": (str, "/scratch/$USER", None),
    },
}
FREQ_DEFAULTS = {
    "method": "mp2",
    "basis": "cc-pvdz",
    "scf_convergence": "10",
    "max_scf_cycles": "500",
    "mem_static": "4000",
    "geom_opt_tol_gradient": "30",
    "geom_opt_tol_displacement": "120",
    "geom_opt_tol_energy": "10",
}
FREQ_SET = {"sym_ignore": "true", "molden_format": "true"}

TEMPLATE = """\
! Surface hopping with Q-Chem. Change the values, then:  pysurf-qchem setup {name}
! Text after ! is a comment. All settings: pysurf-qchem template --full

$molecule                  ! charge multiplicity, then xyz in Angstrom
0 1
O    0.000000    0.000000    0.117300
H    0.000000    0.757200   -0.469200
H    0.000000   -0.757200   -0.469200
$end

$rem                       ! any Q-Chem keyword can be added here
method           {method:<9} ! adc(2) or eom-ccsd
basis            cc-pvdz
ee_singlets      4         ! number of singlets; the highest one is only a buffer
ee_triplets      0         ! number of triplets (one of the two must be 0)
$end

$dynamics
initial_state    S3        ! S1, S2, ... or T1, T2, ...
time_fs          120
n_trajectories   100
! model          lvc       ! fast: trajectories on an LVC model built from one point
$end
"""

FULL = """
! ================ optional: the values below are the defaults ================

$sampling
modes            run       ! run = optimise + frequencies with $rem_freq,
                           ! or the path of a molden file with the normal modes
! seed           1         ! makes the sampling reproducible
$end

$rem_freq                  ! Q-Chem level for optimisation + frequencies
method           mp2
basis            cc-pvdz
$end

$slurm
partition        epyc9
cpus             16        ! per trajectory
mem              64g       ! per trajectory; Q-Chem gets 3/4 of it (mem_total)
time             7-00:00:00
max_running      10        ! trajectories running at the same time
qc               $HOME/nac_adc_branch
qcaux            $HOME/qcaux
scratch          /scratch/$USER
$end
"""

FULL_DYNAMICS = """\
! optional, with their defaults:
model            direct    ! direct = Q-Chem at every step, lvc = model from one point
active_states    S1 S2 S3  ! always the lowest ones (default: all but the highest)
dt_fs            0.5
substeps         0         ! electronic substeps per step (0 = off)
decoherence      EDC       ! EDC, IDC_A, IDC_S, No_DC
rescale_velocity nacs      ! after a hop, along: nacs or momentum
reverse_velocity true      ! reverse the velocity at a rejected hop
$end
"""


class InputError(SystemExit):
    """A mistake in the input file; ends the program with the message."""


def template(method="adc(2)", name="run.in", full=False):
    method = method.lower()
    _check_method(method)
    text = TEMPLATE.format(method=method, name=name)
    if full:
        text = re.sub(r"! model .*\n", "", text)
        text = text.removesuffix("$end\n") + FULL_DYNAMICS + FULL
    return text


def _check_method(method):
    if method in ("adc(2)-x", "adc(3)"):
        raise InputError(
            f"method {method} is switched off: its calc_nac 2 gradients are wrong "
            "from the second state on. Use adc(2) or eom-ccsd."
        )
    if method not in METHODS:
        raise InputError(f"unknown method '{method}': use {' or '.join(METHODS)}")


def read_sections(filename):
    """{section: [(line number, text without comment), ...]}, {section: raw text}"""
    sections, raw = {}, {}
    name = None
    known = ("molecule", "rem", "rem_freq", *KEYWORDS, *QCHEM_SECTIONS)
    with open(filename) as fh:
        for number, line in enumerate(fh, 1):
            text = re.split("[!#]", line)[0].strip()
            where = f"{filename}, line {number}"
            if text.lower() == "$end":
                if name is None:
                    raise InputError(f"{where}: $end without a section")
                raw[name].append("$end")
                name = None
            elif text.startswith("$"):
                if name is not None:
                    raise InputError(f"{where}: ${name} has no $end before {text}")
                name = text[1:].split()[0].lower() if text[1:].split() else ""
                if name not in known:
                    raise InputError(
                        f"{where}: unknown section ${name}. Known: $" + ", $".join(known)
                    )
                if name in sections:
                    raise InputError(f"{where}: ${name} is given twice")
                sections[name], raw[name] = [], [text]
            elif name is not None:
                raw[name].append(line.rstrip("\n"))
                if text:
                    sections[name].append((number, text))
            elif text:
                raise InputError(f"{where}: '{text}' is outside any $section")
    if name is not None:
        raise InputError(f"{filename}: ${name} has no $end")
    return sections, {key: "\n".join(value) for key, value in raw.items()}


def _pairs(filename, lines):
    result = {}
    for number, text in lines:
        parts = text.replace("=", " ", 1).split(None, 1)
        if len(parts) != 2:
            raise InputError(f"{filename}, line {number}: no value given for '{text}'")
        key = parts[0].lower()
        if key in result:
            raise InputError(f"{filename}, line {number}: {key} is given twice")
        result[key] = parts[1].strip()
    return result


def _typed(section, given):
    keywords, result = KEYWORDS[section], {}
    for key in given:
        if key not in keywords:
            raise InputError(
                f"${section}: unknown keyword '{key}'. Known: {', '.join(keywords)}"
            )
    for key, (kind, default, allowed) in keywords.items():
        if key not in given:
            if default is REQUIRED:
                raise InputError(f"${section}: {key} is missing")
            result[key] = default
            continue
        try:
            value = kind(given[key])
        except ValueError:
            raise InputError(
                f"${section}: {key} = '{given[key]}' is not a number"
            ) from None
        if allowed:
            match = [a for a in allowed if a.lower() == value.lower()]
            if not match:
                raise InputError(
                    f"${section}: {key} = '{value}', allowed: {', '.join(allowed)}"
                )
            value = match[0]
        result[key] = value
    return result


def _count(rem, key):
    value = rem.get(key, "0").strip("[] ")
    if not value.isdigit():
        raise InputError(f"$rem: {key} = '{rem[key]}' must be one whole number")
    return int(value)


def _mem_mb(text):
    match = re.fullmatch(r"(\d+)([mgt]?)b?", text.lower())
    if not match:
        raise InputError(f"$slurm: cannot read mem = '{text}' (example: 64g)")
    return int(match[1]) * {"": 1, "m": 1, "g": 1000, "t": 1000000}[match[2]]


class RunInput:
    """The checked content of one input file."""

    def __init__(self, filename):
        self.filename = Path(filename).resolve()
        if not self.filename.is_file():
            raise InputError(f"{filename} does not exist")
        sections, raw = read_sections(filename)
        for name in ("molecule", "rem", "dynamics"):
            if name not in sections:
                raise InputError(f"{filename}: section ${name} is missing")
        self.extra = {name: raw[name] for name in QCHEM_SECTIONS if name in raw}
        self._read_molecule(sections["molecule"])
        self.rem = _pairs(filename, sections["rem"])
        self.sampling = _typed("sampling", _pairs(filename, sections.get("sampling", [])))
        self.dynamics = _typed("dynamics", _pairs(filename, sections["dynamics"]))
        self.slurm = _typed("slurm", _pairs(filename, sections.get("slurm", [])))
        self._check_rem()
        self._check_states()
        self._check_numbers()
        self._read_modes(_pairs(filename, sections.get("rem_freq", [])))

    @property
    def lvc(self):
        return self.dynamics["model"] == "lvc"

    def needs_purecart(self):
        """Pople sets have Cartesian d functions unless told otherwise"""
        return not self.rem["basis"].lower().startswith(("cc-", "aug-cc-"))

    def _read_molecule(self, lines):
        try:
            self.charge, mult = (int(x) for x in lines[0][1].split())
        except (IndexError, ValueError):
            raise InputError("$molecule: first line must be 'charge multiplicity'") from None
        if mult != 1:
            raise InputError(
                "$molecule: multiplicity must be 1 (closed-shell reference). "
                "Triplet states are requested with ee_triplets in $rem."
            )
        self.atoms, crd = [], []
        for number, text in lines[1:]:
            parts = text.split()
            atom = parts[0].capitalize()
            try:
                xyz = [float(x) for x in parts[1:]]
            except ValueError:
                xyz = []
            if atom not in ATOMNAME_TO_ID or len(xyz) != 3:
                raise InputError(f"$molecule, line {number}: cannot read '{text}'")
            self.atoms.append(atom)
            crd.append(xyz)
        if len(self.atoms) < 2:
            raise InputError("$molecule: at least two atoms are needed")
        self.crd = np.array(crd)

    def _check_rem(self):
        for key in ("method", "basis"):
            if key not in self.rem:
                raise InputError(f"$rem: {key} is missing")
        self.method = self.rem["method"] = self.rem["method"].lower()
        _check_method(self.method)
        if self.rem["basis"].lower() in ("gen", "general", "mixed") and (
            "basis" not in self.extra
        ):
            raise InputError(f"$rem: basis = {self.rem['basis']} needs a $basis section")
        self.n_singlets = _count(self.rem, "ee_singlets")
        self.n_triplets = _count(self.rem, "ee_triplets")
        if not self.n_singlets and not self.n_triplets:
            raise InputError("$rem: give the number of states, ee_singlets or ee_triplets")
        if self.n_singlets and self.n_triplets:
            raise InputError(
                f"$rem: ee_singlets = {self.n_singlets} and ee_triplets = "
                f"{self.n_triplets}: set one of them to 0. Without spin-orbit coupling "
                "singlets and triplets cannot exchange population in the dynamics."
            )

    def _check_states(self):
        kind, name, roots = (
            ("S", "ee_singlets", self.n_singlets)
            if self.n_singlets
            else ("T", "ee_triplets", self.n_triplets)
        )
        if self.dynamics["active_states"] is None:
            # keep the highest root as buffer if at least two states remain
            states = [f"{kind}{i + 1}" for i in range(max(roots - 1, min(roots, 2)))]
        else:
            states = self.dynamics["active_states"].upper().replace(",", " ").split()
        self.states = [f"{kind}{i + 1}" for i in range(len(states))]
        if "S0" in states:
            raise InputError(
                "$dynamics: S0 cannot be an active state: ADC and EOM-CCSD give "
                "couplings between excited states only"
            )
        if states != self.states or len(states) < 2:
            raise InputError(
                f"$dynamics: active_states = {' '.join(states)}: with {name} in $rem it "
                f"must be the lowest states in order, at least two: {kind}1 {kind}2 ..."
            )
        if len(states) > roots:
            raise InputError(
                f"$dynamics: {len(states)} active states, but {name} = {roots} in $rem"
            )
        initial = self.dynamics["initial_state"].upper()
        if initial not in states:
            raise InputError(
                f"$dynamics: initial_state = {initial} is not one of the active states "
                f"{' '.join(states)} ({name} = {roots} in $rem)"
            )
        # PySurf numbers the states from 0, and 0 is S1 (or T1) here
        self.initial_index = states.index(initial)
        self.n_buffer = roots - len(states)

    def _check_numbers(self):
        for section, values, keys in (
            ("dynamics", self.dynamics, ("n_trajectories", "time_fs", "dt_fs")),
            ("slurm", self.slurm, ("cpus", "max_running")),
        ):
            for key in keys:
                if not values[key] > 0:
                    raise InputError(f"${section}: {key} must be larger than 0")
        if self.dynamics["substeps"] < 0:
            raise InputError("$dynamics: substeps must be 0 (off) or larger")
        self.n_steps = round(self.dynamics["time_fs"] / self.dynamics["dt_fs"])
        if self.n_steps < 1:
            raise InputError("$dynamics: time_fs is shorter than one step (dt_fs)")
        self.default_mem = "mem_total" not in self.rem
        self.rem.setdefault("mem_total", str(_mem_mb(self.slurm["mem"]) * 3 // 4))
        self._check_mem("rem", self.rem)

    def _check_mem(self, section, rem):
        mem = rem["mem_total"]
        if not mem.isdigit():
            raise InputError(f"${section}: mem_total = '{mem}' must be a number (MB)")
        if int(mem) >= _mem_mb(self.slurm["mem"]):
            raise InputError(
                f"${section}: mem_total = {mem} MB must be below mem = "
                f"{self.slurm['mem']} in $slurm"
            )

    def _read_modes(self, rem_freq):
        modes = self.sampling["modes"]
        if modes.lower() == "run":
            self.molden = None
            reserved = [k for k in rem_freq if k in FREQ_SET or k in ("jobtype", "input_bohr")]
            if reserved:
                raise InputError(f"$rem_freq: {', '.join(reserved)} is set by PySurf")
            self.rem_freq = {
                **FREQ_DEFAULTS, "mem_total": self.rem["mem_total"], **rem_freq, **FREQ_SET
            }
            if self.lvc:  # the minimum and the modes must belong to the model
                basis = self.rem["basis"]
                if rem_freq.get("basis", basis).lower() != basis.lower():
                    raise InputError(
                        f"$rem_freq: basis must be the one in $rem ({basis}) for model = lvc"
                    )
                self.rem_freq["basis"] = basis
                if self.needs_purecart():
                    self.rem_freq.setdefault("purecart", "1111")
            self._check_mem("rem_freq", self.rem_freq)
            return
        path = Path(os.path.expandvars(modes)).expanduser()
        self.molden = path if path.is_absolute() else self.filename.parent / path
        if not self.molden.is_file():
            raise InputError(f"$sampling: modes file {self.molden} does not exist")
        check_modes(self.molden, self.atoms)

    # ---- the files PySurf and Q-Chem read ----

    def freq_input(self):
        sections = [self.extra[k] for k in ("basis", "ecp") if k in self.extra]
        if self.rem_freq["basis"].lower() not in ("gen", "general", "mixed"):
            sections = []
        tail = "".join(f"\n{text}\n" for text in sections)
        rem = "\n".join(f"{key} {value}" for key, value in self.rem_freq.items())
        geometry = "\n".join(
            f"{a:2s} {x:14.8f} {y:14.8f} {z:14.8f}" for a, (x, y, z) in zip(self.atoms, self.crd)
        )
        return (
            f"$molecule\n{self.charge} 1\n{geometry}\n$end\n\n"
            f"$rem\njobtype opt\n{rem}\n$end\n{tail}\n@@@\n\n"
            f"$molecule\nread\n$end\n\n$rem\njobtype freq\n{rem}\n$end\n{tail}"
        )

    def rem_text(self):
        rem = "\n".join(f"{key} {value}" for key, value in self.rem.items())
        return f"$rem\n{rem}\n$end\n" + "".join(f"\n{t}\n" for t in self.extra.values())

    def spp_input(self, rem_file):
        block = f"[mode(ab-initio)::software(QChem)::method({self.method})]"
        lines = ["method = eom-ccsd"] if self.method == "eom-ccsd" else []
        lines += [f"ee_singlets = {self.n_singlets}", f"ee_triplets = {self.n_triplets}"]
        if self.method == "eom-ccsd":
            lines += [
                "cc_symmetry = false", "scf_algorithm = diis_gdm", "cc_trans_prop = 2",
                "eom_davidson_convergence = 9", "scf_convergence = 8", "cc_convergence = 8",
            ]
        else:
            lines += [
                "scf_convergence = 8", "adc_davidson_maxiter = 150",
                "adc_davidson_maxsubspace = 40",
            ]
        settings = "\n".join(lines)
        return f"""\
logging = info
mode = ab-initio
use_db = no

[mode(ab-initio)]
software = QChem

[mode(ab-initio)::software(QChem)]
# basis, memory, ... : the values in rem_file win over the ones here
exe = qchem
nthreads = {self.slurm['cpus']}
chg = {self.charge}
mult = 1
method = {self.method}
basis = cc-pVDZ
input_bohr = true
set_iter = 150
mem_static = 4000
mem_total = {self.rem['mem_total']}
sym_ignore = true
symmetry = false
couplings = nacs
rem_file = {rem_file}
spin_flip = false

{block}
{settings}

[mode(ab-initio)::software(QChem)::spin_flip(false)]
spin_flip = false

[use_db(no)]
"""

    def prop_input(self, start=None):
        dyn, n = self.dynamics, len(self.states)
        start = self.initial_index if start is None else start
        coeff = " ".join("1.0" if i == start else "0.0" for i in range(n))
        if dyn["substeps"]:
            substeps, sub_line = "true", f"n_substeps = {dyn['substeps']}"
        else:
            substeps, sub_line = "false", "n_substeps = false"
        rescale = dyn["rescale_velocity"]
        rescale_line = "res_nacs = true" if rescale == "nacs" else "number_vdf = false"
        return f"""\
# state numbers: {', '.join(f'{i} = {s}' for i, s in enumerate(self.states))}
db_file = sampling.db
t = 0.0
dt = {dyn['dt_fs'] * fs2au:.10f}
mdsteps = {self.n_steps}
substeps = {substeps}
thermostat = false
instate = {start}
nstates = {n}
states = {' '.join(str(i) for i in range(n))}
ncoeff = {coeff}
prob = tully
rescale_vel = {rescale}
rev_vel_no_hop = {dyn['reverse_velocity']}
coupling = nacs
method = Surface_Hopping
decoherence = {dyn['decoherence']}
save_properties =

[substeps({substeps})]
{sub_line}

[thermostat(false)]
therm = false

[rescale_vel({rescale})]
{rescale_line}
"""

    def sampling_input(self, db="sampling.db"):
        return f"""\
n_conditions_max = {self.dynamics['n_trajectories']}
method = Wigner
sampling_db = {db}

[method(Wigner)]
from = molden

[method(Wigner)::from(molden)]
moldenfile = molden.in
"""

    def lvc_sampling_input(self):
        return f"""\
n_conditions_max = {self.dynamics['n_trajectories']}
method = Wigner
sampling_db = sampling.db

[method(Wigner)]
from = model

[method(Wigner)::from(model)]
model = LVC

[method(Wigner)::from(model)::model(LVC)]
parameter_file = lvc.ini
"""

    def setup_propagation_input(self):
        return f"""\
n_traj = -1
sampling_input = sampling.inp
sampling_db = sampling.db
spp = spp.inp
initial state = {self.initial_index}
prop = prop.inp
copy_db = none
"""

    def qchem_job(self):
        """(rem, source, text) of the Q-Chem job of one step, built by the QChem
        interface itself, so what is shown is what will run."""
        from .logger import get_logger
        from .spp import SurfacePointProvider

        cwd = os.getcwd()
        tmp = tempfile.mkdtemp(prefix=".pysurf_check_", dir=self.filename.parent)
        scratch = os.environ.get("QCSCRATCH")
        try:
            os.chdir(tmp)
            os.environ["QCSCRATCH"] = tmp
            Path("rem.txt").write_text(self.rem_text())
            Path("spp.inp").write_text(self.spp_input("rem.txt"))
            with contextlib.redirect_stdout(io.StringIO()):
                interface = SurfacePointProvider.from_questions(
                    ["energy", "gradient", "nacs"], len(self.states), len(self.atoms),
                    config="spp.inp", atomids=[ATOMNAME_TO_ID[a] for a in self.atoms],
                    check_only=True,
                    # no spp.log: NFS cannot remove a folder with an open file
                    logger=get_logger(None, "SPP"),
                )._interface
            interface.molecule.crd = self.crd * angstrom2bohr
            interface._write_input("qchem.in", interface._nacjob_rem.items())
            names = {"rem.txt": "your $rem", "spp.inp/default": "default",
                     "spp.inp": "default"}
            source = {k: names.get(v, v) for k, v in interface._nacjob_source.items()}
            if self.default_mem:
                source["mem_total"] = "3/4 of mem in $slurm"
            return interface._nacjob_rem, source, Path("qchem.in").read_text()
        finally:
            os.chdir(cwd)
            if scratch is None:
                os.environ.pop("QCSCRATCH", None)
            else:
                os.environ["QCSCRATCH"] = scratch
            shutil.rmtree(tmp)

    def summary(self, rem, source):
        dyn = self.dynamics
        job = (
            "Q-Chem $rem of the one job the LVC model is built from:"
            if self.lvc else "Q-Chem $rem used at every step:"
        )
        cluster = (
            f"{self.slurm['cpus']} cpus, {self.slurm['mem']}, all trajectories in one job"
            if self.lvc
            else f"{self.slurm['cpus']} cpus, {self.slurm['mem']} per trajectory, "
            f"at most {self.slurm['max_running']} at a time"
        )
        modes = (
            f"opt + freq with {self.rem_freq['method']}/{self.rem_freq['basis']}"
            if self.molden is None else f"from {self.molden}"
        )
        lines = [
            f"Molecule   {len(self.atoms)} atoms, charge {self.charge}",
            f"Modes      {modes}",
            f"Sampling   {dyn['n_trajectories']} Wigner geometries, one trajectory each",
            "Surfaces   " + (f"LVC model from one {self.method} point" if self.lvc
                             else f"{self.method} at every step"),
            f"Dynamics   {' '.join(self.states)}, start in {dyn['initial_state'].upper()}, "
            f"{self.n_steps} steps of {dyn['dt_fs']} fs = {self.n_steps * dyn['dt_fs']:g} fs",
            f"Slurm      {cluster} on {self.slurm['partition']}",
            "", job,
        ]
        lines += [f"  {k:26s} {str(v):12s} {source.get(k, '')}" for k, v in rem.items()]
        lines += [f"  + ${name} section" for name in self.extra]
        if not self.n_buffer:
            lines += ["", "Warning: no extra states are solved for. With 1-2 more than the "
                          "active ones, states are less likely to be lost in a trajectory."]
        return "\n".join(lines)


def check_modes(molden, atoms):
    """Stop unless the molden file fits the molecule and has only real modes."""
    from .molden import parse_molden

    freqs, coords, _ = parse_molden(str(molden))
    found = [c[0].capitalize() for c in coords]
    if found != list(atoms):
        raise InputError(
            f"{molden}: atoms {' '.join(found)} differ from $molecule {' '.join(atoms)}"
        )
    if min(freqs) <= 0:
        raise InputError(f"{molden}: imaginary or zero frequency ({min(freqs):.1f} cm-1)")
    if len(freqs) not in (3 * len(atoms) - 6, 3 * len(atoms) - 5):
        raise InputError(f"{molden}: {len(freqs)} modes for {len(atoms)} atoms")


def extract_molden(output):
    """Molden block of the freq job in a finished opt + freq output."""
    text = Path(output).read_text(errors="replace")
    if text.count("Thank you very much") < 2 or "OPTIMIZATION CONVERGED" not in text:
        raise InputError(f"{output}: optimisation + frequency job did not finish")
    start = "======= MOLDEN-FORMATTED INPUT FILE FOLLOWS ======="
    end = "======= END OF MOLDEN-FORMATTED INPUT FILE ======="
    return text[text.rindex(start) + len(start):text.rindex(end)].strip("\n") + "\n"


def slurm_script(run, kind, deps):
    """kind = 'prepare' (modes, sampling, folders) or 'run' (trajectory array)"""
    s = run.slurm
    n = run.dynamics["n_trajectories"]
    tag = "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" if kind == "run" and not run.lvc else "$SLURM_JOB_ID"
    name = re.sub(r"\W+", "_", run.filename.stem)
    python, tool = shlex.quote(sys.executable), shlex.quote(str(ROOT / "bin"))
    header = [
        "#!/bin/bash",
        f"#SBATCH --job-name={name}_{kind}",
        f"#SBATCH --partition={s['partition']}",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={s['cpus']}",
        f"#SBATCH --mem={s['mem']}",
        f"#SBATCH --time={s['time']}",
    ]
    if kind == "run" and run.lvc:
        header += ["#SBATCH --output=slurm/run-%j.out"]
    elif kind == "run":
        header += [f"#SBATCH --array=0-{n - 1}%{s['max_running']}",
                   "#SBATCH --output=slurm/run-%A_%a.out"]
    else:
        header += ["#SBATCH --output=slurm/prepare-%j.out"]
    header += [
        f'export QC="{s["qc"]}" QCAUX="{s["qcaux"]}" QCSCRATCH="{s["scratch"]}/{tag}"',
        'export PATH="$PATH:$QC/bin:$QC/bin/perl"',
        f"export PYTHONPATH={shlex.quote(str(deps))}:{shlex.quote(str(ROOT))}",
        'mkdir -p "$QCSCRATCH" || exit 1',
        """trap 'rm -rf "$QCSCRATCH"' EXIT""",
        'cd "$SLURM_SUBMIT_DIR" || exit 1',
    ]
    if kind == "prepare":
        body = ["# normal modes -> Wigner sampling -> one folder per trajectory"]
        if run.molden is None:
            body += [
                "if [ ! -e molden.in ]; then",
                f"  (cd freq && qchem -nt {s['cpus']} freq.in freq.out) || exit 1",
                "fi",
            ]
        body += [f"{python} {tool}/pysurf_qchem.py prepare input.in"]
    elif run.lvc:
        body = [LVC_RUN.replace("RUN_TRAJECTORY", f"{python} {tool}/run_trajectory.py")]
    else:
        body = [
            'cd "prop/$(printf traj_%08d "$SLURM_ARRAY_TASK_ID")" || exit 1',
            'if [ -e results.db ]; then echo "results.db exists, not overwriting"; exit 1; fi',
            f"{python} {tool}/run_trajectory.py > run.log 2>&1 < /dev/null || exit 1",
            "# run_trajectory.py also ends normally after an error, so look in the log",
            'if grep -q "^An error:" run.log; then grep "^An error:" run.log; exit 1; fi',
        ]
    return "\n".join(header + body) + "\n"


LVC_SPP = """\
logging = info
mode = model
use_db = no

[mode(model)]
model = LVC

[mode(model)::model(LVC)]
parameter_file = lvc.ini

[use_db(no)]
"""

SUBMIT = """\
#!/bin/bash
# Start the run: normal modes + sampling first, then all trajectories.
cd "$(dirname "$0")" || exit 1
if [ -e prop ]; then echo "this run was started already (prop/ exists)"; exit 1; fi
jid=$(sbatch --parsable 1_prepare.sh) || exit 1
sbatch --dependency=afterok:$jid --kill-on-invalid-dep=yes 2_run.sh
"""


LVC_RUN = """\
# All trajectories in this job, one per cpu. They run on the scratch disk of the
# node, because results.db is opened at every step (very slow on NFS). Submitting
# this script again runs only the trajectories that have no results.db yet.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PROP=$PWD/prop
one() {
  [ -e "$PROP/$1/results.db" ] && return 0
  cp -r "$PROP/$1" "$QCSCRATCH/" && cd "$QCSCRATCH/$1" || return 1
  RUN_TRAJECTORY > run.log 2>&1 < /dev/null
  if [ $? -ne 0 ] || grep -q "^An error:" run.log; then
    cp run.log "$PROP/$1/"; echo "FAILED $1"; return 1
  fi
  cp gen_results.out run.log "$PROP/$1/" && cp results.db "$PROP/$1/results.tmp" &&
    mv "$PROP/$1/results.tmp" "$PROP/$1/results.db" || return 1
  cd "$QCSCRATCH" && rm -rf "$1"
}
export -f one
ls prop | xargs -P "$SLURM_CPUS_PER_TASK" -I{} bash -c 'one {}'
status=$?
echo "finished: $(ls prop/*/results.db 2>/dev/null | wc -l) of $(ls prop | wc -l)"
exit $status"""


def setup(filename, folder=None):
    """Write the run folder; returns (RunInput, folder)."""
    import colt

    run = RunInput(filename)
    rem, source, qchem_in = run.qchem_job()
    folder = Path(folder).resolve() if folder else run.filename.parent / f"{run.filename.stem}_run"
    if folder.exists():
        raise InputError(f"{folder} exists already; nothing was changed")
    (folder / "slurm").mkdir(parents=True)
    deps = Path(colt.__file__).resolve().parent.parent
    files = {
        "input.in": run.filename.read_text(),
        "qchem_rem.txt": run.rem_text(),
        "example_step.in": qchem_in,
        "spp.inp": run.spp_input(folder / "qchem_rem.txt"),
        "prop.inp": run.prop_input(),
        "sampling.inp": run.sampling_input(),
        "setup_propagation.inp": run.setup_propagation_input(),
        "1_prepare.sh": slurm_script(run, "prepare", deps),
        "2_run.sh": slurm_script(run, "run", deps),
        "submit.sh": SUBMIT,
        "summary.txt": run.summary(rem, source) + "\n",
    }
    if run.lvc:
        files["spp_qchem.inp"] = files.pop("spp.inp")
        files["spp.inp"] = LVC_SPP
        files["sampling_xyz.inp"] = run.sampling_input("sampling_xyz.db")
        files["sampling.inp"] = run.lvc_sampling_input()
        files["example_point.in"] = files.pop("example_step.in")
    if run.molden is None:
        (folder / "freq").mkdir()
        files["freq/freq.in"] = run.freq_input()
    else:
        shutil.copy(run.molden, folder / "molden.in")
        # the copied input must not depend on where the original file was
        files["input.in"] = re.sub(
            r"(?im)^(\s*modes[ \t=]+)[^\s!#]+", r"\1molden.in", files["input.in"], count=1
        )
    for name, text in files.items():
        (folder / name).write_text(text)
    return run, folder


def prepare(filename="input.in"):
    """Second part of the setup, run by 1_prepare.sh in the run folder."""
    folder = Path(filename).resolve().parent
    os.chdir(folder)
    run = RunInput(filename)
    for name in ("sampling.db", "sampling_xyz.db", "prop"):
        if Path(name).exists():
            raise InputError(f"{folder / name} exists already; remove it to prepare again")
    if not Path("molden.in").exists():
        text = extract_molden("freq/freq.out")
        Path("molden.in").write_text(text)
    check_modes("molden.in", run.atoms)

    from .sampling.sampling import Sampling

    if run.sampling["seed"] is not None:
        np.random.seed(run.sampling["seed"])
    if run.lvc:
        starts = _prepare_lvc(run, Sampling)
    else:
        Sampling.from_inputfile("sampling.inp")
    subprocess.run(
        [sys.executable, str(ROOT / "bin" / "setup_propagation.py")],
        check=True, stdin=subprocess.DEVNULL,
    )
    made = len(list(Path("prop").glob("traj_*")))
    if made != run.dynamics["n_trajectories"]:
        raise InputError(f"{made} trajectory folders instead of {run.dynamics['n_trajectories']}")
    if run.lvc:
        for number, state in enumerate(starts):
            path = Path("prop") / f"traj_{number:08d}" / "prop.inp"
            path.write_text(run.prop_input(int(state)))
    print(f"{made} trajectory folders are ready in {folder / 'prop'}")


def _prepare_lvc(run, sampling):
    """Build lvc.ini and sampling.db; returns the start state of every sample."""
    import netCDF4

    from . import qchem_lvc as lvc

    modes = lvc.NormalModes("molden.in")
    point = lvc.reference_point(run, modes, "lvc_point")
    w0, kappa = lvc.build(point, modes)
    lvc.write_parameters("lvc.ini", modes.freq, w0, kappa)
    text = lvc.describe(run, modes, w0, kappa, point["ground_gradient"])
    # the same Cartesian samples as in a direct run, in normal coordinates
    sampling.from_inputfile("sampling_xyz.inp")
    sampling.from_inputfile("sampling.inp")
    with netCDF4.Dataset("sampling_xyz.db") as db:
        crd, veloc = (np.ma.getdata(db[k][:]) for k in ("crd", "veloc"))
    q, dq = modes.to_normal(crd, veloc)
    with netCDF4.Dataset("sampling.db", "r+") as db:
        if db["crd"].shape != q.shape:
            raise InputError("sampling.db and sampling_xyz.db do not fit together")
        db["crd"][:], db["veloc"][:] = q, dq
    states, weights = lvc.start_states(lvc.load_model(), q, run.initial_index)
    count = {s: int((states == i).sum()) for i, s in enumerate(run.states)}
    text += (
        f"\nStart: {run.dynamics['initial_state'].upper()} character at the minimum -> "
        + ", ".join(f"{n} in {s}" for s, n in count.items() if n)
        + f"; weight median {np.median(weights):.2f}, lowest {weights.min():.2f}"
    )
    Path("lvc_summary.txt").write_text(text + "\n")
    print(text)
    return states
