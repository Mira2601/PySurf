from collections.abc import MutableMapping
import re
import shutil
import os
import numpy as np
from pathlib import Path

#
from jinja2 import Template

#
from qctools import generate_filereader, Event
from qctools.events import join_events

#
from . import AbinitioBase
from ...system import Molecule

#
from scipy.special import comb
from itertools import combinations


def copy_dir(source, destination, remove=True):
    source = Path(source)
    destination = Path(destination)

    if os.path.exists(destination) and remove is True:
        shutil.rmtree(destination)

    os.makedirs(destination, exist_ok=not remove)

    for filename in source.iterdir():
        shutil.copy2(filename, destination)


qchem = """
[SCFEnergy]
grep = Total energy in the final basis set =
split = 8 :: float

[SCFEnergyShort]
grep = Total energy = :: 1 :: 0
split = 3 :: float

[ExcitedState]
grep = : excitation energy (eV) = :: 1 :: 1
split = 5 :: float
settings = multi=true

[ExcitedState6]
grep = : excitation energy (eV) = :: 1 :: 1
split = 5 :: float
settings = multi=true

[SF_S_2]
grep = <S**2>     : :: 1 :: 0
split = 2 :: float
settings = multi=true

[fosc]
grep = Strength :: 1 :: 0
split =  2 :: float
settings = multi=true

[transmom]
grep = Trans. Mom. :: 1 :: 0
split = 2, 4, 6 :: float
settings = multi=true

[nacs]
grep = between states :: 1 :: 0
split = 2, 4 :: int
settings = multi=true, reset=True

[EOMEE]
grep = EOMEE transition :: 1 :: 1
split = 3 :: float
settings = multi=true
"""


def get_overlap(txt):
    ov = []
    for line in txt:
        cols = line.split()
        if not cols[0].startswith("xxover2xx"):
            raise ValueError("Did not get overlap matrix")
        ov.append([float(val) for val in cols[1:]])
    return ov


def length(kwargs):
    natoms = kwargs["natoms"]
    if natoms % 6 == 0:
        return (natoms // 6) * 4
    return ((natoms // 6) + 1) * 4


def get_gradient(scftxt):
    gradient = []
    for i in range(0, len(scftxt), 4):
        x = map(float, scftxt[i + 1].split()[1:])
        y = map(float, scftxt[i + 2].split()[1:])
        z = map(float, scftxt[i + 3].split()[1:])
        gradient += [[x1, y1, z1] for x1, y1, z1 in zip(x, y, z)]
    return gradient


def get_nacs(scftxt):
    nac = []
    for line in scftxt:
        struct = line.split()[1:]
        nac.append([float(struct[0]), float(struct[1]), float(struct[2])])
    return nac


def _read_block(lines, start, natoms):
    """Read an 'Atom X Y Z' table whose header line is lines[start]."""
    return np.array(
        [[float(x) for x in lines[start + 3 + k].split()[1:4]] for k in range(natoms)]
    )


def _eom_label(line):
    """' State A: eomee_ccsd/rhfref/singlets: 2/A' -> ('singlets', 2, 'A')"""
    kind_num = line.split(":", 1)[1].strip()  # eomee_ccsd/rhfref/singlets: 2/A
    kind, num = kind_num.split(":")
    spin = kind.strip().split("/")[-1]
    n, irrep = num.strip().split("/")
    return spin, int(n), irrep


def parse_eomccsd_nac_output(filename, natoms):
    """Parse one EOM-CCSD calc_nac=2 Q-Chem output.

    Returns a dict with
      states:    list of (spin, number) in Q-Chem's order (singlets first,
                 then triplets), numbers starting at 1
      energy:    total energies (a.u.), same order
      gradient:  full nuclear gradients (natoms, 3), same order;
                 assembled as 2e + nuclear repulsion + 1e gradient, which
                 reproduces the 'Full Analytical Gradient' of a force job
      nacs:      {(stateA, stateB): d_AB} with the CI-part NAC (a.u.),
                 stateA/stateB as (spin, number)
    """
    with open(filename) as fh:
        lines = fh.read().splitlines()

    # Q-Chem warns when two EOM roots collapsed onto the same state; the
    # gradients and NACs printed afterwards are then meaningless
    bad = [l.strip() for l in lines if "biorthogonolize_left_to_right(): states mismatch" in l]
    if bad:
        raise ValueError(
            "EOM-CCSD: left/right EOM states could not be biorthogonalized "
            f"(roots collapsed?) in {filename}: {bad[0]}"
        )

    states, energy = [], []
    spin = None
    grad_parts = []
    nacs = {}
    label_a = label_b = None
    in_transprop = False

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("Solving for EOMEE-CCSD"):
            spin = "singlets" if "singlet" in stripped else "triplets"
        elif stripped.startswith("EOMEE transition") and spin is not None:
            n, irrep = stripped.split()[-1].split("/")
            if irrep != "A":
                raise ValueError(
                    "EOM-CCSD parser needs cc_symmetry = false (got irrep %s)" % irrep
                )
            states.append((spin, int(n)))
            energy.append(float(lines[i + 1].split()[3]))
        elif stripped == "Start computing the transition properties":
            in_transprop = True
        elif not in_transprop and stripped in (
            "2e gradient",
            "Nuclear repulsion gradient",
            "1e gradient",
        ):
            grad_parts.append((stripped, _read_block(lines, i, natoms)))
        elif in_transprop and line.startswith(" State A:"):
            label_a = _eom_label(line)
        elif in_transprop and line.startswith(" State B:"):
            label_b = _eom_label(line)
        elif in_transprop and stripped.startswith("NAC d^x_IJ (CI part)"):
            a = (label_a[0], label_a[1])
            b = (label_b[0], label_b[1])
            nacs[(a, b)] = _read_block(lines, i, natoms)

    # gradients: per state the blocks come as 2e, nuclear repulsion, 1e
    names = [name for name, _ in grad_parts]
    expected = ["2e gradient", "Nuclear repulsion gradient", "1e gradient"] * len(states)
    if names != expected:
        raise ValueError(
            "Unexpected gradient blocks in %s: found %d blocks for %d states"
            % (filename, len(names), len(states))
        )
    gradient = [
        grad_parts[3 * k][1] + grad_parts[3 * k + 1][1] + grad_parts[3 * k + 2][1]
        for k in range(len(states))
    ]
    return {"states": states, "energy": energy, "gradient": gradient, "nacs": nacs}


_ADC_STATE = re.compile(r"^Excited state\s+(\d+)\s+\((singlet|triplet),\s*([^)]+)\)")
_ADC_PAIR = re.compile(r"Calculating gradients of states\s+(\d+)\s+and\s+(\d+)")


def parse_adc_nac_output(filename, natoms):
    """Parse one ADC calc_nac=2 Q-Chem output (adc_prop_es2es = true).

    Same keys as parse_eomccsd_nac_output, except that gradient is a dict
    {(spin, number): (natoms, 3)} of full gradients, plus converged: one
    bool per state ('[converged]' in its header). Per state pair I<J the
    job prints 'Calculating gradients of states I and J', the full gradients
    G_I and G_J and 'NAC d^x_IJ'. Each state's gradient is taken from the
    first pair it appears in (later pairs repeat it).
    """
    with open(filename) as fh:
        lines = fh.read().splitlines()

    states, energy, converged = [], [], []
    gradient = {}
    nacs = {}
    pair = None
    spin_of = {}
    wait_energy = False

    for i, line in enumerate(lines):
        stripped = line.strip()
        match = _ADC_STATE.match(stripped)
        if match:
            n, spin, irrep = int(match.group(1)), match.group(2) + "s", match.group(3)
            if n in spin_of:  # block printed again: keep the first one
                wait_energy = False
                continue
            if irrep.strip() != "A":
                raise ValueError(
                    "ADC parser needs sym_ignore = true (got irrep %s)" % irrep
                )
            spin_of[n] = spin
            states.append((spin, n))
            converged.append("[converged]" in stripped)
            wait_energy = True
        elif wait_energy and stripped.startswith("Total energy:"):
            energy.append(float(stripped.split()[-2]))
            wait_energy = False
        elif _ADC_PAIR.search(stripped):
            a, b = map(int, _ADC_PAIR.search(stripped).groups())
            pair = ((spin_of[a], a), (spin_of[b], b))
        elif pair is not None and stripped in ("G_I, a.u.", "G_J, a.u."):
            label = pair[0] if stripped == "G_I, a.u." else pair[1]
            if label not in gradient:
                gradient[label] = _read_block(lines, i, natoms)
        elif pair is not None and stripped.startswith("NAC d^x_IJ, a.u."):
            nacs[pair] = _read_block(lines, i, natoms)
            pair = None

    if len(energy) != len(states):
        raise ValueError("ADC: missing total energies in %s" % filename)
    if [n for _, n in states] != list(range(1, len(states) + 1)):
        raise ValueError("ADC: unexpected state numbering in %s" % filename)
    return {
        "states": states,
        "energy": energy,
        "gradient": gradient,
        "nacs": nacs,
        "converged": converged,
    }


def _rem_count(value):
    """'[3]' / '3' / [3] / 3 / False / None -> int"""
    if value is None or value is False:
        return 0
    if isinstance(value, (list, tuple)):
        return int(value[0]) if value else 0
    value = str(value).strip().strip("[]").strip()
    if value.lower() in ("", "false", "none", "0"):
        return 0
    return int(value.split(",")[0])


# sections PySurf writes itself; they must not come from the user's file
_PYSURF_SECTIONS = ("molecule",)


def read_qchem_file(filename):
    """Read the user's Q-Chem settings file.

    Returns (rem, sections):
      rem       {keyword: value} from the $rem block (keywords in lower case);
                'keyword value' lines outside any block also count as $rem,
                so a plain list of keywords works too
      sections  other blocks ($basis, $solvent, $ecp, ...) as text, written
                unchanged into every Q-Chem input
    Comments (! or #) and blank lines in $rem are ignored.
    """
    rem, sections = {}, []
    block, lines = None, []
    with open(filename) as fh:
        for lineno, raw in enumerate(fh, 1):
            stripped = raw.strip()
            low = stripped.lower()
            if block is None and low.startswith("$") and low != "$end":
                block, lines = low[1:].split()[0], [raw.rstrip("\n")]
                if block in _PYSURF_SECTIONS:
                    raise SystemExit(
                        f"{filename}, line {lineno}: ${block} is written by PySurf; "
                        "remove it from your file"
                    )
                continue
            if low == "$end":
                if block not in (None, "rem"):
                    sections.append("\n".join(lines + ["$end"]))
                block = None
                continue
            if block not in (None, "rem"):
                lines.append(raw.rstrip("\n"))
                continue
            line = stripped.split("!")[0].split("#")[0].strip()
            if not line:
                continue
            parts = line.replace("=", " ").split(None, 1)
            if len(parts) != 2:
                raise SystemExit(f"{filename}, line {lineno}: cannot read '{line}'")
            rem[parts[0].lower()] = parts[1].strip()
    if block not in (None, "rem"):
        raise SystemExit(f"{filename}: ${block} has no $end")
    return rem, sections


def read_rem_file(filename):
    """$rem keywords of the user's Q-Chem settings file (see read_qchem_file)."""
    return read_qchem_file(filename)[0]


def sf_nstates(kwargs):
    nstates = kwargs["nstates"]
    return int(comb(nstates, 2))


def get_sf_fosc(scftxt):
    fosc = {}
    for line in scftxt:
        osc = line.split()[0:]
        fosc.update({(int(osc[0]), int(osc[1])): float(osc[5])})
    return fosc


SCFGradient = Event(
    "SCFGradient",
    "xgrep",
    {
        "keyword": "Gradient of SCF Energy",
        "ilen": length,
        "ishift": 1,
    },
    func=get_gradient,
)

CisGradient = Event(
    "CisGradient",
    "xgrep",
    {
        "keyword": "Gradient of the state energy (including CIS Excitation Energy)",
        "ilen": length,
        "ishift": 1,
    },
    func=get_gradient,
)

EOMGradient = Event(
    "EOMGradient",
    "xgrep",
    {
        "keyword": "Full Analytical Gradient",
        "ilen": length,
        "ishift": 1,
    },
    func=get_gradient,
)

NACouplingEOMCCSD = Event(
    "NACouplingEOMCCSD",
    "xgrep",
    {
        "keyword": "NAC d^x_IJ (CI part), a.u.",
        "ilen": "natoms",
        "ishift": 3,
    },
    settings={"multi": True, "reset": True},
    func=get_nacs,
)

NACouplingGEx = Event(
    "NACouplingGEx",
    "xgrep",
    {
        "keyword": "DC between ground and excited states with ETF",
        "ilen": "natoms",
        "ishift": 3,
    },
    settings={"multi": True, "reset": True},
    func=get_nacs,
)

WFOverlap = Event(
    "WFOverlap",
    "xgrep",
    {"keyword": "CIS State Overlap", "ishift": 5, "ilen": "nstates"},
    func=get_overlap,
)


NACouplingEx = Event(
    "NACouplingEx",
    "xgrep",
    {
        "keyword": "CIS derivative coupling with ETF",
        "ilen": "natoms",
        "ishift": 3,
    },
    settings={"multi": True, "reset": True},
    func=get_nacs,
)

NACouplingSFEx = Event(
    "NACouplingSFEx",
    "xgrep",
    {
        "keyword": "SF-CIS derivative coupling with ETF",
        "ilen": "natoms",
        "ishift": 3,
    },
    settings={"multi": True, "reset": True},
    func=get_nacs,
)

Sf_Fosc = Event(
    "Sf_Fosc",
    "xgrep",
    {
        "keyword": "Transition Moments Between Excited States",
        "ilen": sf_nstates,
        "ishift": 4,
    },
    settings={"multi": True, "reset": True},
    func=get_sf_fosc,
)

Sf_Fosc_6 = Event(
    "Sf_Fosc_6",
    "xgrep",
    {
        "keyword": "Transition Moments Between Singlet Excited States",
        "ilen": sf_nstates,
        "ishift": 4,
    },
    settings={"multi": True, "reset": True},
    func=get_sf_fosc,
)

# change by hand the events, to clear them up!
QChemReader = generate_filereader("QChemReader", qchem)
ex_st = QChemReader._events["ExcitedState"]
sf_st = QChemReader._events["SF_S_2"]
osc = QChemReader._events["fosc"]
tm = QChemReader._events["transmom"]
eom_ex_st = QChemReader._events["EOMEE"]
together = join_events(ex_st, tm, osc)
sf_together = join_events(ex_st, sf_st)
QChemReader.add_event("ExcitedStateInfo", together)
QChemReader.add_event("Sf_ExcitedState", sf_together)
QChemReader.add_event("Sf_Fosc", Sf_Fosc)
QChemReader.add_event("Sf_Fosc_6", Sf_Fosc_6)
QChemReader.add_event("SCFGradient", SCFGradient)
QChemReader.add_event("CisGradient", CisGradient)
QChemReader.add_event("NACouplingGEx", NACouplingGEx)
QChemReader.add_event("NACouplingEx", NACouplingEx)
QChemReader.add_event("NACouplingSFEx", NACouplingSFEx)
QChemReader.add_event("EOMGradient", EOMGradient)
QChemReader.add_event("NACouplingEOMCCSD", NACouplingEOMCCSD)
QChemReader.add_event("CISWFOverlap", WFOverlap)


tpl = Template(
    """
$molecule
{{chg}} {{mult}} {% for atomid, crd in mol %}
{{mol.format(atomid, crd)}} {% endfor %}
$end

$rem {% for key, value in remsection %}
{{key}} {{value}} {% endfor %}
$end
"""
)

dc = Template(
    """

$derivative_coupling
0 is the reference state
{{coupled}}
$end
"""
)

bs = Template(
    """

{{basis_set}}
"""
)


class UpdatableDict(MutableMapping):

    def __init__(self, *dicts):
        self._dicts = dicts
        self._data = {}
        self._own = []

    def clean(self):
        self._data = {}
        self._own = []

    def __setitem__(self, key, value):
        if key not in self:
            self._own.append(key)
        self._data[key] = value

    def __getitem__(self, key):
        value = self._data.get(key, None)
        if value is not None:
            return value
        for dct in self._dicts:
            value = dct.get(key, None)
            if value is not None:
                return value
        raise KeyError

    def __contains__(self, key):
        if key not in self._data:
            return any(key in dct for dct in self._dicts)
        return True

    def __delitem__(self, key):
        del self._data[key]

    def __iter__(self):
        for key in self._own:
            yield key
        for dct in self._dicts:
            for key in dct:
                yield key

    def __len__(self):
        length = 0
        for dct in self._dicts:
            length += len(dct)
        length += len(self._own)
        return length


# ADC variants that can be given directly as method, e.g. method = adc(3)
ADC_VARIANTS = ("adc(2)", "adc(2)-x", "adc(3)")

# settings of every ADC method block
_ADC_SETTINGS = """
    # number of ADC singlet / triplet states Q-Chem solves for; must be
    # >= nstates (extra roots are buffer states, as for EOM-CCSD).
    # Q-Chem computes NACs for all pairs of these roots, so keep buffers few.
    ee_singlets = 0 :: int
    ee_triplets = 0 :: int
    scf_convergence = 8 :: int
    # Davidson limits (Q-Chem defaults 60 / 5 x roots): near-degenerate roots
    # along a trajectory can need more iterations to converge
    adc_davidson_maxiter = 150 :: int
    adc_davidson_maxsubspace = 40 :: int
"""


class QChem(AbinitioBase):

    #    remsection = :: literal

    _user_input = """
    # name of the qchem executable
    exe = qchem :: str
    # number of threads
    nthreads = 4 :: int
    # charge
    chg = 0 :: int
    # multiplicity
    mult = 1 :: int
    # tddft, eom-ccsd, adc(2), adc(2)-x or adc(3)
    method = :: str
    basis = cc-pVDZ :: str
    input_bohr = true :: bool :: [true]
    set_iter = 150 :: int
    mem_static = 4000 :: int
    mem_total = 16000 :: int
    sym_ignore = true :: bool :: [true]
    symmetry = false :: bool :: [false]
    couplings = nacs :: str :: nacs, wf_overlap
    # optional file with your own Q-Chem settings (EOM-CCSD and ADC only for now):
    # a $rem block whose keywords override or add to the settings here, plus any
    # other sections ($basis, $solvent, ...) to include in every Q-Chem input.
    # The $rem actually used, and where each value comes from, is printed at the
    # start of the run.
    rem_file = none :: str
    # spin-flip TDDFT (needs mult = 3)
    spin_flip = false :: str
    [method(tddft)]
    scf_convergence = 7 :: int
    cis_convergence = 6 :: int
    exchange = pbe0 :: str
    max_scf_cycles = 500 :: int
    xc_grid = 000075000302
    dft_d = EMPIRICAL_GRIMME :: str :: false, EMPIRICAL_GRIMME, EMPIRICAL_CHG, EMPIRICAL_GRIMME3
    scf_algorithm  = diis :: str :: diis, diis_gdm, rca_diis
    thresh_diis_switch  = 4 :: int
    [method(eom-ccsd)]
    method = eom-ccsd :: str
    # number of EOM-CCSD singlet / triplet states Q-Chem solves for; must be
    # >= nstates. Extra roots are buffer states that help the Davidson solver
    # find the lowest ones; only the lowest nstates go to the dynamics.
    # (one kind at a time for now)
    ee_singlets = 0 :: int
    ee_triplets = 0 :: int
    cc_symmetry = false :: bool
    scf_algorithm  = diis_gdm :: str :: diis, diis_gdm, rca_diis
    cc_trans_prop = 2 :: int
    eom_davidson_convergence = 9 :: int
    scf_convergence = 8 :: int
    cc_convergence = 8 :: int
    [method(adc)]
    # ADC variant, e.g. adc(2), adc(2)-x, adc(3); simpler: give it directly
    # as method above, e.g. method = adc(3)
    method = adc(2) :: str
""" + _ADC_SETTINGS + "".join(
        f"    [method({variant})]\n" + _ADC_SETTINGS for variant in ADC_VARIANTS
    ) + """
    [spin_flip(true)]
    spin_flip = true :: bool :: [true]
    cis_s2_thresh = 120 :: int
    sts_mom = true :: bool :: true, false
    buffer_states = 1 :: int :: >1
    [spin_flip(false)]
    spin_flip = false :: bool :: [false]
    """

    tpl = tpl

    dc = dc

    bs = bs

    reader = QChemReader

    settings = {
        "set_iter": 150,
        "mem_static": 4000,
        "mem_total": 16000,
        "sym_ignore": "true",
        "input_bohr": True,
    }

    excited_state_settings = {
        "scf_convergence": 7,
        "cis_convergence": 6,
        "cis_n_roots": 3,
        "cis_singlets": True,
        "cis_triplets": False,
        "RPA": 0,
    }

    sf_fosc_excited_state_settings = {
        "sts_mom": True,
    }

    nonadiabatic_coupligs_settings = {
        "calc_nac": True,
    }

    wf_overlap_settings = {
        "wf_overlap_minsurf": 1,
        "dump_wf_overlap": 1,
    }

    runtime = [
        "jobtype",
    ]

    #
    implemented = [
        "energy",
        "gradient",
        "fosc",
        "transmom",
        "nacs",
        "wf_overlap",
        "sts_mom",
    ]

    def __init__(
        self,
        config,
        atomids,
        nstates,
        chg,
        mult,
        exe,
        nthreads,
        couplings,
        spin_flip,
        basis,
        method,
    ):
        self.molecule = Molecule(atomids, None)
        self.exe = exe
        self.nthreads = nthreads
        self.chg = chg
        if spin_flip.value == "true":
            self._sf_buffer_states = spin_flip["buffer_states"]
            self.cis_s2_thresh = spin_flip["cis_s2_thresh"]
            if mult != 3:
                print(f"Warning: Spin flip requested but Multiplicity == {mult} ")
        self.couplings = couplings
        self.mult = mult
        self.filename = "qchem.in"
        self.nstates = nstates
        self.reader._events["ExcitedStateInfo"].nmax = nstates - 1
        self._update_settings(config)

        if "QCSCRATCH" not in os.environ:
            raise SystemExit("To run Q-Chem, please specify QCSCRATCH")
        self.qcscratch = os.environ["QCSCRATCH"]
        self.method = config["method"]
        self.basis = basis
        self.icall = 0
        self.ncall = 0
        if self.couplings == "wf_overlap":
            self.wf_overlap_settings["wf_overlap_nsurf"] = nstates - 1
        rem_file = config["rem_file"]
        self.rem_file = None if str(rem_file).lower() in ("none", "") else rem_file
        # extra sections ($basis, $solvent, ...) from rem_file, see _setup_nacjob
        self._extra_sections = []
        self._method_name = str(getattr(self.method, "value", self.method))
        # adc(2), adc(2)-x, adc(3) and the older 'adc' all use the ADC code
        self._method_family = "adc" if self._method_name.startswith("adc") else (
            self._method_name
        )
        if self._method_family in self._nacjob_methods:
            self._setup_nacjob()

    def _update_settings(self, config):
        self.settings = {key: config[key] for key in self.settings}
        self.settings.update({"basis": config["basis"]})
        self.settings.update(
            {
                key: value
                for key, value in config["spin_flip"].items()
                if key != "buffer_states"
            }
        )
        self.settings.update({key: value for key, value in config["method"].items()})
        self.spin_flip = config["spin_flip"]["spin_flip"]
        self.sts_mom = config["spin_flip"]["sts_mom"]
        if self.spin_flip is True and self.couplings == "wf_overlap":
            self.settings["cis_s2_thresh"] = 300
        # for key, value in config['method'].items():
        #    self.settings[key] = value

    @classmethod
    def from_config(cls, config, atomids, nstates, nghost_states):
        return cls(
            config,
            atomids,
            nstates,
            config["chg"],
            config["mult"],
            config["exe"],
            config["nthreads"],
            config["couplings"],
            config["spin_flip"],
            config["basis"],
            config["method"],
        )

    def get(self, request):
        self.icall += 1
        # update coordinates
        self.molecule.crd = request.crd
        if self.method == "tddft":
            if self.spin_flip is True:
                return self.get_spinflip(request)

            if "gradient" in request:
                self._do_gradient(request)
            if "energy" in request:
                self._do_energy(request)
            if "nacs" in request:
                self._do_nacs(request)
            if "wf_overlap" in request:
                raise SystemExit("this is a bug")
                self._do_energy(request)
            return request
        elif self._method_family in self._nacjob_methods:
            return self._get_nacjob(request)
        raise ValueError("Do not know Method!!")

    # ------------------------------------------------------------------
    # EOM-CCSD and ADC: one calc_nac=2 job per geometry gives energies,
    # gradients of all states and all NACs; later requests at the same
    # geometry are answered from that job.
    # ------------------------------------------------------------------
    # config method -> (label for messages, output parser)
    _nacjob_methods = {
        "eom-ccsd": ("EOM-CCSD", parse_eomccsd_nac_output),
        "adc": ("ADC", parse_adc_nac_output),
    }
    # keywords PySurf sets itself for the calc_nac=2 job
    _nacjob_controlled = ("jobtype", "calc_nac", "input_bohr", "cc_state_to_opt")

    # PySurf settings left out of the calc_nac job: spin_flip is PySurf's
    # spin-flip TDDFT switch (not supported here; Q-Chem's default is false)
    _not_rem = ("spin_flip",)

    def _merge_nacjob_rem(self, label):
        """$rem = defaults (spp.inp) <- user's rem_file; returns (rem, source)."""
        rem, source = {}, {}
        for key, value in self.settings.items():
            key = key.lower()
            if key in self._not_rem or key in self._nacjob_controlled:
                continue
            rem[key], source[key] = value, "spp.inp/default"
        self._extra_sections = []
        if self.rem_file is not None:
            user_rem, self._extra_sections = read_qchem_file(self.rem_file)
            reserved = [key for key in user_rem if key in self._nacjob_controlled]
            if reserved:
                raise SystemExit(
                    f"{label}: {', '.join(reserved)} in {self.rem_file} is set by "
                    "PySurf for every step; remove it from the file"
                )
            for key, value in user_rem.items():
                rem[key], source[key] = value, self.rem_file
        return rem, source

    def _print_nacjob_rem(self, label, rem, source):
        width = max(len(key) for key in rem)
        vwidth = max(len(str(value)) for value in rem.values())
        print(f"{label}: Q-Chem $rem used at every step [where each value comes from]")
        for key, value in rem.items():
            print(f"    {key:{width}s}  {str(value):{vwidth}s}  [{source[key]}]")
        for section in self._extra_sections:
            print(f"    + {section.splitlines()[0].strip()} section from {self.rem_file}")

    def _setup_nacjob(self):
        label, self._nacjob_parser = self._nacjob_methods[self._method_family]
        self._nacjob_label = label
        rem, source = self._merge_nacjob_rem(label)

        def origin(key):
            return f" (from {source[key]})" if key in source else ""

        n_singlets = _rem_count(rem.pop("ee_singlets", 0))
        n_triplets = _rem_count(rem.pop("ee_triplets", 0))
        if n_singlets + n_triplets < self.nstates:
            raise SystemExit(
                f"{label}: ee_singlets ({n_singlets}{origin('ee_singlets')}) + "
                f"ee_triplets ({n_triplets}{origin('ee_triplets')}) must be at least "
                f"the number of states ({self.nstates})"
            )
        if n_singlets and n_triplets:
            raise SystemExit(
                f"{label}: singlets and triplets together are not supported yet: "
                f"ee_singlets = {n_singlets}{origin('ee_singlets')}, "
                f"ee_triplets = {n_triplets}{origin('ee_triplets')}; set one of them to 0"
            )
        if self._method_name == "eom-ccsd":
            if str(rem.get("cc_symmetry", "false")).lower() not in ("false", "0"):
                raise SystemExit(
                    f"EOM-CCSD: cc_symmetry must be false for NACs{origin('cc_symmetry')}"
                )
            fmt = "[{}]"
            required = {}
            rem.setdefault("method", "eom-ccsd")
        else:
            # ADC NACs need the excited-to-excited state properties and
            # all electrons correlated
            if str(rem.get("n_frozen_core", "0")).strip() != "0":
                raise SystemExit(
                    f"ADC: n_frozen_core must be 0 for NACs{origin('n_frozen_core')}"
                )
            if str(rem.get("sym_ignore", "true")).lower() not in ("true", "1"):
                raise SystemExit(f"ADC: sym_ignore must be true{origin('sym_ignore')}")
            fmt = "{}"
            required = {"n_frozen_core": 0, "adc_prop_es2es": "true", "sym_ignore": "true"}
            # method = adc(3) etc. gives the variant directly; the older
            # method = adc takes it from the inner 'method' setting
            variant = self._method_name if self._method_name != "adc" else "adc(2)"
            if "method" not in rem:
                rem["method"], source["method"] = variant, "spp.inp"
        source.setdefault("method", "default")
        if n_singlets:
            rem["ee_singlets"] = fmt.format(n_singlets)
        if n_triplets:
            rem["ee_triplets"] = fmt.format(n_triplets)
        required.update({"jobtype": "sp", "input_bohr": "true", "calc_nac": 2})
        for key, value in required.items():
            rem[key] = value
            source[key] = "set by PySurf"
        self._print_nacjob_rem(label, rem, source)
        self._nacjob_rem = rem
        # PySurf state index: singlets first, then triplets (Q-Chem's order)
        # Q-Chem returns all roots; PySurf keeps the lowest nstates, the rest
        # are buffer roots (energy-ordered, since only one spin kind is allowed)
        self._nacjob_states = [("singlets", k + 1) for k in range(n_singlets)] + [
            ("triplets", k + 1) for k in range(n_triplets)
        ]
        self._nacjob_nbuffer = len(self._nacjob_states) - self.nstates
        if self._nacjob_nbuffer:
            print(
                f"{label}: solving for {len(self._nacjob_states)} states, using the "
                f"lowest {self.nstates} ({self._nacjob_nbuffer} buffer state(s))"
            )
        self._nacjob_cache = None

    def _run_nacjob(self, crd):
        label = self._nacjob_label
        self._write_input(self.filename, self._nacjob_rem.items())
        output = self.submit(self.filename)
        res = self._nacjob_parser(output, self.molecule.natoms)
        if res["states"] != self._nacjob_states:
            raise SystemExit(
                f"{label}: expected states {self._nacjob_states}, "
                f"Q-Chem output has {res['states']}"
            )
        n = self.nstates
        used = self._nacjob_states[:n]
        if "converged" in res:  # ADC flags every root
            bad = [i + 1 for i, ok in enumerate(res["converged"]) if not ok]
            if any(i <= n for i in bad):
                raise SystemExit(f"{label}: state(s) {bad} not converged")
            if bad:
                print(f"{label}: buffer state(s) {bad} not converged (not used)")
        if isinstance(res["gradient"], dict):  # ADC: keyed by state label
            missing = [s for s in used if s not in res["gradient"]]
            if missing:
                raise SystemExit(f"{label}: gradients missing for states {missing}")
            gradient = [res["gradient"][s] for s in used]
        else:
            gradient = res["gradient"][:n]
        index = {state: i for i, state in enumerate(used)}
        nacs = {}
        for (a, b), d in res["nacs"].items():
            if a not in index or b not in index:  # pair involving a buffer root
                continue
            i, j = index[a], index[b]
            nacs[(i, j)] = d
            nacs[(j, i)] = -d
        if self.nstates > 1 and len(nacs) != self.nstates * (self.nstates - 1):
            raise SystemExit(f"{label}: NACs missing in the Q-Chem output")
        if self._nacjob_cache is not None and self.nstates > 1:
            nacs = self._align_nac_phases(nacs, self._nacjob_cache["nacs"])
        self._nacjob_cache = {
            "crd": np.array(crd, dtype=float, copy=True),
            "energy": list(res["energy"][:n]),
            "gradient": gradient,
            # buffer roots, kept to watch them approach the top used state
            "energy_buffer": list(res["energy"][n:]),
            "nacs": nacs,
        }

    def _align_nac_phases(self, nacs, nacs_prev):
        """Make the arbitrary state phases consistent with the previous step.

        Q-Chem fixes the sign of each EOM/ADC state independently at every
        geometry, so d_ij can flip sign between MD steps. We choose one sign
        s_i = +-1 per state (s_0 = +1) such that s_i s_j d_ij overlaps best
        with the previous step's d_ij, summed over all pairs, and apply it.
        Per-state signs keep all pairs mutually consistent.
        """
        n = self.nstates
        overlap = {}
        for i in range(n):
            for j in range(i + 1, n):
                a, b = nacs[(i, j)].ravel(), nacs_prev[(i, j)].ravel()
                norm = np.linalg.norm(a) * np.linalg.norm(b)
                overlap[(i, j)] = float(a @ b) / norm if norm > 0 else 0.0
        best, best_score = None, None
        for bits in range(2 ** (n - 1)):
            signs = [1] + [-1 if (bits >> k) & 1 else 1 for k in range(n - 1)]
            score = sum(signs[i] * signs[j] * ov for (i, j), ov in overlap.items())
            if best_score is None or score > best_score:
                best, best_score = signs, score
        if any(s < 0 for s in best):
            flipped = [i for i, s in enumerate(best) if s < 0]
            print(
                f"{self._nacjob_label}: NAC phase alignment flipped state(s) {flipped}"
            )
        self.nac_phase_signs = best
        return {(i, j): best[i] * best[j] * d for (i, j), d in nacs.items()}

    def _get_nacjob(self, request):
        crd = np.asarray(request.crd, dtype=float)
        cache = self._nacjob_cache
        if cache is None or cache["crd"].shape != crd.shape or not np.array_equal(
            cache["crd"], crd
        ):
            self._run_nacjob(crd)
            cache = self._nacjob_cache
        if "energy" in request:
            request.set("energy", list(cache["energy"]))
        if "gradient" in request:
            request.set(
                "gradient",
                {state: cache["gradient"][state].copy() for state in request.states},
            )
        if "nacs" in request:
            request.set(
                "nacs", {key: value.copy() for key, value in cache["nacs"].items()}
            )
        return request

    def get_spinflip(self, request):
        # basic scheme:
        # First compute energy to find the Ms=0 state
        # Then do all other calculations
        if self.couplings == "nacs":
            if "wf_overlap" in request:
                raise SystemExit("Cannot do wf_overlap calculations!")

        if request.same_crd is False:
            self.index = []
            self._do_sf_energy(request)

        if "gradient" in request:
            self._do_sf_gradient(request)

        if "nacs" in request:
            self._do_sf_nacs(request)

        return request

    def cou_states(self):
        y = ""
        for x in range(self.nstates):
            y = y + str(x) + " "
        return y

    def sf_cou_states(self, index):
        y = ""
        for x in index:
            y = y + str(x) + " "
        return y

    def _do_gradient(self, request):
        gradient = {}
        for state in request.states:
            if state == 0:
                gradient[state] = self._do_gs_gradient(request)
            else:
                gradient[state] = self._do_ex_gradient(request, state)
        request.set("gradient", gradient)

    def _do_sf_gradient(self, request):
        gradient = {}
        for state in request.states:
            gradient[state] = self._do_sf_ex_gradient(request, self.index[state] + 1)
        request.set("gradient", gradient)

    def ov_matrix(self):
        ov_states = self.nstates - 1
        save = open("save", "r+")
        for line in save:
            if "QCFILEPREF:" in line:
                path = line.split()[-1]
        out = path + "/398.0"
        file_id = open(out, "rb")
        w = np.fromfile(file_id)
        w = w.reshape(int(ov_states), int(ov_states))
        w = np.pad(w, (1, 0))  # adding zeros for the coupling with the ground state
        # np.set_printoptions(precision=2)
        return w

    def basis_gen(self):
        file = open("basis_gen.ini", "r")
        for line in file:
            if "costum_basis" in line:
                w = file.read()
        file.close()
        return w

    def _do_sf_energy(self, request):
        settings = UpdatableDict(self.settings, self.excited_state_settings)
        #
        if self.couplings == "wf_overlap":
            if self.icall == 1:
                settings["dump_wf_overlap"] = 1
            else:
                settings["scf_guess"] = "read"
                settings["dump_wf_overlap"] = 2
            settings["wf_overlap_minsurf"] = self.wf_overlap_settings[
                "wf_overlap_minsurf"
            ]
            settings["wf_overlap_nsurf"] = self.nstates + self._sf_buffer_states
        else:
            if self.icall != 1:
                settings["scf_guess"] = "read"
        settings["jobtype"] = "sp"
        #
        settings["cis_n_roots"] = self.nstates + self._sf_buffer_states

        #
        if "sts_mom" in request or "fosc" in request:
            settings = UpdatableDict(settings, self.sf_fosc_excited_state_settings)
        self._write_input(self.filename, settings.items())
        output = self.submit_save(self.filename, "pysurf.energy")
        # read excited state energies
        out = self.reader(output, ["Sf_ExcitedState"])
        s2_threshold = float(self.cis_s2_thresh / 100)
        # remove the Ms=0 Triplett states
        self.index = [i for i, s in enumerate(out["SF_S_2"]) if s[0] < s2_threshold]
        sf_ene = [out["ExcitedState"][idx] for idx in self.index]
        #
        if int(self.nstates - len(self.index)) == 0:
            self.ntriples = 1  # one triple state
            if not isinstance(sf_ene, list):
                outst = [sf_ene]
            else:
                outst = [en[0] for en in sf_ene]
            request.set("energy", outst)
        elif int(self.nstates - len(self.index)) < 0:
            self.ntriples = 0  # zero triple states
            if not isinstance(sf_ene, list):
                outst = [sf_ene]
            else:
                outst = [en[0] for en in sf_ene]
            request.set("energy", outst[: self.nstates])
        else:
            raise SystemExit(
                "High spin contamination in more than one electronic states"
            )

        if "fosc" in request:
            sf_out = self.reader(
                output, ["Sf_Fosc"], {"nstates": self.nstates + self._sf_buffer_states}
            )
            sf_combs = [i for i in list(combinations(self.index, 2))[: len(sf_ene) - 1]]
            sf_combs = np.array(sf_combs)
            sf_osc = [sf_out["Sf_Fosc"][0][i + 1, j + 1] for i, j in sf_combs]
            if not isinstance(sf_osc, list):
                outfosc = [0.0] + [value for value in sf_osc]
            else:
                outfosc = [0.0] + sf_osc
            request.set("fosc", outfosc)

        if "sts_mom" in request:
            sf_out = self.reader(
                output, ["Sf_Fosc"], {"nstates": self.nstates + self._sf_buffer_states}
            )
            sf_out = sf_out["Sf_Fosc"]

            sf_combs = list(combinations(self.index, 2))
            sts_mom = np.zeros((self.nstates, self.nstates), dtype=float)
            for i, j in sf_combs:
                ii, ij = self.index.index(i), self.index.index(j)
                if ii < self.nstates and ij < self.nstates:
                    sts_mom[ii, ij] = sf_out[0][i + 1, j + 1]
                    sts_mom[ij, ii] = sts_mom[ii, ij]
            request.set("sts_mom", sts_mom)

        if "transmom" in request:
            if not isinstance(out["transmom"], list):
                outtransmom = [0.0] + [out["transmom"]]
            else:
                outtransmom = [0.0] + out["transmom"]
            request.set("transmom", outtransmom)

        if "wf_overlap" in request:
            wf_ov = self._read_wf_overlap(output, settings["cis_n_roots"])
            request.set("wf_overlap", wf_ov)

    def _read_wf_overlap(self, output, nstates):
        result = self.reader(output, ["CISWFOverlap"], {"nstates": nstates})
        ov = result["CISWFOverlap"]
        res = []
        for i in range(self.nstates):
            line = ov[self.index[i]]
            res.append([line[self.index[j]] for j in range(self.nstates)])
        return np.array(res)

    def _do_energy(self, request):
        if self.couplings in ("nacs", "semi_coup"):
            settings = UpdatableDict(self.settings, self.excited_state_settings)
            settings["jobtype"] = "sp"
            if self.spin_flip != True:
                settings["cis_n_roots"] = self.nstates - 1
                self._write_input(self.filename, settings.items())
                output = self.submit(self.filename)
                out = self.reader(output, ["SCFEnergy", "ExcitedStateInfo"])
                if not isinstance(out["ExcitedState"], list):
                    outst = [out["ExcitedState"]]
                else:
                    outst = [en[0] for en in out["ExcitedState"]]
                request.set("energy", [self._scf_energy(output, out)] + outst)
                if "fosc" in request:
                    if not isinstance(out["fosc"], list):
                        outfosc = [0.0] + out["fosc"]
                    else:
                        outfosc = [0.0] + [value[0] for value in out["fosc"]]
                    request.set("fosc", outfosc)
            else:
                settings["cis_n_roots"] = self.nstates + 1
                if self.sts_mom == True:
                    settings = UpdatableDict(
                        settings, self.sf_fosc_excited_state_settings
                    )
                self._write_input(self.filename, settings.items())
                output = self.submit(self.filename)
                out = self.reader(output, ["Sf_ExcitedState"])
                s2_threshold = float(self.cis_s2_thresh / 100)
                self.index = [
                    i for i, s in enumerate(out["SF_S_2"]) if s[0] < s2_threshold
                ]
                sf_ene = [out["ExcitedState"][idx] for idx in self.index]
                if int(self.nstates - len(self.index)) == 0:
                    self.ntriples = 1  # one triple state
                    if not isinstance(sf_ene, list):
                        outst = [sf_ene]
                    else:
                        outst = [en[0] for en in sf_ene]
                    request.set("energy", outst)
                elif int(self.nstates - len(self.index)) < 0:
                    self.ntriples = 0  # zero triple states
                    if not isinstance(sf_ene, list):
                        outst = [sf_ene]
                    else:
                        outst = [en[0] for en in sf_ene]
                    request.set("energy", outst[: self.nstates])
                else:
                    raise SystemExit(
                        "High spin contamination in more than one electronic states"
                    )
                    # self.nstates = self.nstates + 1
                if "fosc" in request:
                    sf_out = self.reader(
                        output, ["Sf_Fosc"], {"nstates": self.nstates + 1}
                    )
                    sf_combs = [
                        i for i in list(combinations(self.index, 2))[: len(sf_ene) - 1]
                    ]
                    sf_combs = np.array(sf_combs)
                    sf_osc = [sf_out["Sf_Fosc"][0][i + 1, j + 1] for i, j in sf_combs]
                    if not isinstance(sf_osc, list):
                        outfosc = [0.0] + [value for value in sf_osc]
                    else:
                        outfosc = [0.0] + sf_osc
                    request.set("fosc", outfosc)

        elif self.couplings == "wf_overlap":
            settings = UpdatableDict(
                self.settings, self.excited_state_settings, self.wf_overlap_settings
            )
            settings["jobtype"] = "sp"
            settings["cis_n_roots"] = self.nstates
            settings["wf_overlap_nsurf"] = self.nstates - 1
            self._write_input(self.filename, settings.items())
            output = self.submit_save(self.filename)
            out = self.reader(output, ["SCFEnergy", "ExcitedStateInfo"])
            if not isinstance(out["ExcitedState"], list):
                outst = [out["ExcitedState"]]
            else:
                outst = [en[0] for en in out["ExcitedState"]]
            request.set("energy", [out["SCFEnergy"][0]] + outst)
        if "transmom" in request:
            if not isinstance(out["transmom"], list):
                outtransmom = [0.0] + [out["transmom"]]
            else:
                outtransmom = [0.0] + out["transmom"]
            request.set("transmom", outtransmom)
        if "wf_overlap" in request:
            wf_ov = self.ov_matrix()
            request.set("wf_overlap", wf_ov)

    def _scf_energy(self, output, out):
        """Ground-state energy; newer Q-Chem builds print only
        'Total energy = ...' instead of '... in the final basis set ='."""
        if out["SCFEnergy"] is not None:
            return out["SCFEnergy"][0]
        short = self.reader(output, ["SCFEnergyShort"])["SCFEnergyShort"]
        if short is None:
            raise SystemExit(f"Q-Chem: no ground-state energy found in {output}")
        return short[0] if isinstance(short, (list, tuple)) else short

    def _do_gs_gradient(self, request):
        settings = UpdatableDict(self.settings)
        settings["jobtype"] = "force"
        self._write_input(self.filename, settings.items())
        output = self.submit(self.filename)
        out = self.reader(output, ["SCFGradient"], {"natoms": self.molecule.natoms})
        return out["SCFGradient"]

    def _do_ex_gradient(self, request, state):
        settings = UpdatableDict(self.settings, self.excited_state_settings)
        settings["jobtype"] = "force"
        settings["CIS_STATE_DERIV"] = state
        settings["cis_n_roots"] = self.nstates
        self._write_input(self.filename, settings.items())
        output = self.submit(self.filename)
        out = self.reader(output, ["CisGradient"], {"natoms": self.molecule.natoms})
        return out["CisGradient"]

    def _do_sf_ex_gradient(self, request, state):
        settings = UpdatableDict(self.settings, self.excited_state_settings)
        settings["scf_guess"] = "read"
        settings["jobtype"] = "force"
        settings["CIS_STATE_DERIV"] = state
        settings["cis_s2_thresh"] = self.cis_s2_thresh
        settings["cis_n_roots"] = self.nstates + self._sf_buffer_states
        self._write_input(self.filename, settings.items())
        #
        path = os.path.join(self.qcscratch, "pysurf.gradient")
        energy_path = os.path.join(self.qcscratch, "pysurf.energy")
        if not os.path.exists(energy_path):
            raise SystemExit(
                "SF-Energy calculation has to be executed before a Gradient call!"
            )
        copy_dir(energy_path, path, remove=True)

        # if os.path.exists(path):
        #    shutil.rmtree(path)
        # if not os.path.exists(energy_path):
        #    raise SystemExit("SF-Energy calculation has to be executed before a Gradient call!")
        #
        # shutil.copytree(energy_path, path)
        #
        output = self.submit_save(self.filename, "pysurf.gradient")
        out = self.reader(output, ["CisGradient"], {"natoms": self.molecule.natoms})
        return out["CisGradient"]

    def _do_nacs(self, request):
        settings = UpdatableDict(
            self.settings,
            self.excited_state_settings,
            self.nonadiabatic_coupligs_settings,
        )
        settings["cis_der_numstate"] = self.nstates
        self._write_input_nacs(self.filename, settings.items())
        output = self.submit(self.filename)
        out = self.reader(
            output,
            ["nacs", "NACouplingGEx", "NACouplingEx"],
            {"natoms": self.molecule.natoms},
        )
        if not isinstance(out["NACouplingGEx"][0][0], list):
            nac_g = [out["NACouplingGEx"]]
        else:
            nac_g = out["NACouplingGEx"]
        if not isinstance(out["NACouplingEx"][0][0], list):
            nac_ex = [out["NACouplingEx"]]
        else:
            nac_ex = out["NACouplingEx"]
        nac_t = nac_g + nac_ex
        nacs = {}
        leng = int(self.nstates * (self.nstates - 1) / 2)
        if self.nstates > 2:
            for i in range(leng):
                nacs.update(
                    {(out["nacs"][i][0], out["nacs"][i][1]): np.array(nac_t[i])}
                )
                nacs.update(
                    {(out["nacs"][i][1], out["nacs"][i][0]): -np.array(nac_t[i])}
                )
            request.set("nacs", nacs)
        elif self.nstates == 2:
            nacs.update({(out["nacs"][0][0], out["nacs"][0][1]): np.array(nac_t[0])})
            nacs.update({(out["nacs"][0][1], out["nacs"][0][0]): -np.array(nac_t[0])})
            request.set("nacs", nacs)
        else:
            raise SystemExit("The number of states must be higher than 1")

    def _do_sf_nacs(self, request):
        settings = UpdatableDict(
            self.settings,
            self.excited_state_settings,
            self.nonadiabatic_coupligs_settings,
        )
        settings["cis_der_numstate"] = self.nstates
        settings["cis_n_roots"] = self.nstates + self._sf_buffer_states
        settings["cis_s2_thresh"] = self.cis_s2_thresh
        self._write_input_sf_nacs(self.filename, settings.items())

        #
        path = os.path.join(self.qcscratch, "pysurf.nacs")
        energy_path = os.path.join(self.qcscratch, "pysurf.energy")
        if not os.path.exists(energy_path):
            raise SystemExit(
                "SF-Energy calculation has to be executed before a NACscall!"
            )
        copy_dir(energy_path, path, remove=True)
        # path = os.path.join(self.qcscratch, 'pysurf.nacs')
        # if os.path.exists(path):
        #    shutil.rmtree(path)
        # energy_path = os.path.join(self.qcscratch, 'pysurf.energy')
        # if not os.path.exists(energy_path):
        #    raise SystemExit("SF-Energy calculation has to be executed before a NACs call!")
        #
        shutil.copytree(energy_path, path)

        output = self.submit_save(self.filename, "pysurf.nacs")

        out = self.reader(
            output, ["nacs", "NACouplingSFEx"], {"natoms": self.molecule.natoms}
        )
        if not isinstance(out["NACouplingSFEx"][0][0], list):
            nac_sfex = [out["NACouplingSFEx"]]
        else:
            nac_sfex = out["NACouplingSFEx"]
        sf_range = []
        for i in range(self.nstates):
            for j in range(self.nstates):
                if i < j:
                    sf_range.append([i, j])
        nacs = {}
        leng = int(self.nstates * (self.nstates - 1) / 2)
        if self.nstates > 2:
            for i in range(leng):
                nacs.update({(sf_range[i][0], sf_range[i][1]): np.array(nac_sfex[i])})
                nacs.update({(sf_range[i][1], sf_range[i][0]): -np.array(nac_sfex[i])})
            request.set("nacs", nacs)
        elif self.nstates == 2:
            nacs.update({(sf_range[0][0], sf_range[0][1]): np.array(nac_sfex[0])})
            nacs.update({(sf_range[0][1], sf_range[0][0]): -np.array(nac_sfex[0])})
            request.set("nacs", nacs)
        else:
            raise SystemExit("The number of states must be higher than 1")

    def _write_input(self, filename, remsection):
        """write input file for qchem"""
        with open(filename, "w") as f:
            f.write(
                self.tpl.render(
                    chg=self.chg,
                    mult=self.mult,
                    mol=self.molecule,
                    remsection=remsection,
                )
            )
            for section in getattr(self, "_extra_sections", ()):
                f.write("\n" + section + "\n")
            if self.basis == "gen":
                basis_set = self.basis_gen()
                f.write(self.bs.render(basis_set=basis_set))

    def _write_input_nacs(self, filename, remsection):
        """write input file for qchem when nacs are required"""
        with open(filename, "w") as f:
            f.write(
                self.tpl.render(
                    chg=self.chg,
                    mult=self.mult,
                    mol=self.molecule,
                    remsection=remsection,
                )
            )
            coupled = self.cou_states()
            f.write(self.dc.render(coupled=coupled))
            if self.basis == "gen":
                basis_set = self.basis_gen()
                f.write(self.bs.render(basis_set=basis_set))

    def _write_input_sf_nacs(self, filename, remsection):
        """write input file for qchem when nacs are required"""
        with open(filename, "w") as f:
            f.write(
                self.tpl.render(
                    chg=self.chg,
                    mult=self.mult,
                    mol=self.molecule,
                    remsection=remsection,
                )
            )
            #
            index = [i + 1 for i in self.index[: self.nstates]]
            coupled = self.sf_cou_states(index)
            f.write(self.dc.render(coupled=coupled))
            if self.basis == "gen":
                basis_set = self.basis_gen()
                f.write(self.bs.render(basis_set=basis_set))

    def _increase_submit(self):
        self.ncall += 1
        print(f"Q-Chem got called for the {self.ncall}s time")

    def submit(self, filename):
        self._increase_submit()
        output = filename + ".out"
        cmd = f"{self.exe} -nt {self.nthreads} {filename} > {output}"
        os.system(cmd)
        return output

    def submit_save(self, filename, save_file):
        self._increase_submit()
        output = filename + ".out"
        cmd = f"{self.exe} -save -nt {self.nthreads} {filename} {output} {save_file} > save"
        os.system(cmd)
        return output


# if __name__=='__main__':
#    atomids = ["Cl","H"]
#    molecule = Molecule(atomids, None)
#    #print(molecule.natoms)
#    #out = QChemReader("qchem.out",["nacs","NACouplingGEx","NACouplingEx"],{"natoms":2})
#    #out = QChemReader("sf_1_3_4_nac_HCL.out",["nacs","NACouplingSFEx"],{"natoms":2})
#    #out = QChemReader("qchem.out",["NACouplingGEx","NACouplingEx"],{"natoms":2})
#    #out = QChemReader("sf_force_HCl.out",['Sf_ExcitedState'],{'natoms': molecule.natoms})
#    out = QChemReader("nac_he3.out",['NACouplingEOMCCSD'],{'natoms': molecule.natoms})
#    #out = QChemReader("force_HCl.out",['SCFEnergy', 'ExcitedStateInfo'],{'natoms': molecule.natoms})
#    #out = QChemReader("force_HCl.out",["CisGradient"],{'natoms': 2})
#    #out = QChem.from_questions(atomids, nstates = 5, config = "test_1.inp")
#    #out.submit_save("water_8.inp")
#    #out = QChemReader("sf_force_HCl.out",['SCFEnergy', 'ExcitedStateInfo'],{'natoms': molecule.natoms})
#    #out = QChemReader("sf_force_HCl.out",["ExcitedState"],{'natoms': molecule.natoms})
#    #out = QChemReader("sf_force_HCl.out",["ExcitedStateInfo"],{'natoms': molecule.natoms})
#    #print(out.basis)
#    #print(out.spin_flip)
#    #print(out['ExcitedState'])
#    #print(out['SF_S_2'])
#    #print(out['nacs'])
#    #print(out['NACouplingEx'])
#    #print(out['NACouplingGEx'])
#    print(out['NACouplingEOMCCSD'])
#    #res = out.ov_matrix()
#    #print(res)
#    #print(out["nacs"],out["NACouplingGEx"][0],out["NACouplingEx"][2])
#    #print(out["NACouplingGEx"],out["NACouplingEx"])
#    #print(out["CisGradient"])
