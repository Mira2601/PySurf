from collections.abc import MutableMapping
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
from .qchem_nac import (  # noqa: F401 (parsers re-exported)
    NacJobMixin,
    parse_adc_nac_output,
    parse_eomccsd_nac_output,
    read_qchem_file,
    read_rem_file,
)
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


class QChem(NacJobMixin, AbinitioBase):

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
