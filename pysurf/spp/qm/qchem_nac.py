"""Q-Chem EOM-CCSD and ADC for nonadiabatic dynamics.

One calc_nac = 2 job per geometry gives the energies and gradients of all
states and the couplings between them. This module holds the output parsers,
the reader for the user's $rem file and NacJobMixin, which QChem inherits.
"""
import re

import numpy as np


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


class NacJobMixin:
    """EOM-CCSD / ADC part of the QChem interface (see module docstring)."""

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

    # ADC: values left out of $rem because they change nothing (set_iter) or
    # are what Q-Chem uses anyway; other values given by the user are written
    _adc_redundant = {"set_iter": 150, "scf_convergence": 8}

    def _merge_nacjob_rem(self, label):
        """$rem = defaults (spp.inp) <- user's rem_file; returns (rem, source)."""
        rem, source = {}, {}
        for key, value in self.settings.items():
            key = key.lower()
            if key in self._not_rem or key in self._nacjob_controlled:
                continue
            if self._method_family == "adc" and self._adc_redundant.get(key) == value:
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
        # calc_nac = 2 gradients are wrong with Cartesian d functions, which are
        # Q-Chem's default for Pople basis sets such as 6-31G* (the cc-pVXZ
        # sets are spherical anyway)
        if "purecart" not in rem:
            if not str(rem["basis"]).lower().startswith(("cc-", "aug-cc-")):
                rem["purecart"], source["purecart"] = 1111, "PySurf default"
        elif "2" in str(rem["purecart"]):
            raise SystemExit(
                f"{label}: purecart must be 1111 (spherical functions): the gradients "
                f"are wrong with Cartesian d functions{origin('purecart')}"
            )
        if n_singlets:
            rem["ee_singlets"] = fmt.format(n_singlets)
        if n_triplets:
            rem["ee_triplets"] = fmt.format(n_triplets)
        required.update({"jobtype": "sp", "input_bohr": "true", "calc_nac": 2})
        for key, value in required.items():
            rem[key] = value
            source[key] = "set by PySurf"
        self._print_nacjob_rem(label, rem, source)
        self._nacjob_rem, self._nacjob_source = rem, source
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
