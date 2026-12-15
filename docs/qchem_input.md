# Surface hopping with Q-Chem from one input file

`pysurf-qchem` sets up a complete surface hopping run from one text file:
optimisation and frequencies, Wigner sampling, and one trajectory per sampled
geometry. Energies, gradients and nonadiabatic couplings come from Q-Chem, with
ADC(2) or EOM-CCSD, either at every step (direct dynamics) or once, to build a
linear vibronic coupling (LVC) model.

## Requirements

- A cluster with Slurm.
- A Q-Chem build that provides `calc_nac 2` for ADC(2) and EOM-CCSD.
- Python 3.9 or newer with `pycolt`, `qctools`, `netcdf4`, `numpy`, `scipy` and
  `jinja2`. If `~/pysurf_pydeps` exists, packages are taken from there; set
  `PYSURF_DEPS` to use another folder. PySurf itself need not be installed.

Make the command available once, with the path of your checkout:

    echo 'alias pysurf-qchem=/path/to/PySurf/bin/pysurf-qchem' >> ~/.bashrc
    source ~/.bashrc

## Run

    pysurf-qchem template -o water.in     # sample input (water); add eom-ccsd for that method
    # edit water.in
    pysurf-qchem check water.in           # optional: show the settings, write nothing
    pysurf-qchem setup water.in           # check the input and write water_run/
    bash water_run/submit.sh              # submit to Slurm

For a first test set `time_fs 2` and `n_trajectories 2`.

`setup` never overwrites an existing folder; use `-d other_folder` for a second
run. `example_step.in` in the run folder shows the Q-Chem input of one step.

## Input file

    $molecule                  ! charge multiplicity, then xyz in Angstrom
    0 1
    O    0.000000    0.000000    0.117300
    H    0.000000    0.757200   -0.469200
    H    0.000000   -0.757200   -0.469200
    $end

    $rem                       ! any Q-Chem keyword can be added here
    method           adc(2)    ! adc(2) or eom-ccsd
    basis            cc-pvdz
    ee_singlets      4         ! number of singlets
    ee_triplets      0         ! number of triplets
    $end

    $dynamics
    initial_state    S3        ! S1, S2, ... or T1, T2, ...
    time_fs          120
    n_trajectories   100
    $end

- **Number of states:** one of `ee_singlets` and `ee_triplets` must be 0. The
  highest state is only a buffer, so `ee_singlets 4` runs on S1, S2 and S3.
  With only two states both are used. `active_states` in `$dynamics` changes this.
- **Keywords set by PySurf:** `jobtype`, `calc_nac` and `input_bohr` must not be
  given. For ADC, `n_frozen_core`, `adc_prop_es2es` and `sym_ignore` are fixed too.
- **Other sections:** `$basis`, `$aux_basis`, `$ecp`, `$solvent`, `$pcm` and `$smx`
  are copied into the Q-Chem input of every step.

### LVC model instead of direct dynamics

Add one line to `$dynamics`; everything else stays the same:

    model            lvc

Q-Chem then runs only at the ground-state minimum: one job for the excited states
and one for the ground-state gradient (MP2 for ADC(2), CCSD for EOM-CCSD). The
trajectories run on the model, all in one Slurm job, which takes minutes.

- **`initial_state S3`** means the state with S3 character *at the minimum*. Each
  trajectory starts in the adiabatic state most similar to it at its own geometry,
  which can be S2. `lvc_summary.txt` lists how many start in each state.
- **Compare states by character, not by number.** ADC(2) and EOM-CCSD can order
  them differently (in pyrazine/6-31G* S2 and S3 are swapped).
- **Frequencies** use the basis of `$rem`. With your own `modes` file you have to
  make sure yourself that it fits.
- **Use it for rigid molecules only.** The model cannot describe bond breaking or
  large rotations.
- If `2_run.sh` stops early, submit it again: finished trajectories are kept.

### Optional settings

`pysurf-qchem template --full -o full.in` lists all settings with their defaults.
Copy the lines you need into the same section of your file. The most useful are:

| Section | Setting | Default |
|---|---|---|
| `$dynamics` | `model`: `direct` or `lvc` | direct |
| `$dynamics` | `dt_fs` | 0.5 |
| `$dynamics` | `decoherence` | EDC |
| `$sampling` | `modes`: `run`, or a molden file with the normal modes | run |
| `$sampling` | `seed`: makes the sampling reproducible | not set |
| `$rem_freq` | `method`, `basis` for optimisation and frequencies | mp2, cc-pvdz |
| `$slurm` | `partition`, `cpus`, `mem` (per trajectory) | epyc9, 16, 64g |
| `$slurm` | `max_running`: trajectories at the same time | 10 |
| `$slurm` | `qc`, `qcaux`: Q-Chem paths | `$HOME/nac_adc_branch`, `$HOME/qcaux` |
| `$slurm` | `scratch` | `/scratch/$USER` |

On another account or cluster, set at least `partition`, `qc`, `qcaux` and `scratch`.

## Results

| File in the run folder | Content |
|---|---|
| `summary.txt` | settings of the run and the final `$rem` |
| `prop/traj_*/gen_results.out` | energies, hopping and current state at every step |
| `prop/traj_*/results.db` | full data (netCDF) |
| `prop/traj_*/run.log` | messages; look here if a trajectory stopped |
| `lvc.ini`, `lvc_summary.txt` | LVC only: model parameters and their overview |
| `lvc_point/` | LVC only: the two Q-Chem jobs |
| `slurm/` | Slurm output; `prepare-*.out` if no trajectories were started |

States are numbered from 0 in these files: 0 is S1 (or T1), 1 is S2, and so on.

## Limits

- The ground state is not part of the dynamics, so decay to S0 is not described.
- Singlets and triplets cannot be mixed (no spin-orbit coupling).
- ADC(2)-x and ADC(3) are switched off: their `calc_nac 2` gradients are wrong
  from the second state on.
- The reference must be a closed shell (multiplicity 1).
- Check the total energy in `gen_results.out` with a few short trajectories before
  a long run. Near state crossings a smaller `dt_fs` may be needed.
- Do not change the PySurf checkout while runs are going; they import it.
