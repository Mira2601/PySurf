#!/bin/bash
#SBATCH --job-name=eom_ref
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16g
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
#
# Usage:  sbatch run_reference.sh record     (first time, with the original qchem.py)
#         sbatch run_reference.sh compare    (after changing qchem.py)

export QC=$HOME/nac_adc_branch
export QCAUX=$HOME/qcaux
export QCSCRATCH=/scratch/$USER/$SLURM_JOBID
mkdir -p $QCSCRATCH
export PATH=$PATH:$QC/bin:$QC/bin/perl

export PYTHONPATH=$HOME/pysurf_pydeps:$HOME/PySurf

cd $SLURM_SUBMIT_DIR
python3 reference_test.py ${1:-compare}
status=$?

rm -rf $QCSCRATCH
exit $status
