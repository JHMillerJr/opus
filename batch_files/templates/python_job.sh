#!/bin/bash -l
#SBATCH --job-name=python_job
#SBATCH --output=out_files/slurm-%j.out
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16g
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=mill9614@umn.edu

#> copy to batch_files/, then submit from opus/batch_files/

#> opus root
cd "$SLURM_SUBMIT_DIR"
[ -d modules ] || cd ..

#> environment
module load python3
source activate millcpu

#> script + arguments (path from opus/)
python -u path/to/script.py --arg value
