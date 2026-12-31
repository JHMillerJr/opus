#!/bin/bash -l
#SBATCH --job-name=generate
#SBATCH --output=out_files/slurm-%j.out
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64g
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=mill9614@umn.edu

#> copy to batch_files/, then submit from opus/batch_files/

#> opus root
cd "$SLURM_SUBMIT_DIR"
[ -d modules ] || cd ..

#> environment
module load python3
source activate millcpu

#> one thread per worker
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

#> run settings
NUMGALS=10000   # detected quads
BATCH=1000      # quads per batch
SEED=42         # master seed
FOLDER=main     # data folder

#> generating (batches in parallel on this node)
python -u -c "
import generate
generate.gen_batches(numGals=$NUMGALS, batchSize=$BATCH, seed=$SEED, folder='$FOLDER',
                     workers=$SLURM_CPUS_PER_TASK,
                     red_func='qso', m_lim=24.9)
"
