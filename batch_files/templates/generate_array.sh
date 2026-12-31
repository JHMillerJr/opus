#!/bin/bash -l
#SBATCH --job-name=generate_array
#SBATCH --array=0-15
#SBATCH --output=out_files/slurm-%A_%a.out
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64g
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=mill9614@umn.edu

#> copy to batch_files/, then submit from opus/batch_files/
#> keep --array=0-(N-1): task j runs batches j*C ... j*C + C - 1

#> opus root
cd "$SLURM_SUBMIT_DIR"
[ -d modules ] || cd ..

#> environment
module load python3
source activate millcpu

#> one thread per worker
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

#> run settings (same for every task)
BATCH=2000      # quads per batch
SEED=42         # master seed
FOLDER=main     # data folder

#> this task's batches
C=$SLURM_CPUS_PER_TASK
NUMGALS=$(( SLURM_ARRAY_TASK_COUNT * C * BATCH ))   # quads in the whole array
FIRST=$(( SLURM_ARRAY_TASK_ID * C ))

#> generating
python -u -c "
import generate
generate.gen_batches(numGals=$NUMGALS, batchSize=$BATCH, seed=$SEED, folder='$FOLDER',
                     ibatch=list(range($FIRST, $FIRST + $C)), workers=$C,
                     red_func='qso', m_lim=24.9)
"
