#> name: retrain_prior.ps1
#> descrp: retrains andata on the opus priors (half 'red', half qso redshifts) on this desktop: training set
#>         (8 of the 12 cores), network (gpu if torch sees it), normalization table, accuracy test
#> usage:  powershell -ExecutionPolicy Bypass -File "C:\Users\mille\Desktop\Research\+projects\opus\modules\andata\retrain_prior.ps1"

$ErrorActionPreference = 'Stop'

#> opus root
Set-Location 'C:\Users\mille\Desktop\Research\+projects\opus'

#> python in the andata env (unbuffered)
function run_py { conda run --no-capture-output -n andata python -u @args; if ($LASTEXITCODE) { throw "python exited with $LASTEXITCODE" } }

#> checking packages + gpu
run_py -c "import torch, colossus, shapely, pyarrow; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())"

#> training set: 500 chunks + 2 test chunks, one thread per worker
$env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'; $env:OPENBLAS_NUM_THREADS = '1'
run_py modules/andata/train.py --prior --set-only --nchunk 500 --workers 8

#> network + normalization table (cpu fallback on 8 threads)
$env:OMP_NUM_THREADS = '8'; $env:MKL_NUM_THREADS = '8'; $env:OPENBLAS_NUM_THREADS = '8'
run_py modules/andata/train.py --prior --fit-only --weights andata_6x256_prior

#> accuracy on the test chunks, selected population, timing
run_py modules/andata/evaluate.py --workers 8 --weights andata_6x256_prior
