#> name: shmf_test.py
#> author: John Miller Jr
#> descrp: averages subhalo mass fraction for various sigma_sub values

""" #> IMPORTS =======================
================================== """

#> standard imports
import os
import sys

#> one thread per process when running in parallel (before numpy)
if '--nproc' in sys.argv:
    os.environ['OMP_NUM_THREADS']      = '1'
    os.environ['MKL_NUM_THREADS']      = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
import scipy as sp

#> adding opus path
sys.path.insert(0, '../opus')

#> modules
import generate
from modules.units import u; u=u()


""" #> DEFAULT =======================
================================== """

#> returns default paramRanges
def default():
    
    #> imports
    import params
    import modules.radialprof as radialprof
    from copy import deepcopy
    
    #> getting galProfs
    galProf = generate.galProfiles(nfw=True, hern=True, mult=[], ex=False, subh=True)
    
    #> getting initial param dict
    paramRanges = params.toggleParams(galProf)
    
    #> setting nfw default values
    paramRanges['nfw'][0]['logmass']['init']          = 13.2
    paramRanges['nfw'][0]['concentration']['init'] = 7
    paramRanges['nfw'][0]['axisrat']['init']       = 0.7
    paramRanges['nfw'][0]['theta']['init']         = 0.0
    
    #> setting hern default values
    paramRanges['hern'][0]['logmass']['init']         = 11.3
    paramRanges['hern'][0]['effrad']['init']       = 5
    paramRanges['hern'][0]['axisrat']['init']      = 'p01'
    paramRanges['hern'][0]['theta']['init']        = 0.0
    
    #> base einstein radius (main lens only)
    base = deepcopy(paramRanges)
    base['subh'][0]['add'] = False
    bprof = params.bprofiles(1, base)[0]
    _, ER = radialprof.mass_within(bprof, radius='ER', return_ER=True) # arcsec
    
    #> subhalo cone diameter
    paramRanges['subh'][0]['cone_opening_angle_arcsec'] = paramRanges['subh'][0]['cone_opening_angle_ER'] * ER # arcsec
    
    return paramRanges


""" #> INC ===========================
================================== """

#> one realization --> (bin, realization, shmf)
def one_real(paramRanges, i, j, seed, nph):
    
    #> imports
    import params
    import modules.radialprof as radialprof
    
    #> one realization (main lens + subhalos)
    bprof = params.bprofiles(1, paramRanges, seed=seed)[0]
    
    #> subhalo mass fraction within the einstein radius
    return i, j, radialprof.subhalo_mass_frac(bprof, radius='ER', nph=nph)['shmf']


#> increments sigma_sub and averages shmf
def inc(ssmin, ssmax, bins, numReal, **kwargs):
    
    #> imports
    from copy import deepcopy
    
    #> unpacking kwargs
    seed  = kwargs.get('seed', 42)    # base seed
    nph   = kwargs.get('nph', 50)     # half pixel grid width
    nproc = kwargs.get('nproc', 1)    # number of processes
    
    #> getting default values of main lens
    paramRanges = default()
    
    #> bin points 
    points = np.linspace(ssmin, ssmax, bins)
    
    #> subhalo mass fractions
    shmf = np.zeros((bins, numReal))
    
    #> jobs (one per realization per sigma_sub)
    jobs = []
    for i, sigma_sub in enumerate(points):
        
        #> skipping first value
        if sigma_sub == 0.: continue
        pr = deepcopy(paramRanges)
        pr['subh'][0]['sigma_sub']['init'] = sigma_sub
        jobs += [(pr, i, j, seed + i*numReal + j, nph) for j in range(numReal)]
    
    #> serial
    if nproc == 1:
        for job in jobs:
            i, j, f = one_real(*job)
            shmf[i,j] = f
    
    #> parallel
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=nproc) as pool:
            futs = [pool.submit(one_real, *job) for job in jobs]
            for n, fut in enumerate(as_completed(futs)):
                i, j, f = fut.result()
                shmf[i,j] = f
                if (n+1) % 50 == 0: print(f'> {n+1}/{len(jobs)} realizations done')
    
    #> std per sigma_sub
    shmf_std = np.std(shmf, axis=1)
    
    #> print statements
    for i, sigma_sub in enumerate(points):
        print(f'> sigma_sub = {sigma_sub:.3f}: shmf = {np.mean(shmf[i]):.4f} +/- {shmf_std[i]:.4f}')
    
    return points, shmf, shmf_std


""" #> SAVE ==========================
================================== """

#> saves the output of inc() to ./data/shmf_test/<time>_shmf.npz
def save(points, shmf, shmf_std, numReal, **kwargs):
    
    #> imports
    from datetime import datetime
    
    #> unpacking kwargs
    outFolder = kwargs.get('outFolder', '../arrival_order/data/shmf_test/') # output folder
    
    #> file name from the time
    os.makedirs(outFolder, exist_ok=True)
    fileName = os.path.join(outFolder, datetime.now().strftime('%y%m%d%H%M%S') + f'_{points[0]}_{points[-1]}_{len(points)}_{numReal}_shmf.npz')
    
    #> saving
    np.savez(fileName, points=points, shmf=shmf, shmf_std=shmf_std)
    print(f'> Saved to {fileName}')
    
    return fileName

""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    import os
    print('> '+os.path.basename(__file__))
    
    #> declarations
    ssmin   = 0.0       # sigma_sub min
    ssmax   = 0.5       # sigma_sub max
    bins    = 2        # number of bins
    numReal = 10      # number of realizations per bin
    nph     = 100
    
    #> number of processes (spyder: serial; terminal: python shmf_test.py --nproc 8)
    nproc = int(sys.argv[sys.argv.index('--nproc') + 1]) if '--nproc' in sys.argv else 1
    
    #> running
    points, shmf, shmf_std = inc(ssmin, ssmax, bins, numReal, nproc=nproc)
    
    save(points, shmf, shmf_std, numReal)
    
    # end
# thank