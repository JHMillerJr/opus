#> name: increment_sub.py
#> author: John Miller Jr
#> descrp: increments sigma_sub (pyHalo subhalos) + records the subhalo mass fraction

""" #> IMPORTS =======================
================================== """

#> standard imports
import os
import sys
import json

#> one thread per process when running in parallel (before numpy)
if '--nproc' in sys.argv:
    os.environ['OMP_NUM_THREADS']      = '1'
    os.environ['MKL_NUM_THREADS']      = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd
from copy import deepcopy
from datetime import datetime

#> adding opus path
sys.path.insert(0, '../opus')

#> modules
import generate
import params
import modules.radialprof as radialprof
from increment import check_folder, bin_suffix, redraw_row, write_redraws

#> folder of the incremented param
FOLDER = 'subh_sigma_sub'


""" #> DEFAULT =======================
================================== """

#> returns default paramRanges
def default():
    
    #> getting galProfs
    galProf = generate.galProfiles(nfw=True, hern=True, mult=[], ex=False, subh=True)
    
    #> getting initial param dict
    paramRanges = params.toggleParams(galProf)
    
    #> setting nfw default values
    paramRanges['nfw'][0]['logmass']['init']       = 13.2
    paramRanges['nfw'][0]['concentration']['init'] = 7
    paramRanges['nfw'][0]['axisrat']['init']       = 0.7
    paramRanges['nfw'][0]['theta']['init']         = 0.0
    
    #> setting hern default values
    paramRanges['hern'][0]['logmass']['init']      = 11.3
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


""" #> RUN INFO + SHMF ===============
================================== """

#> writes the run settings to ./data/<outFolder>/run_info.json
def write_run_info(outFolder, points, numReal, kwargs):
    
    #> run info
    info = {'date':      datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'bins':      len(points),
            'numReal':   numReal,
            'seeds':     f"seed + bin index (seed = {kwargs.get('seed', 42)})",
            'incParams': {'subh': ['sigma_sub']},
            'points':    {FOLDER: np.asarray(points).tolist()},
            'kwargs':    kwargs}
    
    #> saving
    path = generate.dataDir + outFolder
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, 'run_info.json'), 'w') as f: json.dump(info, f, indent=2, default=str)
    return


#> writes the shmf of every finished bin to ./data/<outFolder>/shmf.csv + shmf.npy
def write_shmf(outFolder, points, shmf, done):
    
    #> table (mean + std over realizations)
    df = pd.DataFrame({'param':     FOLDER,
                       'bin':       np.arange(len(points)),
                       'value':     points,
                       'shmf_mean': np.mean(shmf, axis=1),
                       'shmf_std':  np.std(shmf, axis=1),
                       'numReal':   shmf.shape[1]})
    
    #> saving
    path = generate.dataDir + outFolder
    df[done].to_csv(os.path.join(path, 'shmf.csv'), index=False)
    np.save(os.path.join(path, 'shmf.npy'), shmf) # (bins, numReal)
    return


""" #> INCREMENT =====================
================================== """

#> runs one bin (numReal galaxies, one subhalo realization each), returns its redraws row + shmf
def inc_bin(i, p, paramRanges, outFolder, nph_mass, kwargs):
    
    #> declarations
    seed     = kwargs.get('seed', 42)                  # base seed (bin i uses seed + i)
    saveDict = generate.getSaveDict(save_all=True)     # saving everything
    
    #> setting sigma_sub (no subhalos at 0)
    pr = deepcopy(paramRanges)
    pr['subh'][0]['sigma_sub']['init'] = float(p)
    if p == 0.: pr['subh'][0]['add'] = False
    
    #> seeding pyHalo's draws
    np.random.seed(seed + i)
    
    #> lensing!
    out = generate.gen(paramRanges=pr,
                       **(kwargs | {'seed': seed + i})) # changing seed per bin
    
    #> saving: ./data/<outFolder>/subh_sigma_sub/<time>_<bin>/
    generate.save(out, folder=f'{outFolder}/{FOLDER}', suffix=bin_suffix(i, p), paramRanges=pr, saveDict=saveDict)
    
    #> subhalo mass fraction of every realization
    if p == 0.: shmf = np.zeros(len(out['bprofiles']))
    else:       shmf = np.array([radialprof.subhalo_mass_frac(b, radius='ER', nph=nph_mass)['shmf'] for b in out['bprofiles']])
    
    return redraw_row(FOLDER, i, p, out['redraws']), shmf


#> main increment function
def inc(points, numReal, **kwargs):
    
    #> unpacking kwargs
    nproc    = kwargs.pop('nproc', 1)                  # number of processes (1 = serial)
    nph_mass = kwargs.pop('nph_mass', 50)              # half pixel grid width for the shmf
    
    #> run folder inside ./data/
    outFolder = kwargs.pop('outFolder', '+unsorted')
    if not check_folder(outFolder): return
    
    #> kwargs
    kwargs |= {'priors':  kwargs.get('priors', False), # default, no priors
               'numGals': numReal,                     # realizations per bin
               }
    
    #> saving run info
    write_run_info(outFolder, points, numReal, kwargs)
    
    #> getting default values of main lens
    paramRanges = default()
    
    #> redraws + shmf per bin
    rows = [None] * len(points)
    shmf = np.zeros((len(points), numReal))
    done = np.zeros(len(points), dtype=bool)
    
    
    #>>># SERIAL #<<<#
    
    if nproc == 1:
        for i, p in enumerate(points):
            
            #> lensing + saving
            print(f'> sigma_sub = {p:.3f}')
            rows[i], shmf[i] = inc_bin(i, p, paramRanges, outFolder, nph_mass, kwargs)
            done[i] = True
            
            #> redraws.csv + shmf.csv
            write_redraws(outFolder, rows[:i+1])
            write_shmf(outFolder, points, shmf, done)
        
        return
    
    
    #>>># PARALLEL #<<<#
    
    #> imports
    from concurrent.futures import ProcessPoolExecutor, as_completed
    
    #> print statements
    print(f'> Running {len(points)} bins on {nproc} processes')
    
    #> running bins in parallel
    with ProcessPoolExecutor(max_workers=nproc) as pool:
        
        #> submitting (future --> bin)
        futs = {pool.submit(inc_bin, i, p, paramRanges, outFolder, nph_mass, kwargs): i
                for i, p in enumerate(points)}
        
        #> collecting as they finish
        for n, fut in enumerate(as_completed(futs)):
            i = futs[fut]
            rows[i], shmf[i] = fut.result()
            done[i] = True
            
            #> redraws.csv + shmf.csv (bin order)
            write_redraws(outFolder, [r for r in rows if r is not None])
            write_shmf(outFolder, points, shmf, done)
            print(f'> {n+1}/{len(points)} bins done')
    
    return


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    print('> '+os.path.basename(__file__))
    
    #> number of processes (spyder: serial; terminal: python increment_sub.py --nproc 8)
    nproc = int(sys.argv[sys.argv.index('--nproc') + 1]) if '--nproc' in sys.argv else 1
    
    #> outfolder (./data/<outFolder>/)
    outFolder = '../../arrival_order/data/increment_sub'
    
    #> declarations
    bins      = 19
    points    = np.linspace(0.0, 0.5, bins)                   # sigma_sub [kpc^-2]
    numReal   = 100                                           # realizations per bin
    numSource = 100000                                        # sources per realization
    redshifts = (0.5, 2.0)
    
    #> kwargs
    kwargs = {'method': 'lpot',
              'numSource': numSource,
              'seed': 42,
              'nfw_priors': False,
              'hern_priors': False,
              'add': ['d23'],
              'outFolder': outFolder,
              'redshifts': redshifts,
              'scprox': True,
              'order_comp': True,
              'ER': True,
              'tau': True,
              'kappa_gamma': True,
              'ER_slope': True,
              'caus_area': True,
              'config': True,
              'nph_mass': 50,
              'nproc': nproc}
    
    #> incrementing
    inc(points, numReal, **kwargs)

    # end
# thank
