#> name: increment_sub.py
#> author: John Miller Jr
#> descrp: increments sigma_sub (pyHalo subhalos), averages quad statistics + subhalo mass fraction over realizations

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

#> adding opus + arrival_order paths
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'opus'))
sys.path.insert(0, HERE)

#> modules
import generate
import params
import modules.radialprof as radialprof
from increment import check_folder, bin_suffix, redraw_row, write_redraws

#> folder of the incremented param
FOLDER = 'subh_sigma_sub'

#> quad configurations
CONFIGS = ['EC', 'F', 'CM', 'Cm', 'A']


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
    
    #> main lens only
    base = deepcopy(paramRanges)
    base['subh'][0]['add'] = False
    
    #> base einstein radius
    bprof = params.bprofiles(1, base)[0]
    _, ER = radialprof.mass_within(bprof, radius='ER', return_ER=True) # arcsec
    
    #> subhalo cone diameter
    paramRanges['subh'][0]['cone_opening_angle_arcsec'] = paramRanges['subh'][0]['cone_opening_angle_ER'] * ER # arcsec
    
    return paramRanges


""" #> QUAD STATS ====================
================================== """

#> quad statistics of one realization
def quad_stats(out):
    
    #> redrawn draws (by number of images)
    counts = {}
    for k, v in out['redraws'][0].items():
        if k != 'left': counts[k] = v
    
    #> adding the final draws
    nims = np.asarray(out['nims']).astype(int)
    for k in np.unique(nims):
        counts[int(k)] = counts.get(int(k), 0) + int(np.sum(nims == k))
    
    #> total draws
    draws = sum(counts.values())
    
    #> number of draws by type
    n_quad, n_3, n_even, n_gt5 = counts.get(5, 0), counts.get(3, 0), 0, 0
    for k, v in counts.items():
        if k % 2 == 0: n_even += v
        if k > 5:      n_gt5  += v
    
    #> quads
    quad  = nims == 5
    nquad = int(np.sum(quad))
    
    #> fractions of draws
    stats = {'draws':  draws,
             'quads':  nquad,
             'f_quad': n_quad / draws,
             'f_3':    n_3 / draws,
             'f_even': n_even / draws,
             'f_gt5':  n_gt5 / draws}
    
    #> morph vs fermat mismatches
    match = np.asarray(out['order_match'], dtype=float)[quad]
    if nquad > 0: stats['f_mm'] = np.mean(match == 0)
    else:         stats['f_mm'] = np.nan
    
    #> configuration fractions
    configs = np.asarray(out['config'])[quad]
    for c in CONFIGS:
        
        #> quads w/ this configuration (overlaps count in each)
        has_c = np.array([c in s.split('/') for s in configs])
        
        #> fraction
        if nquad > 0: stats[f'f_{c}'] = np.mean(has_c)
        else:         stats[f'f_{c}'] = np.nan
    
    return stats


#> writes ./data/<outFolder>/quad_stats.csv + quad_stats_mean.csv
def write_stats(outFolder, rows):
    
    #> declarations
    path = generate.dataDir + outFolder
    
    #> per realization
    df = pd.DataFrame(rows)
    df = df.sort_values(['bin', 'real'])
    df.to_csv(os.path.join(path, 'quad_stats.csv'), index=False)
    
    #> stat columns
    cols = [c for c in df.columns if c not in ['param', 'bin', 'real', 'value']]
    
    #> grouping by bin
    grp = df.groupby('bin')
    
    #> mean + std over realizations
    mean = grp[cols].mean().add_suffix('_mean')
    std  = grp[cols].std(ddof=0).add_suffix('_std')
    
    #> bin info
    info            = grp[['param', 'value']].first()
    info['numReal'] = grp['real'].count()
    
    #> saving
    summ = info.join(mean).join(std).reset_index()
    summ.to_csv(os.path.join(path, 'quad_stats_mean.csv'), index=False)
    
    return


""" #> RUN INFO ======================
================================== """

#> writes the run settings to ./data/<outFolder>/run_info.json
def write_run_info(outFolder, points, numReal, kwargs):
    
    #> run info
    info = {'date':      datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'bins':      len(points),
            'numReal':   numReal,
            'saved':     'realization 0 of each bin',
            'seeds':     f"seed + bin*numReal + realization (seed = {kwargs.get('seed', 42)})",
            'incParams': {'subh': ['sigma_sub']},
            'points':    {FOLDER: np.asarray(points).tolist()},
            'kwargs':    kwargs}
    
    #> saving
    path = generate.dataDir + outFolder
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, 'run_info.json'), 'w') as f: 
        json.dump(info, f, indent=2, default=str)
    
    return


""" #> INCREMENT =====================
================================== """

#> lenses one realization of one bin, returns its stats row and redraws row
def one_real(i, r, p, paramRanges, outFolder, nph_mass, numReal, kwargs):
    
    #> declarations
    base_seed = kwargs.get('seed', 42)              # base seed
    seed      = base_seed + i*numReal + r           # seed of this realization
    
    #> setting sigma_sub
    pr = deepcopy(paramRanges)
    pr['subh'][0]['sigma_sub']['init'] = float(p)
    
    #> no subhalos at sigma_sub = 0
    if p == 0.: pr['subh'][0]['add'] = False
    
    #> seeding pyHalo's draws
    np.random.seed(seed)
    
    #> lensing!
    out = generate.gen(paramRanges=pr, **(kwargs | {'seed': seed}))
    
    #> stats
    row  = {'param': FOLDER, 
            'bin':   i, 
            'real':  r, 
            'value': float(p)}
    row |= quad_stats(out)
    
    #> subhalo mass fraction
    if p == 0.: row['shmf'] = 0.0
    else:       row['shmf'] = radialprof.subhalo_mass_frac(out['bprofiles'][0], radius='ER', nph=nph_mass)['shmf']
    
    #> only saving realization 0
    if r != 0: return row, None
    
    #> saving: ./data/<outFolder>/subh_sigma_sub/<time>_<bin>/
    saveDict = generate.getSaveDict(save_all=True)
    generate.save(out, folder=f'{outFolder}/{FOLDER}', suffix=bin_suffix(i, p), paramRanges=pr, saveDict=saveDict)
    
    return row, redraw_row(FOLDER, i, p, out['redraws'])


#> main increment function
def inc(points, numReal, **kwargs):
    
    #> unpacking kwargs
    nproc    = kwargs.pop('nproc', 1)                  # number of processes
    nph_mass = kwargs.pop('nph_mass', 50)              # shmf grid width
    
    #> run folder inside ./data/
    outFolder = kwargs.pop('outFolder', '+unsorted')
    if not check_folder(outFolder): return
    
    #> kwargs
    kwargs |= {'priors':  kwargs.get('priors', False), # no priors
               'numGals': 1,                           # one galaxy per realization
               }
    
    #> saving run info
    write_run_info(outFolder, points, numReal, kwargs)
    
    #> getting default values of main lens
    paramRanges = default()
    
    #> jobs
    jobs = []
    for i, p in enumerate(points):
        
        #> one realization when there are no subhalos
        if p == 0.: nreal = 1
        else:       nreal = numReal
        
        #> one job per realization
        for r in range(nreal): jobs.append((i, r, float(p)))
    
    #> stats per realization + redraws of the saved realization per bin
    rows    = []
    redraws = {}
    
    
    #>>># SERIAL #<<<#
    
    if nproc == 1:
        for i, r, p in jobs:
            
            #> print statements
            if r == 0: print(f'> sigma_sub = {p:.3f}')
            
            #> lensing + saving
            row, red = one_real(i, r, p, paramRanges, outFolder, nph_mass, numReal, kwargs)
            rows.append(row)
            if red is not None: redraws[i] = red
            
            #> last realization of the bin
            if p == 0.: last = 0
            else:       last = numReal - 1
            
            #> stats + redraws
            if r == last:
                red_rows = [redraws[k] for k in sorted(redraws)]
                write_stats(outFolder, rows)
                write_redraws(outFolder, red_rows)
        
        return
    
    
    #>>># PARALLEL #<<<#
    
    #> imports
    from concurrent.futures import ProcessPoolExecutor, as_completed
    
    #> print statements
    print(f'> Running {len(jobs)} realizations ({len(points)} bins) on {nproc} processes')
    
    #> running realizations in parallel
    with ProcessPoolExecutor(max_workers=nproc) as pool:
        
        #> submitting
        futs = []
        for i, r, p in jobs:
            futs.append(pool.submit(one_real, i, r, p, paramRanges, outFolder, nph_mass, numReal, kwargs))
        
        #> collecting as they finish
        for n, fut in enumerate(as_completed(futs)):
            row, red = fut.result()
            rows.append(row)
            if red is not None: redraws[row['bin']] = red
            
            #> stats + redraws (every 50 realizations + at the end)
            if (n+1) % 50 == 0 or n+1 == len(jobs):
                red_rows = [redraws[k] for k in sorted(redraws)]
                write_stats(outFolder, rows)
                write_redraws(outFolder, red_rows)
                print(f'> {n+1}/{len(jobs)} realizations done')
    
    return


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    print('> '+os.path.basename(__file__))
    
    #> number of processes (spyder: serial; terminal: python increment_sub.py --nproc 8)
    nproc = int(sys.argv[sys.argv.index('--nproc') + 1]) if '--nproc' in sys.argv else 1
    
    #> outfolder
    outFolder = '../../arrival_order/data/increment_sub'
    
    #> declarations
    points    = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    numReal   = 100                           # realizations per bin
    numSource = 10000                         # sources per realization
    redshifts = (0.5, 2.0)
    
    #> kwargs
    kwargs = {'method':      'lpot',
              'numSource':   numSource,
              'seed':        42,
              'nfw_priors':  False,
              'hern_priors': False,
              'add':         ['d23'],
              'outFolder':   outFolder,
              'redshifts':   redshifts,
              'scprox':      True,
              'order_comp':  True,
              'ER':          True,
              'tau':         True,
              'kappa_gamma': True,
              'ER_slope':    True,
              'caus_area':   True,
              'config':      True,
              'nph_mass':    50,
              'nproc':       nproc}
    
    #> incrementing
    inc(points, numReal, **kwargs)

    # end
# thankbvn 
