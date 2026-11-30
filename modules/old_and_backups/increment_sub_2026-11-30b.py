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

#> adding opus path
sys.path.insert(0, '../opus')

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
    
    #> base einstein radius (main lens only)
    base = deepcopy(paramRanges)
    base['subh'][0]['add'] = False
    bprof = params.bprofiles(1, base)[0]
    _, ER = radialprof.mass_within(bprof, radius='ER', return_ER=True) # arcsec
    
    #> subhalo cone diameter
    paramRanges['subh'][0]['cone_opening_angle_arcsec'] = paramRanges['subh'][0]['cone_opening_angle_ER'] * ER # arcsec
    
    return paramRanges


""" #> QUAD STATS ====================
================================== """

#> quad statistics of one realization
def quad_stats(out):
    
    #> draw outcomes (redrawn draws + final draws, by number of images)
    counts = {k: v for k, v in out['redraws'][0].items() if k != 'left'}
    nims   = np.asarray(out['nims']).astype(int)
    for k, n in zip(*np.unique(nims, return_counts=True)): counts[int(k)] = counts.get(int(k), 0) + int(n)
    draws  = sum(counts.values())
    
    #> quads
    quad  = nims == 5
    nquad = int(quad.sum())
    
    #> fractions of draws
    stats = {'draws':  draws,
             'quads':  nquad,
             'f_quad': counts.get(5, 0) / draws,
             'f_3':    counts.get(3, 0) / draws,
             'f_even': sum(v for k, v in counts.items() if k % 2 == 0) / draws,
             'f_gt5':  sum(v for k, v in counts.items() if k > 5) / draws}
    
    #> morph vs fermat mismatches (quads)
    match = np.asarray(out['order_match'], dtype=float)[quad]
    stats['f_mm'] = float(np.mean(match == 0)) if nquad else np.nan
    
    #> configuration fractions (quads, overlaps e.g. F/CM count in each)
    configs = np.asarray(out['config'])[quad]
    for c in CONFIGS:
        stats[f'f_{c}'] = float(np.mean([c in s.split('/') for s in configs])) if nquad else np.nan
    
    return stats


#> writes ./data/<outFolder>/quad_stats.csv (per realization) + quad_stats_mean.csv (mean + std per bin)
def write_stats(outFolder, rows):
    
    #> per realization
    path = generate.dataDir + outFolder
    df   = pd.DataFrame(rows).sort_values(['bin', 'real'])
    df.to_csv(os.path.join(path, 'quad_stats.csv'), index=False)
    
    #> mean + std over realizations
    cols = [c for c in df if c not in ['param', 'bin', 'real', 'value']]
    grp  = df.groupby('bin')
    mean = grp[cols].mean().add_suffix('_mean')
    std  = grp[cols].std(ddof=0).add_suffix('_std')
    summ = grp[['param', 'value']].first().join(grp['real'].count().rename('numReal')).join(mean).join(std)
    summ.reset_index().to_csv(os.path.join(path, 'quad_stats_mean.csv'), index=False)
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
    with open(os.path.join(path, 'run_info.json'), 'w') as f: json.dump(info, f, indent=2, default=str)
    return


""" #> INCREMENT =====================
================================== """

#> lenses one realization of one bin, returns its stats row (+ redraws row if saved)
def one_real(i, r, p, paramRanges, outFolder, nph_mass, numReal, kwargs):
    
    #> declarations
    seed = kwargs.get('seed', 42) + i*numReal + r   # seed of this realization
    
    #> setting sigma_sub (no subhalos at 0)
    pr = deepcopy(paramRanges)
    pr['subh'][0]['sigma_sub']['init'] = float(p)
    if p == 0.: pr['subh'][0]['add'] = False
    
    #> seeding pyHalo's draws
    np.random.seed(seed)
    
    #> lensing!
    out = generate.gen(paramRanges=pr, **(kwargs | {'seed': seed}))
    
    #> stats + subhalo mass fraction
    row  = {'param': FOLDER, 'bin': i, 'real': r, 'value': float(p)}
    row |= quad_stats(out)
    row |= {'shmf': 0.0 if p == 0. else radialprof.subhalo_mass_frac(out['bprofiles'][0], radius='ER', nph=nph_mass)['shmf']}
    
    #> saving realization 0: ./data/<outFolder>/subh_sigma_sub/<time>_<bin>/
    if r != 0: return row, None
    saveDict = generate.getSaveDict(save_all=True)
    generate.save(out, folder=f'{outFolder}/{FOLDER}', suffix=bin_suffix(i, p), paramRanges=pr, saveDict=saveDict)
    
    return row, redraw_row(FOLDER, i, p, out['redraws'])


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
               'numGals': 1,                           # one galaxy per realization
               }
    
    #> saving run info
    write_run_info(outFolder, points, numReal, kwargs)
    
    #> getting default values of main lens
    paramRanges = default()
    
    #> jobs (one per realization per bin, one realization at sigma_sub = 0)
    jobs = [(i, r, float(p)) for i, p in enumerate(points) for r in range(1 if p == 0. else numReal)]
    
    #> stats per realization + redraws of the saved realization per bin
    rows, redraws = [], {}
    
    
    #>>># SERIAL #<<<#
    
    if nproc == 1:
        for n, (i, r, p) in enumerate(jobs):
            
            #> print statements
            if r == 0: print(f'> sigma_sub = {p:.3f}')
            
            #> lensing + saving
            row, red = one_real(i, r, p, paramRanges, outFolder, nph_mass, numReal, kwargs)
            rows.append(row)
            if red is not None: redraws[i] = red
            
            #> stats + redraws (every bin)
            if r == (0 if p == 0. else numReal - 1):
                write_stats(outFolder, rows)
                write_redraws(outFolder, [redraws[k] for k in sorted(redraws)])
        
        return
    
    
    #>>># PARALLEL #<<<#
    
    #> imports
    from concurrent.futures import ProcessPoolExecutor, as_completed
    
    #> print statements
    print(f'> Running {len(jobs)} realizations ({len(points)} bins) on {nproc} processes')
    
    #> running realizations in parallel
    with ProcessPoolExecutor(max_workers=nproc) as pool:
        
        #> submitting
        futs = [pool.submit(one_real, i, r, p, paramRanges, outFolder, nph_mass, numReal, kwargs) for i, r, p in jobs]
        
        #> collecting as they finish
        for n, fut in enumerate(as_completed(futs)):
            row, red = fut.result()
            rows.append(row)
            if red is not None: redraws[row['bin']] = red
            
            #> stats + redraws (every 50 realizations + at the end)
            if (n+1) % 50 == 0 or n+1 == len(jobs):
                write_stats(outFolder, rows)
                write_redraws(outFolder, [redraws[k] for k in sorted(redraws)])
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
    
    #> outfolder (./data/<outFolder>/)
    outFolder = '../../arrival_order/data/increment_sub'
    
    #> declarations
    bins      = 19
    points    = np.linspace(0.0, 0.5, bins)                   # sigma_sub [kpc^-2]
    numReal   = 100                                           # realizations per bin
    numSource = 10000                                         # sources per realization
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
