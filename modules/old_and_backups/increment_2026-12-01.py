#> name: increment.py
#> author: John Miller Jr
#> descrp: increments galaxy population params

""" #> IMPORTS =======================
================================== """

#> imports
import os
import sys
import json
import shutil

#> one thread per process when running in parallel (before numpy)
if '--nproc' in sys.argv:
    os.environ['OMP_NUM_THREADS']      = '1'
    os.environ['MKL_NUM_THREADS']      = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd
from datetime import datetime

#> adding opus path
sys.path.insert(0, '../opus')

#> modules
import modules.error as error
import generate
import params


""" #> DEFAULTS ======================
================================== """

#> returns defaults when incrementing certain params
def default(profile, param, **kwargs):
    
    #>>># SETTING DEFAULTS #<<<#
    
    #> declarations
    mult, ex = [], False
    shape = None
    
    #> setting galProfiles param
    if profile in ['mult']:
        mult.append(param[0])
        if len(param) > 2: shape = param[2]
        param = param[1]
    elif profile in ['ex']: ex = True
        
    #> getting galProfs
    galProf = generate.galProfiles(nfw=True, hern=True, mult=mult, ex=ex)
    
    #> getting initial param dict
    paramRanges = params.toggleParams(galProf)
    
    #> changing axisrat both
    if profile in ['both']:
        profile = 'nfw'
        paramRanges['hern'][0]['axisrat']['init'] = 'p01'
    else:
        paramRanges['hern'][0]['axisrat']['init'] = paramRanges['nfw'][0]['axisrat']['init']
        
    #> getting the parameter dictionary
    if profile in ['zs']: 
        pdict = {'init': paramRanges[profile],
                 'min' : param[0],
                 'max' : param[1],
                 'fit' : False}
    else: # if not redshift
        pdict = paramRanges[profile][0][param]
    
    #> setting values of 'other' parameters 
    #  i.e., prof=m, param=[1,theta], then m1_norm=0.1
    if profile in ['mult', 'ex'] and param in ['theta']: # setting norm to max value
        paramRanges[profile][0]['norm']['init'] = 0.05
        
    
    #>>># CHANGING RANGES #<<<#
    
    #> offset / radius
    if param in ['x0', 'y0']: # only from the center outwards
        import cosmology      # max = 0.5 kpc 
        paramRanges[profile][0][param]['min'] = 0.0
        paramRanges[profile][0][param]['max'] = cosmology.kpc_to_arcsec(0.5, paramRanges['zl']) # arcsec
        
    #> boxy / disky
    if profile in ['mult'] and mult[0] == 4 and param in ['norm']:
        if shape is None: error.phrase('Shape not passed for m=4. Need shape=boxy or =disky!')
        if shape == 'boxy': 
            paramRanges[profile][0][param]['min'] =  0.0
            paramRanges[profile][0][param]['max'] = -0.05
        if shape == 'disky':
            paramRanges[profile][0][param]['min'] = 0.0
            paramRanges[profile][0][param]['max'] = 0.05
    
    #> external shear
    if profile in ['ex'] and param in ['theta']:
        paramRanges[profile][0]['theta']['min'] = 0.0
        paramRanges[profile][0]['theta']['max'] = 90.0 
    if profile in ['ex'] and param in ['norm']:
        paramRanges[profile][0]['norm']['min']  = 0.0
        paramRanges[profile][0]['norm']['max']  = 0.1

    return paramRanges, pdict


""" #> FOLDERS =======================
================================== """

#> folder of an incremented param (e.g., nfw_axisrat, mult_m1_norm)
def param_folder(profile, param):
    if profile in ['mult'] and 4 not in param: return f'{profile}_m{param[0]}_{param[1]}'
    if profile in ['mult'] and 4 in param:     return f'{profile}_m{param[0]}_{param[1]}_{param[2]}'
    if profile in ['zs']:                      return f'{profile}'
    return f'{profile}_{param}'


#> file-name suffix of one bin (e.g., _bin00_0.5)
def bin_suffix(i, p):
    return f'_bin{i:02d}_{p:.4g}'


#> checks to see if data already exists (can override)
def check_folder(outFolder):
    
    #> declaration
    path = generate.dataDir + outFolder
    
    #> if folder/data does not exist
    if not (os.path.isdir(path) and os.listdir(path)): return True
    
    #> if it does & do not want to override
    if input(f'> data already exists in {path}, override it? [y/n] ').strip().lower() != 'y': return False
    
    #> if it does & want to override
    shutil.rmtree(path)
    return True


""" #> RUN INFO ======================
================================== """

#> creating bin values for incParams
def bin_points(incParams, bins):
    
    #> declaration
    points = {}
    
    #> iterating thru each profile & params
    for prof in incParams:
        for param in incParams[prof]:
            
            #> getting param min and max, and saving
            _, pdict = default(prof, param)
            points[param_folder(prof, param)] = np.linspace(pdict['min'], pdict['max'], bins).tolist()
            
    return points


#> writes the run settings to ./data/<outFolder>/run_info.json
def write_run_info(outFolder, incParams, bins, kwargs):
    
    #> run info
    info = {'date':      datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'bins':      bins,
            'seeds':     f"seed + bin index (seed = {kwargs.get('seed', 42)})",
            'incParams': incParams,
            'points':    bin_points(incParams, bins),
            'kwargs':    kwargs}
    
    #> saving
    path = generate.dataDir + outFolder
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, 'run_info.json'), 'w') as f: json.dump(info, f, indent=2, default=str)
    return


""" #> REDRAWS =======================
================================== """

#> counting one bin's redraws
def redraw_row(folder, i, p, redraws):
    
    #> summing over galaxies
    counts = {}
    for r in redraws:
        for k, v in r.items(): 
            counts[k] = counts.get(k, 0) + v
    
    #> row (image counts in order, then what's left)
    nims = sorted(k for k in counts if k != 'left')
    row  = {'param': folder, 'bin': i, 'value': float(p)}
    row |= {f'nims_{k}': counts[k] for k in nims}
    row |= {'left': counts.get('left', 0)}
    
    return row


#> writes every bin's redraws to ./data/<outFolder>/redraws.csv
def write_redraws(outFolder, rows):
    
    #> table
    df   = pd.DataFrame(rows).fillna(0) # missed = 0
    nims = sorted([c for c in df if c.startswith('nims_')], key=lambda c: int(c[5:]))
    df[nims + ['left']] = df[nims + ['left']].astype(int)
    
    #> saving
    df[['param', 'bin', 'value'] + nims + ['left']].to_csv(os.path.join(generate.dataDir + outFolder, 'redraws.csv'), index=False)
    return


""" #> INCREMENT =====================
================================== """

#> runs one bin of one param, returns its redraws row
def inc_bin(prof, param, i, p, outFolder, kwargs):
    
    #> declarations
    seed     = kwargs.get('seed', 42)                  # base seed (bin i uses seed + i)
    saveDict = generate.getSaveDict(save_all=True)     # saving everything
    folder   = param_folder(prof, param)               # ./data/<outFolder>/<profile_param>/
    
    #> setting paramRanges
    paramRanges, _ = default(prof, param)
    
    #> changing 'both' to nfw (hern should have 'p01' in shared values)
    key = 'nfw' if prof in ['both'] else prof
    if prof in ['mult'] and isinstance(param, list): param = param[1]
    
    #> changing value
    if key in ['zs']: 
        paramRanges[key] = float(p)
        kwargs = kwargs | {'redshifts': (paramRanges['zl'], float(p))}
    else:             
        paramRanges[key][0][param]['init'] = float(p)
    
    #> lensing!
    out = generate.gen(paramRanges=paramRanges,
                       **(kwargs | {'seed': seed + i})) # changing seed per bin
    
    #> saving: ./data/<outFolder>/<profile_param>/<time>_<bin>/
    generate.save(out, folder=f'{outFolder}/{folder}', suffix=bin_suffix(i, p), paramRanges=paramRanges, saveDict=saveDict)
    
    return redraw_row(folder, i, p, out['redraws'])


#> main increment function
def inc(incParams, bins, fit=False, **kwargs):
    
    #> unpacking kwargs
    if fit: numGals = kwargs.get('numGals', 1000)      # numGals when fit=True
    else:   numGals = 1
    nproc = kwargs.pop('nproc', 1)                     # number of processes (1 = serial)
    
    #> run folder inside ./data/
    outFolder = kwargs.pop('outFolder', '+unsorted')
    if not check_folder(outFolder): return
    
    #> kwargs
    kwargs |= {'priors':  kwargs.get('priors', False), # default, no priors
               'numGals': numGals,                     # numGals per bin (=1 for fit=False)
               }
    
    #> saving run info
    write_run_info(outFolder, incParams, bins, kwargs)
    
    #> jobs (one per bin per param)
    jobs = []
    for prof in incParams:
        for param in incParams[prof]:
            
            #> getting default values
            paramRanges, pdict = default(prof, param)
            
            #> if not source redshift (normal)
            if prof not in ['zs']:
                points   = np.linspace(pdict['min'], pdict['max'], bins)
                jobs    += [(prof, param, i, float(p)) for i, p in enumerate(points)]
            elif prof in ['zs']:
                import cosmology
                import params
                bprof     = params.bprofiles(1, ranges=paramRanges)[0]
                points, _ = cosmology.linear_ER_bins(bprof, pdict['min'], pdict['max'], bins, **kwargs)
                print(points)
        
    #> redraws per bin (job order)
    rows = [None] * len(jobs)
    
    #>>># SERIAL #<<<#
    
    if nproc == 1:
        for j, (prof, param, i, p) in enumerate(jobs):
            
            #> print statements
            if i == 0:
                print()
                error.highlight(f'Working on: {outFolder}/{param_folder(prof, param)}')
            
            #> lensing + saving
            rows[j] = inc_bin(prof, param, i, p, outFolder, kwargs)
            
            #> redraws: ./data/<outFolder>/redraws.csv
            write_redraws(outFolder, rows[:j+1])
        
        return
    
    
    #>>># PARALLEL #<<<#
    
    #> imports
    from concurrent.futures import ProcessPoolExecutor, as_completed
    
    #> print statements
    print()
    error.highlight(f'Running {len(jobs)} bins on {nproc} processes')
    
    #> running bins in parallel
    with ProcessPoolExecutor(max_workers=nproc) as pool:
        
        #> submitting (future --> job index)
        futs = {pool.submit(inc_bin, prof, param, i, p, outFolder, kwargs): j
                for j, (prof, param, i, p) in enumerate(jobs)}
        
        #> collecting as they finish
        for n, fut in enumerate(as_completed(futs)):
            rows[futs[fut]] = fut.result()
            
            #> redraws: ./data/<outFolder>/redraws.csv (job order)
            write_redraws(outFolder, [r for r in rows if r is not None])
            print(f'> {n+1}/{len(jobs)} bins done')
    
    return


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    print('> '+os.path.basename(__file__))
    
    #> number of processes (spyder: serial; terminal: python increment.py --nproc 8)
    nproc = int(sys.argv[sys.argv.index('--nproc') + 1]) if '--nproc' in sys.argv else 1
    
    #> outfolder (./data/<outFolder>/)
    outFolder = '../../arrival_order/data/increment_4'
    
    #> declarations
    bins = 19
    numSource = 100000
    redshifts = (0.5, 2.0)
    
    #> increment_2 --> q=0.7
    if False:
        incParams = {'nfw':  ['axisrat', 'theta', 'x0', 'y0'], 
                     'hern': ['axisrat'], 
                     'both': ['axisrat'],
                     'mult': [[1,  'norm'],
                              [1, 'theta'], 
                              [3,  'norm'], 
                              [4,  'norm', 'boxy'],
                              [4,  'norm', 'disky']], 
                     'ex':   ['norm', 'theta']}
        
    #> increment_3 --> q=0.9
    if False:
        incParams = {'nfw':  ['axisrat', 'theta', 'x0', 'y0'], 
                     'hern': ['axisrat'], 
                     'mult': [[1,  'norm'],
                              [1, 'theta'], 
                              [3,  'norm'], 
                              [4,  'norm', 'boxy'],
                              [4,  'norm', 'disky']], 
                     'ex':   ['norm', 'theta']}
    
    #> increment_2? idk 
    if True:
        incParams = {'zs': [[0.6, 5.0]]}
    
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
              'nproc': nproc}
    
    #> incrementing
    inc(incParams, bins, **kwargs)

    # end
# thank