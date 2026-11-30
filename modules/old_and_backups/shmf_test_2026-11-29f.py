#> name: shmf_test.py
#> author: John Miller Jr
#> descrp: averages subhalo mass fraction for various sigma_sub values

""" #> IMPORTS =======================
================================== """

#> standard imports
import sys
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

#> increments sigma_sub and averages shmf
def inc(ssmin, ssmax, bins, numReal, **kwargs):
    
    #> imports
    import params
    import modules.radialprof as radialprof
    
    #> unpacking kwargs
    seed = kwargs.get('seed', 42)   # base seed
    nph  = kwargs.get('nph', 50)    # half pixel grid width
    
    #> getting default values of main lens
    paramRanges = default()
    
    #> bin points 
    points = np.linspace(ssmin, ssmax, bins)
    
    #> subhalo mass fractions + std
    shmf     = np.zeros((bins, numReal))
    shmf_std = np.zeros(bins)
    
    #> incrementing sigma_sub vals
    for i, sigma_sub in enumerate(points):
        
        #> skipping first value
        if sigma_sub == 0.: continue
        paramRanges['subh'][0]['sigma_sub']['init'] = sigma_sub
    
        #> incrementing realizations
        shmf_ = []
        for j in range(numReal):
            
            #> one realization (main lens + subhalos)
            bprof = params.bprofiles(1, paramRanges, seed=seed + i*numReal + j)[0]
            
            #> subhalo mass fraction within the einstein radius
            shmf_.append(radialprof.subhalo_mass_frac(bprof, radius='ER', nph=nph)['shmf'])
        
        #> saving + print statements
        shmf[i]     = shmf_
        shmf_std[i] = np.std(shmf_)
        print(f'> sigma_sub = {sigma_sub:.3f}: shmf = {np.mean(shmf_):.4f} +/- {np.std(shmf_):.4f}')
    
    return points, shmf, shmf_std


""" #> SAVE ==========================
================================== """

#> saves the output of inc() to ./data/shmf_test/<time>_shmf.npz
def save(points, shmf, shmf_std, numReal, **kwargs):
    
    #> imports
    from datetime import datetime
    
    #> unpacking kwargs
    outFolder = kwargs.get('outFolder', './data/shmf_test/') # output folder
    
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
    numReal = 1       # number of realizations per bin
    
    #> running
    points, shmf, shmf_std = inc(ssmin, ssmax, bins, numReal)
    
    save(points, shmf, shmf_std, numReal)
    
    # end
# thank