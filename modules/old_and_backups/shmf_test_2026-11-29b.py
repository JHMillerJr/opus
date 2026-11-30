#> name: shmf_test.py
#> author: John Miller Jr
#> descrp: averages subhalo mass fraction for various sigma_sub values

""" #> IMPORTS =======================
================================== """

#> standard imports
import numpy as np
import scipy as sp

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
    
    #> getting default values of main lens
    paramRanges = default()
    
    #> bin points 
    points = np.linspace(ssmin, ssmax, bins)
    
    #> incrementing sigma_sub vals
    for sigma_sub in points:
        
        #> skipping first value
        if sigma_sub == 0.: continue
        paramRanges['subh'][0]['sigma_sub']['init'] = sigma_sub
    
        #> incrementing realizations
        shmf_ = []
        for i in range(numReal):
        
            #> 
    
    return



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
    bins    = 19        # number of bins
    numReal = 100       # number of realizations per bin
    
    #> running
    inc(ssmin, ssmax, bins, numReal)
    
    
    # end
# thank