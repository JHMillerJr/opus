#> name: subhalo_radius_test.py
#> author: John Miller Jr
#> descrp: tests to see how far away from the einstein radius subhalos need to be generated

""" #> IMPORTS =======================
================================== """

#> imports
import os
import sys
import json
import shutil
import numpy as np
import pandas as pd
from datetime import datetime
from copy import deepcopy

#> adding opus path
sys.path.insert(0, '../opus')

#> modules
from modules.units import u; u=u()
import modules.error as error
import generate
import params


""" #> FOLDER ========================
================================== """

#> checks to see if data already exists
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


""" #> INCREMENT =====================
================================== """

#> parses subhalos whose locations are outside the diameter
#> keeps subhalos inside the diameter [ER] & redoes the mass sheet for that cone
def parse_subhalos(bprofiles, diameter, max_ER):
    
    #> iterating thru galaxies
    for b in bprofiles:
        
        #> declarations
        subh = b['subh'][0]
        tnfw = b['tnfw'][0]
        ER   = subh['cone_opening_angle_arcsec'] / max_ER   # arcsec
        R    = 0.5 * diameter * ER                          # arcsec
        
        #> distance from the host center
        r = np.hypot(tnfw['x0'] - subh['x0'],
                     tnfw['y0'] - subh['y0'])               # arcsec
        
        #> keeping subhalos inside R
        mask = r <= R
        for key in tnfw.keys():
            tnfw[key] = tnfw[key][mask]
        
        #> mass sheet for the smaller cone
        R_kpc = R / u.arc_rad * b['angDist']                                             # arcsec --> kpc
        b['ms'][0]['k0'] = -np.sum(tnfw['m_bound']) / (b['sigCrit'] * np.pi * R_kpc**2)  # []
    
    return bprofiles


#> main increment function
def func(numGals, numSource, **kwargs):
    
    #> declarations
    min_ER = 2
    max_ER = 8
    paramRanges = params.paramRanges()
    
    #> run folder inside ./data/
    outFolder = kwargs.pop('outFolder', '+unsorted')
    if not check_folder(outFolder): return
    
    #>>># GETTING ER #<<<#
    
    #> einstein radius of the galaxy (no subhalos)
    er_out = generate.gen(numGals=numGals, numSource=1,
                          paramRanges=paramRanges,
                          priors=False, mult=[], ex=False, 
                          subh=False, ER=True, **kwargs)
    ER     = er_out['ER'][0,1] # einstein radius in arcsec
        
    
    #>>># LARGEST WINDOW FIRST #<<<#
    paramRanges['subh'][0]['cone_opening_angle_arcsec'] = max_ER * ER        # arcsec
    
    #> max ER diameter first
    max_ER_out = generate.gen(numGals=numGals, numSource=numSource,
                              paramRanges=paramRanges,
                              priors=False, mult=[], ex=False, 
                              subh=True, verbose=True, **kwargs)
    
    generate.save(max_ER_out, folder=outFolder, suffix=f'subhalo_diameter_{max_ER}ER', paramRanges=paramRanges)
    
    #> iterating through each point
    for i in range(min_ER, max_ER):
        
        #> copying max ER bprofiles
        bprofiles = deepcopy(max_ER_out['bprofiles'])
        
        bprofiles = parse_subhalos(bprofiles, i)
        bprofiles[0].pop('subh')
        
        #> lensing!
        out = generate.gen(numGals=numGals, numSource=numSource,
                           sources=max_ER_out['srcs'],
                           bprofiles=bprofiles, verbose=True,
                           c_scatter_dex=0)
        
        #> saving: ./data/<outFolder>/<time>_<bin>/
        generate.save(out, folder=outFolder, suffix=f'subhalo_diameter_{i}ER', paramRanges=paramRanges)
                
    return


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    print('> '+os.path.basename(__file__))
    
    #> outfolder (./data/<outFolder>/)
    outFolder = '../../arrival_order/data/subhalo_radius_test/'
    
    #> declarations
    numGals   = 1
    numSource = 100000
    redshifts = (0.5, 1.0)
    
    #> kwargs
    kwargs = {'method': 'lpot',
              'seed': 42,
              'nfw_priors': False,
              'hern_priors': False,
              'outFolder': outFolder,
              'redshifts': redshifts,
              'order_comp': True}
    
    #> incrementing
    func(numGals, numSource, **kwargs)

    # end
# thank