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
    
    return bprofiles


#> main increment function
def func(numGals, numSource, **kwargs):
    
    #> declarations
    min_ER = 2
    max_ER = 12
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
        
        bprofiles = parse_subhalos(bprofiles, i, max_ER)
        bprofiles[0].pop('subh')
        
        #> lensing!
        out = generate.gen(numGals=numGals, numSource=numSource,
                           sources=max_ER_out['srcs'],
                           bprofiles=bprofiles,
                           paramRanges=paramRanges,
                           priors=False, mult=[], ex=False, 
                           subh=True, **kwargs)
        
        #> quads in both runs
        quad    = (out['nims'] == 5) & (max_ER_out['nims'] == 5)
        ims_i   = out['images'][quad][:,:5,:]                      # (Nq, 5, 2) arcsec
        ims_max = max_ER_out['images'][quad][:,:5,:]               # (Nq, 5, 2) arcsec
        
        #> distance from each image to every image of the max ER run
        dx = ims_i[:,:,None,0] - ims_max[:,None,:,0]
        dy = ims_i[:,:,None,1] - ims_max[:,None,:,1]
        
        #> matched image in the max ER run (index of the closest)
        jm   = np.hypot(dx, dy).argmin(axis=2)                     # (Nq, 5)
        rows = np.arange(len(jm))[:,None]                          # (Nq, 1)
        
        #> vector shift of the 4 bright images [arcsec]
        dvec = (ims_i - ims_max[rows, jm])[:,:4,:]                 # (Nq, 4, 2)
        
        #> removing the common shift
        drel = dvec - dvec.mean(axis=1, keepdims=True)
        
        #> calculating image difference
        image_diff = np.hypot(drel[:,:,0], drel[:,:,1])
        
        #> saving: ./data/<outFolder>/<time>_<bin>/
        parent_dir = generate.save(out, folder=outFolder, suffix=f'subhalo_diameter_{i}ER', paramRanges=paramRanges)
                
        np.save(parent_dir+f'image_diffs_{i}ER', image_diff)
        
    return


""" #> ANALYZE =======================
================================== """

#> loads every image_diffs.npy in outFolder, keyed by the cone diameter [ER]
def load_image_diffs(outFolder):
    
    #> imports
    import re
    import glob
    
    #> declarations
    path  = generate.dataDir + outFolder           # ./data/<outFolder>/
    files = glob.glob(path + '*/image_diffs*.npy')  # one per run folder
    
    #> loading
    diffs = {}
    for f in files:
        i        = int(re.search(r'image_diffs_(\d+)ER', f).group(1)) # diameter [ER]
        diffs[i] = np.load(f)                                         # (Nq, 4) arcsec
    
    #> sorted by diameter
    return dict(sorted(diffs.items()))


#> checks to see how the positions & number of images changes with subhalo window size
def analyze(outFolder, numSource, num_real):
    
    #> iterating thru realizations
    num_quads, mean_diffs = [], []
    for i in range(num_real):
        
        #> declarations
        folder = outFolder + f'realization_{i}/'
        
        #> loading image_diff files from outFolder
        diffs = load_image_diffs(folder)
        
        #> iterating thru ER windows
        num_quad, mean_diff = [], []
        for j, key in enumerate(diffs.keys()):
            num_quad.append(len(diffs[key]))
            mean_diff.append(np.median(diffs[key]))
        num_quads.append(num_quad)
        mean_diffs.append(mean_diff)
        
        
    num_quads = np.array(num_quads)
    mean_diffs = np.array(mean_diffs)
    print(num_quads)
    print(mean_diffs)
        
    return


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    print('> '+os.path.basename(__file__))
    
    #> outfolder (./data/<outFolder>/)
    
    
    #> declarations
    numGals   = 1
    numSource = 10
    redshifts = (0.5, 1.0)
    num_real = 10
    
    outFolder = '../../arrival_order/data/subhalo_radius_test/'
    
    #> iterating through subhalo realizations
    for i in range(num_real):
        
        folder = outFolder + f'realization_{i}'
    
        #> kwargs
        kwargs = {'method': 'lpot',
                  'seed': 42 + i,
                  'nfw_priors': False,
                  'hern_priors': False,
                  'outFolder': folder,
                  'redshifts': redshifts,
                  'order_comp': True}
        
        #> incrementing
        # func(numGals, numSource, **kwargs)
        
    analyze(outFolder, numSource, num_real)

    # end
# thank