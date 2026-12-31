#> file name: params.py
#> author: John Miller Jr
#> contains profile parameters + handles parameter parsing for opus
    
""" #> IMPORTS =======================
================================== """

#> reg imports
import os
import time
import numpy as np
from copy import deepcopy

#> modules
import cosmology
import modules.parse as parse
from modules.units import u; u = u()

#> truncated multivariate normal sampler
# from https://github.com/brunzema/truncated-mvn-sampler/blob/main/minimax_tilting_sampler.py
from modules.truncated_mvn_sampler.minimax_tilting_sampler import TruncatedMVN    


""" #> DECLARATIONS ==================
================================== """

#> where each prior's draws go in ranges
PRIOR_LOCS = {'hmf' : {'prof':  'nfw', 'param':       'logmass', 'sample':  'log10_M_vir', 'group':  'nfw'},
              'cmr' : {'prof':  'nfw', 'param': 'concentration', 'sample':        'c_vir', 'group':  'nfw'},
              'shmr': {'prof': 'hern', 'param':       'logmass', 'sample': 'log10_M_star', 'group': 'hern'},
              'msr' : {'prof': 'hern', 'param':        'effrad', 'sample':        'R_eff', 'group': 'hern'},}

#> non-profile keys of ranges
GLOBAL_KEYS = ['zl', 'zs', 'pix_arc', 'sigCrit', 'angDist']

#> non-param keys of profiles
META_KEYS = ['add', 'm', 'name', 'host']

#> sampling distributions for varied params
#  'dist': truncated normal, normal, truncated log10normal, log10normal, uniform
DISTS = ['tnorm', 'norm', 'tlognorm', 'lognorm', 'uni']


""" #> PARAM RANGES ==================
================================== """

#> returns the default profile input parameters
def paramRanges():
    
    #> profiles
    ranges = {
    'zl': 0.5,     # lens redshift
    'zs': 2.0,     # source redshift
    'pix_arc': 25, # pix/arc conversion
    'nfw': [ # nfw
           {'name': 'p01',
            'x0':            {'init':  0.0, 'min':-0.5, 'max':0.5, 'fit': False, 'dist': 'tnorm', 'std':  0.1, 'unit': 'kpc'},   # x center of profile 
            'y0':            {'init':  0.0, 'min':-0.5, 'max':0.5, 'fit': False, 'dist': 'tnorm', 'std':  0.1, 'unit': 'kpc'},   # y center of profile
            'logmass':       {'init': 13.2, 'min':  10, 'max': 14, 'fit': False, 'dist': 'tnorm', 'std': None},   # log_10(M) [solMass]
            'concentration': {'init':    7, 'min':   2, 'max': 10, 'fit': False, 'dist': 'tnorm', 'std': None},   # concentration []
            'axisrat':       {'init': 0.70, 'min':0.40, 'max':0.99,'fit': False, 'dist': 'tnorm', 'std':  0.1},   # axis ratio []
            'theta':         {'init':  0.0, 'min': 0.0, 'max':90.0,'fit': False, 'dist': 'tnorm', 'std': 18.0},   # position angle [deg]
            'add': True}],
    'hern': [ # hern
            {'name': 'p02',
             'x0':      {'init':  0.0, 'min':-0.1, 'max':0.1, 'fit': False, 'dist': 'tnorm', 'std': None},  # x center of profile 
             'y0':      {'init':  0.0, 'min':-0.1, 'max':0.1, 'fit': False, 'dist': 'tnorm', 'std': None},  # y center of profile
             'logmass': {'init': 11.3, 'min':   8, 'max': 12, 'fit': False, 'dist': 'tnorm', 'std': None},  # log_10(M) [solMass]
             'effrad':  {'init':    5, 'min': 0.5, 'max': 10, 'fit': False, 'dist': 'tnorm', 'std': None},  # R_E; effective radius [kpc]
             'axisrat': {'init':'p01', 'min':0.40, 'max':0.99,'fit': False, 'dist': 'tnorm', 'std': None},  # axis ratio []
             'theta':   {'init':  0.0, 'min':-180, 'max':180, 'fit': False, 'dist': 'tnorm', 'std': None},  # position angle [deg]
             'add': True}],
    'mult': [ # multipoles
            {'m': 1,  # m num
             'host':  'p02',  # attached profile (uses x0, y0, and theta ref; None=no ref, x-axis=theta zero point)
             'x0':    {'init':  0.0, 'min':-0.1, 'max': 0.1, 'fit': False, 'dist': 'tnorm', 'std': None},   # x center of profile 
             'y0':    {'init':  0.0, 'min':-0.1, 'max': 0.1, 'fit': False, 'dist': 'tnorm', 'std': None},   # y center of profile
             'norm':  {'init': 5e-3, 'min': 0.0, 'max':0.05, 'fit': False, 'dist': 'tlognorm','std': 0.6},   # normalization []
             'slope': {'init':  2.0, 'min': 2.0, 'max': 2.0, 'fit': False, 'dist': 'tnorm', 'std': None},   # slope []
             'theta': {'init':  0.0, 'min': -90, 'max':  90, 'fit': False, 'dist': 'uni',   'std': None},   # position angle [deg]
             'add': True},
            {'m': 3,  # m num
             'host':  'p02',  # attached profile (uses x0, y0, and theta ref; None=no ref, x-axis=theta zero point)
             'x0':    {'init':  0.0, 'min':-0.1, 'max': 0.1, 'fit': False, 'dist': 'tnorm', 'std': None},   # x center of profile 
             'y0':    {'init':  0.0, 'min':-0.1, 'max': 0.1, 'fit': False, 'dist': 'tnorm', 'std': None},   # y center of profile
             'norm':  {'init': 5e-3, 'min': 0.0, 'max':0.05, 'fit': False, 'dist': 'tnorm', 'std': None},   # normalization []
             'slope': {'init':  2.0, 'min': 2.0, 'max': 2.0, 'fit': False, 'dist': 'tnorm', 'std': None},   # slope []
             'theta': {'init':  0.0, 'min': -180,'max': 180, 'fit': False, 'dist': 'tnorm', 'std': None},   # position angle [deg]
             'add': True},
            {'m': 4,  # m num
             'host':  'p02',  # attached profile (uses x0, y0, and theta ref; None=no ref, x-axis=theta zero point)
             'x0':    {'init':  0.0, 'min':-0.1, 'max': 0.1, 'fit': False, 'dist': 'tnorm', 'std': None},   # x center of profile 
             'y0':    {'init':  0.0, 'min':-0.1, 'max': 0.1, 'fit': False, 'dist': 'tnorm', 'std': None},   # y center of profile
             'norm':  {'init': 5e-3, 'min': 0.0, 'max':0.05, 'fit': False, 'dist': 'tnorm', 'std': None},   # normalization []
             'slope': {'init':  2.0, 'min': 2.0, 'max': 2.0, 'fit': False, 'dist': 'tnorm', 'std': None},   # slope []
             'theta': {'init':  0.0, 'min': -180,'max': 180, 'fit': False, 'dist': 'tnorm', 'std': None},   # position angle [deg]
             'add': True}],
    'ex':   [ # ex shear
            {'norm':  {'init': 1e-2, 'min': 0.0, 'max': 0.1, 'fit': False, 'dist': 'tlognorm','std': 0.2},   # normalization []
             'theta': {'init': 0.0,  'min': -90, 'max':  90, 'fit': False, 'dist': 'uni',   'std': None},   # position angle [deg]
             'add': True}],
    'subh': [ # pyHalo subhalos (see ...)
            {'sigma_sub':      {'init':  0.5, 'min':  0.0, 'max':  0.2, 'fit': False, 'dist': 'tnorm', 'std': None}, # amplitude of the SHMF at 10^8 solM [# of halos / kpc^2] (will triger automatic scaling from Gannon et al. 2025)
             'shmf_log_slope': {'init':-1.93, 'min':-1.96, 'max': -1.9, 'fit': False, 'dist': 'tnorm', 'std': None}, # slope of the SHMF
             'log_mlow':       {'init':  6.0, 'min':  6.0, 'max': 10.0, 'fit': False, 'dist': 'tnorm', 'std': None}, # log base 10 of the minimum halo mass to render
             'log_mhigh':      {'init': 10.0, 'min':  6.0, 'max': 10.0, 'fit': False, 'dist': 'tnorm', 'std': None}, # log base 10 of the maximum halo mass to render
             'x0':            'p01',                                           # host halo x center [arcsec]
             'y0':            'p01',                                           # host halo y center [arcsec]
             'logmass':       'p01',                                           # parent halo log mass (check mdef!) 
             'concentration': 'p01',                                           # parent halo concentration (check mdef!)
             'cone_opening_angle_arcsec': None,                                # diameter of the cone to generate subhalos in arcsec (None=use cone_opening_angle_ER)
             'cone_opening_angle_ER': 6,                                       # diameter of the cone to generate subhalos in w.r.t. the Einstein radius of the lens
             'log_mbound_min': 5.0,                                            # log10 of the minimum bound mass kept [solMass] (None = keep all)
             'truncation_model_subhalos': 'TRUNCATION_GALACTICUS_ZINFALL',     # lens plane truncation model
             'concentration_model_subhalos': 'DIEMERJOYCE19',                  # lens plane subhalo concentration model
             'subhalo_spatial_distribution': 'UNIFORM',                        # subhalo spatial distribution ('UNIFORM' or 'PROJECTED_NFW' w/ r_tidal)
             'r_tidal':  None,                                                 # core size which is the % of halo scale radius (only used w/ PROJECTED_NFW)
             'add': False}],
    }
    
    return ranges

#> returns profile names (i.e., nfw='p01')
def profile_names(ranges):
    names = {}
    for profile in ranges:                  # each profile (nfw, etc.)
        if profile in GLOBAL_KEYS: continue # skipping redshifts & conversion
        if not isinstance(ranges[profile], list): continue
        for dic in ranges[profile]:         # each dic in profile array
            if 'name' in dic: names[dic['name']] = dic
    return names


#> prunes the non-varied params
def pruneParams(ranges=None):
    
    #> modules
    import modules.error as error
    
    #> default ranges if none provided
    if ranges is None: ranges = paramRanges()
    
    #> copying
    ranges = deepcopy(ranges)
    
    #> profile names
    all_names = profile_names(ranges)
    
    #> removing false adds
    for profile in ranges:
        if profile in GLOBAL_KEYS: continue # skipping redshifts & conversion
        ranges[profile] = [d for d in ranges[profile] if d['add']]
    names = profile_names(ranges) # saves name for dependant params
    
    #> iterating through ranges to create galaxy dict
    #> if not varied --> collapse
    #> if varied --> store path
    #> if dependant on another value --> store path
    varied_params, depend_params = [], []
    for profile in ranges:                          # each profile (nfw, etc.)
        if profile in GLOBAL_KEYS: continue         # skipping redshifts & conversion
        for j, dic in enumerate(ranges[profile]):   # each dic in profile array (i.e., [m1, m3, ...]) 
            for param in dic:                       # each param in dic
                if param in META_KEYS: continue     # params are not fit (skips)
                
                #> non-dicts: config values (kept as is) or plain links (i.e., subh logmass='p01')
                if not isinstance(dic[param], dict):
                    is_link = isinstance(dic[param], str) and dic[param] in all_names
                    if is_link: depend_params.append([param, dic, dic[param]])
                    continue
                
                if not dic[param]['fit']:           # if not fitting
                    dic[param] = dic[param]['init'] # sets to init
                    is_link = isinstance(dic[param], str) and dic[param] in all_names # links to another profile (i.e., hern val='p01')
                    if is_link: depend_params.append([param, dic, dic[param]])        # if param depends on another
                else: varied_params.append([profile, j, param, dic[param]]) # if param is varied
    
    #> verifyiny links (linked profile must be added)
    for param, dic, name in depend_params:
        if name not in names: error.phrase(f'{param} links to {name}, but {name} is not added')
    
    return ranges, varied_params, depend_params, names


#> toggles paramRanges based on paramDict values (i.e., galProfiles)
#  default ranges:  profiles not in paramDict are turned off
#  supplied ranges: profiles not in paramDict are kept as they are (i.e., only mult=[] removes the multipoles)
def toggleParams(paramDict, ranges=None):
    
    #> default ranges if none provided
    supplied = ranges is not None
    if not supplied: ranges = paramRanges()
    
    #> paramRanges' multipoles (templates for requested m that ranges does not have)
    default_mults = paramRanges()['mult']
    
    #> iterating through paramRanges
    for profile in ranges:                             # each profile (nfw, etc.)
        if profile in GLOBAL_KEYS: continue            # skipping redshifts & conversion
        if supplied and profile not in paramDict: continue # supplied ranges: not requested --> kept as is
        if profile != 'mult':               # if not mult
            ranges[profile][0]['add'] = paramDict.get(profile, False) # changing add bool (off if not requested)
        else:                       # multipoles
            mults = ranges[profile] + default_mults # multipole dicts (ranges' first, then paramRanges' m = 1, 3, 4)
            ranges[profile] = []                    # requested m (off if not requested)
            for m in paramDict.get(profile, []):
                
                #> m's own dict (ranges' first), otherwise paramRanges' m=4 
                dic = None
                for mult in mults:
                    if dic is None and mult['m'] == m: dic = mult
                if dic is None: dic = default_mults[2]
                
                #> copying (w/ requested m)
                dic = deepcopy(dic)
                dic['m'] = m
                ranges[profile].append(dic)
    
    return ranges
    

""" #> DICTIONARIES ==================
================================== """

#> returns prior dictionary (if drawing from priors)
def getPriorDict(nfw=False, hern=False, red=False, oh25=False, **kwargs):
    
    #> kwargs
    all_ = kwargs.get('all', None)
    
    #> default if drawing from priors
    priorDict = {'nfw' : nfw,  # halo mass function (hmf) + mass-concentration relation (cmr)
                 'hern': hern, # stellar-to-halo mass relation (shmr) + mass-size relation (msr)
                 'red' : red,  # redshift distribution
                 'oh25': oh25} # oh 2025 axis ratios (hern, nfw around it) + m=3, m=4 multipoles
    
    #> setting all
    if all_ is not None: priorDict = {key: all_ for key in priorDict}
    
    return priorDict


#> returns selection dictionary (selection effects used when drawing from priors)
def getSelDict(res=True, qcs=True, **kwargs):
    
    #> kwargs
    all_          = kwargs.get('all', None)            # sets every selection effect
    ER_resolution = kwargs.get('ER_resolution', 0.15)  # min einstein radius [arcsec]
    ER_max        = kwargs.get('ER_max', 2.5)          # max einstein radius [arcsec]
    
    #> selection effects
    selDict = {'res' : {'on': res,  'ER_resolution': ER_resolution, 'ER_max': ER_max}, # einstein radius: ER_resolution <= ER < ER_max & finite
               'qcs':  {'on': qcs}}                                  # quad cross section: random < q_area/q_area_max
    
    #> setting all
    if all_ is not None:
        for key in selDict:
            selDict[key]['on'] = all_
    
    return selDict


""" #> BPROFS SAMPLING ===============
================================== """

#> lower/upper bounds of the varied params inds (min, max; unless supplied)
def param_bounds(varied_params, inds, lb=None, ub=None):
    
    #> lower bound (min, unless supplied)
    if lb is None: lb = np.array([ varied_params[j][3]['min'] for j in inds ])
    else:          lb = np.array(lb)
    
    #> upper bound (max, unless supplied)
    if ub is None: ub = np.array([ varied_params[j][3]['max'] for j in inds ])
    else:          ub = np.array(ub)
    
    return lb, ub


#> truncated normal sampler of the varied params inds (tnorm, norm, tlognorm, lognorm) --> draw(n) (len(inds), n), lb
#  norm & lognorm params (unbounded): bounds -inf, inf
#  tlognorm & lognorm params  (logs): sampled in log10 (init = median; std & cov in dex), returned as 10**
def tnorm_sampler(varied_params, inds, unbounded=(), logs=(), **kwargs):
    
    #> modules
    import modules.error as error
    
    #> kwargs
    seed     = kwargs.get('seed', None)          # random seed
    verbose  = kwargs.get('verbose', False)      # prints mean, cov, & std
    mu       = kwargs.get('norm_mu', None)       # mean vector (default init)
    cov      = kwargs.get('norm_cov', None)      # covariance matrix
    std      = kwargs.get('norm_std', None)      # std vector (diagonal cov; ignored if norm_cov)
    std_perc = kwargs.get('norm_std_perc', 10)   # default std [% of param range]
    lb       = kwargs.get('norm_lb', None)       # truncation lower bounds (default min; tnorm only)
    ub       = kwargs.get('norm_ub', None)       # truncation upper bounds (default max; tnorm only)
    
    #> means (init, unless supplied)
    if mu is None: mu = np.array([ varied_params[j][3]['init'] for j in inds ])
    else:          mu = np.array(mu)
    
    #> bounds
    lb, ub = param_bounds(varied_params, inds, lb, ub)
    
    #> log params (tlognorm & lognorm)
    log = np.isin(inds, logs) # log params of inds
    if np.any(mu[log] <= 0) or np.any(lb[log] < 0): 
        error.phrase('tlognorm & lognorm params need init > 0 and min >= 0')
    mu, lb, ub = mu.astype(float), lb.astype(float), ub.astype(float)
    with np.errstate(divide='ignore'): # log10(0) --> -inf
        mu[log] = np.log10(mu[log])
        lb[log] = np.log10(lb[log])
        ub[log] = np.log10(ub[log])
    
    #> builds covariance
    #  options (in order):
    #  1. supplied (=cov)
    #  2. diagonal w/ 
    #     2a. norm_std
    #     2b. param's 'std'
    #     2c. std_perc % of the param range
    
    d = len(inds) # num dims
    if cov is not None: cov = np.array(cov).reshape(d,d)
    else:
        
        #> std of each param (norm_std, otherwise the param's 'std')
        if std is None: std = [ varied_params[j][3].get('std', None) for j in inds ]
        std = list(std)
        
        #> params w/o a std --> std_perc % of the param range
        rng = np.subtract(ub, lb) # param range
        for k in range(d):
            if std[k] is None: std[k] = rng[k] * std_perc / 100
        
        #> diagonal covariance
        std = np.array(std, dtype=float)
        cov = np.identity(d) * std**2 # squares std --> var
        
        #> checking (a log param w/ min = 0 has an infinite range)
        if not np.all(np.isfinite(std)): 
            error.phrase("default std is infinite (tlognorm/lognorm param w/ min = 0): set its 'std' [dex] or norm_std")
    
    #> norm & lognorm params (no truncation)
    free = np.isin(inds, unbounded)           # norm & lognorm params of inds
    lb   = np.where(free, -np.inf, lb)        # lower bounds
    ub   = np.where(free,  np.inf, ub)        # upper bounds
    
    #> if want to print cov and std
    if verbose:
        print('> The mean vector is:\n', mu)
        print('> The covariance matrix is:\n', cov)
        print('> The standard deviation vector is:\n', np.diag(cov)**0.5)
        print()
    
    #> sampling from a truncated multivariate normal
    tmvn = TruncatedMVN(mu, cov, lb, ub, seed=seed)
    def draw(n): 
        samples      = np.array(tmvn.sample(n))
        samples[log] = 10**samples[log] # log params --> 10**
        return samples
    
    #> lower bounds in the params' own units (log params --> 10**)
    lb_out      = lb.copy()
    lb_out[log] = 10**lb[log]
    
    return draw, lb_out


#> uniform sampler of the varied params inds --> draw(n) (len(inds), n), lb
def uni_sampler(varied_params, inds, uni_rng, **kwargs):
    
    #> kwargs
    verbose = kwargs.get('verbose', False) # prints bounds
    lb      = kwargs.get('uni_lb', None)   # lower bounds (default min)
    ub      = kwargs.get('uni_ub', None)   # upper bounds (default max)
    
    #> bounds
    lb, ub = param_bounds(varied_params, inds, lb, ub)
    
    #> if want to print bounds
    if verbose:
        print('> The uniform lower bounds are:\n', lb)
        print('> The uniform upper bounds are:\n', ub)
        print()
    
    #> sampling from a uniform dist
    def draw(n): return uni_rng.uniform(low=lb, high=ub, size=(n, len(inds))).T
    
    return draw, lb


#> sampler of every varied param --> draw(n) (d, n) in varied_params order, lb (d,)
def make_sampler(varied_params, **kwargs):
    
    #> modules
    import modules.error as error
    
    #> kwargs
    seed     = kwargs.get('seed', None)     # random seed
    dist_all = kwargs.get('dist_all', None) # sets the dist of every varied param
    
    #> checking dist_all
    if dist_all is not None and dist_all not in DISTS: 
        error.phrase(f"dist_all={dist_all} not understood. Please use one of {DISTS}")
    
    #> varied param indices of each dist
    groups = {dist: [] for dist in DISTS}
    for j, p in enumerate(varied_params):
        
        #> param's dist (default tnorm; dist_all overrides)
        if dist_all is None: dist = p[3].get('dist', 'tnorm')
        else:                dist = dist_all
        
        #> checking
        if dist not in DISTS: 
            error.phrase(f"dist={dist} of {p[0]} {p[2]} not understood. Please use one of {DISTS}")
        groups[dist].append(j)
    
    #> random generator of the uniform draws (seeded)
    uni_rng = np.random.default_rng(seed)
    
    #> dists w/o a sampler
    for dist in DISTS:
        if len(groups[dist]) and dist not in ['tnorm', 'norm', 'tlognorm', 'lognorm', 'uni']: 
            error.phrase(f'dist={dist} is in DISTS, but make_sampler has no sampler for it')
    
    #> varied param indices of the normal dists (one truncated normal)
    norms     = sorted(groups['tnorm'] + groups['norm'] + groups['tlognorm'] + groups['lognorm'])
    unbounded = groups['norm'] + groups['lognorm']     # bounds -inf, inf
    logs      = groups['tlognorm'] + groups['lognorm'] # sampled in log10
    
    #> sampler of each dist
    d         = len(varied_params)                     # num dims
    draws, lb = [], np.full(d, np.nan)                 # (inds, draw) of each sampler, lower bounds
    if len(norms):
        draw_norm, lb[norms] = tnorm_sampler(varied_params, norms, unbounded, logs, **kwargs)
        draws.append((norms, draw_norm))
    if len(groups['uni']):
        draw_uni, lb[groups['uni']] = uni_sampler(varied_params, groups['uni'], uni_rng, **kwargs)
        draws.append((groups['uni'], draw_uni))
    
    #> every varied param
    def draw(n):
        samples = np.empty((d, n))
        for inds, draw_dist in draws: samples[inds] = draw_dist(n)
        return samples
    
    return draw, lb


""" #> BPROFS PRIORS =================
================================== """

#> index of a varied param in varied_params (None if not varied; first profile of prof only)
def varied_index(varied_params, prof, param):
    for j, p in enumerate(varied_params):
        if p[0] == prof and p[1] == 0 and p[2] == param: return j
    return None


#> lookup inputs from the galaxy params: params of the priors that are off + axis ratio
def prior_inputs(ranges, varied_params, samples, priorDict, inds):
    
    #> modules
    import pandas as pd
    import modules.error as error
    
    #> inputs: params of the priors that are off (e.g., hmf off --> nfw logmass)
    inputs = []
    for loc in PRIOR_LOCS.values():
        if priorDict[loc['group']]: continue # drawn by the prior (not an input)
        inputs.append((loc['prof'], loc['param'], loc['sample']))
    
    #> + nfw and hern axis ratios for the lookup's q corrections
    if len(ranges['nfw']):  inputs.append(('nfw', 'axisrat', 'axisrat'))
    if len(ranges['hern']): inputs.append(('hern', 'axisrat', 'axisrat_h'))
    
    #> + ex shear (strength, angle) for the lookup's shear corrections
    if len(ranges.get('ex', [])): inputs += [('ex', 'norm', 'g'), ('ex', 'theta', 'tg')]
    
    #> galaxy values: sampled (if varied), otherwise the fixed value
    cols = {}
    for prof, param, col in inputs:
        if len(ranges[prof]) == 0: 
            error.phrase(f'{prof} priors are off, but there is no {prof} profile to take {param} from')
        j = varied_index(varied_params, prof, param)
        v = ranges[prof][0][param]
        if j is not None:            cols[col] = samples[j][inds]          # varied --> sampled values
        elif not isinstance(v, str): cols[col] = np.full(len(inds), float(v)) # fixed --> its value
    
    #> linked axis ratios (i.e., nfw = 'p02') copy the other
    for a, b in (('axisrat', 'axisrat_h'), ('axisrat_h', 'axisrat')):
        if a not in cols and b in cols: cols[a] = cols[b]
    
    return pd.DataFrame(cols)


#> draws from the priors --> df, redshifts, pix_arc
def sample_from_priors(numGals, ranges, varied_params, draws, **kwargs):
    
    #> modules
    import modules.priors as priors
    
    #> kwargs
    priorDict = kwargs.get('priorDict') # which priors are on
    
    #> varied draws
    samples = draws['samples'] # (d, numGals), edited in place by redraw (bprofiles reads it)
    draw    = draws['draw']    # sampler of every varied param
    lb      = draws['lb']      # lower bounds
    
    #> varied lookup inputs (params of the priors that are off; redrawing them changes the masses/sizes)
    varied_inputs = []
    for loc in PRIOR_LOCS.values():
        if priorDict[loc['group']]: continue # drawn by the prior (not an input)
        j = varied_index(varied_params, loc['prof'], loc['param'])
        if j is not None: varied_inputs.append(j)
    
    #> lower edge of the axis-ratio priors
    j_q   = [varied_index(varied_params, prof, 'axisrat') for prof in ('nfw', 'hern')]
    q_fix = [ranges[prof][0]['axisrat'] for prof in ('nfw', 'hern') if len(ranges[prof])]
    q_low = [lb[j] for j in j_q if j is not None] + [v for v in q_fix if isinstance(v, (int, float))]
    q_min = min(q_low) if q_low else None
    
    #> redraws the varied params of rejected galaxies --> their new lookup inputs
    def redraw(inds):
        samples[:, inds] = draw(len(inds))
        return prior_inputs(ranges, varied_params, samples, priorDict, inds)
    if not varied_inputs and j_q == [None, None]: redraw = None # nothing to redraw
    
    #> lookup inputs (values for priors that are off)
    df_in = prior_inputs(ranges, varied_params, samples, priorDict, np.arange(numGals))
    
    #> sampling (kwargs passed thru: priorDict, redshifts, mdef, seed, ...)
    df = priors.sample_priors(numGals, **(kwargs | {'df_in':       df_in,                  # values for priors that are off
                                                    'q_min':       q_min,                  # axis-ratio prior lower edge
                                                    'redraw_mass': len(varied_inputs) > 0, # redraw changes masses/sizes
                                                    'redraw':      redraw}))              # redraws rejected galaxies (or None)
    
    return df, df[['zl', 'zs']].to_numpy(), df['pix_arc']


""" #> BPROFS ========================
================================== """

#> galaxy params as arrays: one ranges dict, each varied or drawn param an array over the galaxies
def galaxy_arrays(numGals, ranges=None, **kwargs):
    
    #>>># KWARGS, EDITS, & CHECKS #<<<#
    
    #> modules
    import profiles
    import modules.error as error
    
    #> gets default ranges if none provided (copied, so the caller's ranges are not edited)
    ranges = paramRanges() if ranges is None else deepcopy(ranges)
    
    #> unpacking kwargs
    verbose   = kwargs.get('verbose', False)
    pix_arc   = kwargs.get('pix_arc', np.array([float(ranges['pix_arc'])] * numGals))
    cosmo     = kwargs.get('cosmo', u.cosmo)
    priorDict = kwargs.get('priorDict', getPriorDict())
    redshifts = kwargs.get('redshifts', None)
    mdef      = kwargs.get('mdef', 'vir')       # halo mass definition ('vir' or '200c')
    angles    = kwargs.get('oh25_angles', True) # oh 2025 multipole angles (False = paramRanges)
    oh25      = priorDict.get('oh25', False)
    pyhalo    = kwargs.get('pyhalo', True)      # pyhalo subhalos while building
    
    #> halo mass definition, 'vir' or '200c'
    if mdef not in ['vir', '200c']: 
        error.phrase(f"mdef={mdef} not understood. Please use 'vir' or '200c'")
    
    #> turns off the params that priors replace (not fit, init 0.0)
    for loc in PRIOR_LOCS.values():                # iterating thru each prior
        if not priorDict[loc['group']]: continue   # if not used, continue
        for prof in ranges[loc['prof']]:
            prof[loc['param']]['fit']  = False
            prof[loc['param']]['init'] = 0.0
    
    #> oh 2025 axis ratios
    q_nfw = ranges['nfw'][0]['axisrat'] if oh25 else None
    if oh25:
        for key in ('nfw', 'hern'): ranges[key][0]['axisrat'] |= {'fit': False, 'init': 0.0}
    
    #> ex shear drawn w/ the oh 2025 axis ratios (the selection depends on it)
    ex      = ranges.get('ex', [])
    shear   = {k: dict(ex[0][k]) for k in ('norm', 'theta')} if oh25 and len(ex) and ex[0]['add'] else None
    theta_h = ranges['hern'][0]['theta']['init'] if len(ranges.get('hern', [])) else 0.0
    if shear:
        for k in ('norm', 'theta'): ex[0][k]['fit'] = False
    
    #> same (zl, zs) for every galaxy (if not supplied & not drawn from priors)
    if (redshifts is None) and (not priorDict['red']):
        redshifts = np.tile([ranges['zl'], ranges['zs']], (numGals,1))
    
    
    #>>># GETTING RANGES #<<<#
    
    #> params in kpc (converted to arcsec per galaxy; default unit arcsec)
    kpc = []
    for key, profs in ranges.items():
        if not isinstance(profs, list): continue
        for j, d in enumerate([d for d in profs if d['add']]):
            units = {p: v['unit'] for p, v in d.items() if isinstance(v, dict) and 'unit' in v}
            if set(units.values()) - {'arcsec', 'kpc'}: error.phrase(f"{key} units {units} not understood. Please use 'arcsec' or 'kpc'")
            kpc += [(key, j, p) for p, unit in units.items() if unit == 'kpc']
            ux, uy = units.get('x0', 'arcsec'), units.get('y0', 'arcsec')
            if ux != uy: error.highlight(f'{key} x0 is in {ux} but y0 is in {uy}')
    
    #> pruning non-varied params
    ranges, varied_params, depend_params, names = pruneParams(ranges)
    
    #> print the varied params
    if verbose: 
        print('> The varied params are:')
        for var in varied_params: print(f'>   {var[0]}, {var[1]}, {var[2]}')
        print()
    
    
    #>>># SAMPLING #<<<#
    
    #> sampling 'fit'=True params by their dist (empty if there are no varied params)
    samples, draw, lb = np.empty((0, numGals)), None, None
    if len(varied_params):
        draw, lb = make_sampler(varied_params, **kwargs)             # sampler of every varied param
        samples  = draw(numGals)                                     # (d, numGals)
    
    #> drawing from priors (overwrites redshifts & pix_arc)
    df = None
    if any(priorDict.values()):
        draws = {'samples': samples,    # (d, numGals), edited in place by redraw
                 'draw':    draw,       # sampler of every varied param
                 'lb':      lb}         # lower bounds
        df, redshifts, pix_lut = sample_from_priors(numGals, 
                                                    ranges, 
                                                    varied_params, 
                                                    draws, 
                                                    **(kwargs | {'priorDict': priorDict, 
                                                                 'redshifts': redshifts, 
                                                                 'mdef': mdef,
                                                                 'oh25_nfw': q_nfw,
                                                                 'shear': shear,
                                                                 'theta_h': theta_h}))
        
        #> default pix_arc where there is no look-up ER
        pix_arc = np.where(np.isnan(pix_lut), float(ranges['pix_arc']), pix_lut)
    
    #>>># GALAXY ARRAYS #<<<#
    
    #> redshifts, pix_arc + cosmological params
    ranges['zl']      = np.array([r[0] for r in redshifts], dtype=float)
    ranges['zs']      = np.array([r[1] for r in redshifts], dtype=float)
    ranges['pix_arc'] = np.asarray(pix_arc, dtype=float)
    ranges['rhoc']    = cosmology.critDensity(ranges['zl'], cosmo=cosmo)                      # solMass/kpc^3
    ranges['sigCrit'] = cosmology.sigmaCrit_fast(ranges['zl'], ranges['zs'], cosmo=cosmo)     # solMass/kpc^2
    ranges['angDist'] = cosmology.angDist_fast(0*ranges['zl'], ranges['zl'], cosmo=cosmo)*1e3 # kpc
    
    #> varied params
    for j, (prof, ind, param, _) in enumerate(varied_params): ranges[prof][ind][param] = samples[j]
    
    #> prior draws (halo/stellar mass, concentration, R_e)
    for loc in PRIOR_LOCS.values():
        if df is None or not priorDict[loc['group']]: continue
        for prof in ranges[loc['prof']]: prof[loc['param']] = df[loc['sample']].to_numpy()
    
    #> oh 2025 axis ratios + m=3, m=4 multipoles
    if oh25:
        ranges['nfw'][0]['axisrat'], ranges['hern'][0]['axisrat'] = df['axisrat'].to_numpy(), df['axisrat_h'].to_numpy()
        for prof in ranges.get('mult', []):
            if prof['m'] in (3, 4):            prof['norm']  = df[f"a{prof['m']}"].to_numpy()
            if prof['m'] in (3, 4) and angles: prof['theta'] = df[f"theta{prof['m']}"].to_numpy()
    
    #> ex shear drawn w/ the axis ratios
    if shear: ranges['ex'][0]['norm'], ranges['ex'][0]['theta'] = df['g'].to_numpy(), df['theta_g'].to_numpy()
    
    #> params in kpc
    for key, j, p in kpc: ranges[key][j][p] = ranges[key][j][p]*(u.arc_rad/ranges['angDist']) # kpc --> arcsec
    
    #> depend params (i.e., hern axisrat = 'p01' --> nfw axisrat)
    for param, dic, name in depend_params: dic[param] = names[name][param]
    
    #> calculated params
    deltas = cosmology.densityContrast(ranges['zl'], cosmo=cosmo) if mdef == 'vir' else np.full(numGals, 200.)
    for prof in ranges.get('nfw', []):  profiles.nfw_params(prof, ranges['rhoc'], deltas) # radius, rho0
    for prof in ranges.get('hern', []): profiles.hern_params(prof)                        # radius, norm
    
    #> multipoles
    ER    = np.full(numGals, np.nan) # look-up ER [arcsec]
    names = profile_names(ranges)
    if df is not None: ER = df['ER'].to_numpy()
    for prof in ranges.get('mult', []):
        host = prof.get('host', None)
        if host is not None and host not in names: error.phrase(f'multipole host {host} is not added')
        profiles.mult_params(prof, {'ER': ER}, names.get(host))
    
    return ranges | {'_n': numGals, '_ER': ER}


#> one galaxy dict per index of the galaxy arrays (+ pyhalo subhalos from each galaxy's einstein radius)
def galaxy_dicts(G, idx, ER=None, **kwargs):
    
    #> modules
    import profiles
    
    #> unpacking kwargs
    mdef   = kwargs.get('mdef', 'vir')    # halo mass definition
    cosmo  = kwargs.get('cosmo', u.cosmo) # cosmology
    pyhalo = kwargs.get('pyhalo', True)   # pyhalo subhalos
    
    #> galaxy i's value of a param
    n    = G['_n']
    pick = lambda v, i: v[i] if isinstance(v, np.ndarray) and v.shape == (n,) else v
    
    #> each galaxy
    gals = []
    for i in idx:
        gal = {}
        for k, v in G.items():
            if k.startswith('_'):    continue
            if isinstance(v, list): gal[k] = [{p: pick(x, i) for p, x in d.items()} for d in v]
            else:                   gal[k] = pick(v, i)
        subhs = gal.get('subh', [])
        if not pyhalo: subhs = []
        for prof in subhs: profiles.subh_params(prof, {'ER': ER[i]}, gal, mdef, cosmo)
        gals.append(gal)
    
    return gals


#> andata einstein radii + quad areas of the galaxy arrays (exact ray caustics outside the training ranges)
def andata_values(G, loc):
    
    #> modules
    import modules.andata.network as network
    
    #> network
    X       = network.features(G)
    ER, A_q = network.predict(X, loc)
    
    #> outside the training ranges
    out = network.out_of_range(X, loc)
    if len(out): ER[out], A_q[out] = network.lens_values(galaxy_dicts(G, out, pyhalo=False), loc)
    
    return ER, A_q # arcsec, arcsec^2


#> galaxies from the ranges + priors: no selection, andata selection, or look-up selection (selector='lookup')
def bprofiles(numGals, ranges=None, **kwargs):
    
    #> modules
    import modules.andata.network as network
    
    #> unpacking kwargs
    selDict  = kwargs.get('selDict', getSelDict(all=False)) # selection effects (none unless given)
    selector = kwargs.get('selector', 'andata')             # 'andata' or 'lookup' selection
    loc      = kwargs.get('andata_loc', network.loc)        # weights file
    pyhalo   = kwargs.get('pyhalo', True)                   # pyhalo subhalos
    
    #> andata selection
    sel_on = selDict['res']['on'] or selDict['qcs']['on']
    if sel_on and selector == 'andata': return andata_select(numGals, ranges, **kwargs)
    
    #> galaxy arrays (look-up selection in the prior draws)
    G = galaxy_arrays(numGals, ranges, **kwargs)
    
    #> einstein radii of the subhalo cones (look-up, else andata)
    ER   = G['_ER']
    subh = pyhalo and len(G.get('subh', [])) > 0
    if subh and not np.all(np.isfinite(ER)): ER = andata_values(G, loc)[0]
    
    return galaxy_dicts(G, range(numGals), ER, **kwargs)


#> redshifts + halo masses of n candidates, each kept w/ probability E/E_max of the andata envelope
def envelope_draws(n, zin, env, **kwargs):
    
    #> modules
    import modules.priors as priors
    import modules.andata.network as network
    
    #> halo cdf table
    ccosmo = cosmology.colossus_cosmology(kwargs.get('cosmo', u.cosmo))
    h      = ccosmo.H0 / 100
    table  = priors.halo_cdf_table(h, ccosmo.Om0, kwargs.get('hmf_log10Mmin', 11.5), kwargs.get('hmf_log10Mmax', 14.5),
                                   kwargs.get('mdef', 'vir'), kwargs.get('hmf_ngrid', 4096))
    
    #> drawing until every candidate is kept
    z, logM, E = np.zeros((n, 2)), np.zeros(n), np.zeros(n)
    todo = np.arange(n)
    while len(todo):
        zt   = priors.draw_redshifts(len(todo), **(kwargs | {'redshifts': None if zin is None else zin[todo]}))
        mt   = priors.hmf_draw(zt[:,0], table, h)
        et   = network.envelope_at(zt[:,0], zt[:,1], mt, env)
        keep = np.random.random(len(todo))*env['E_max'] < et
        z[todo[keep]], logM[todo[keep]], E[todo[keep]] = zt[keep], mt[keep], et[keep]
        todo = todo[~keep]
    
    return z, logM, E


#> galaxies drawn from the priors, selected by andata (candidates as arrays, dicts for the accepted only)
def andata_select(numGals, ranges=None, **kwargs):
    
    #> modules
    import newtlens
    import modules.error as error
    import modules.andata.network as network
    
    #> unpacking kwargs
    selDict   = kwargs.get('selDict', getSelDict())                                  # selection effects
    redshifts = kwargs.get('redshifts', None)                                        # kept when redrawing
    seed      = kwargs.get('seed', None)                                             # random seed
    nph       = kwargs.get('nph', 50)                                                # half pixel grid width
    rpix      = kwargs.get('r_pix_percentage', 0.5)                                  # ER fraction of nph
    loc       = kwargs.get('andata_loc', network.loc)                                # weights file
    maxTries  = kwargs.get('maxTries', 10000)                                        # rejection rounds
    max_cands = kwargs.get('max_cands', 10_000)                                      # candidates per round
    aref_max  = kwargs.get('aref_max', None)                                         # global quad-area normalization [arcsec^2]
    env_on    = kwargs.get('andata_env', True)                                       # (zl, zs, log10 M_vir) quad-area envelope, if tabulated
    pix_in    = kwargs.get('pix_arc', None)                                          # supplied pix/arcsec
    
    #> declarations
    res, qcs = selDict['res'], selDict['qcs']
    ER_max   = res.get('ER_max', 2.5) if res['on'] else np.inf
    gals     = np.empty(numGals, dtype=object)
    pending  = np.arange(numGals)
    nclip    = 0
    nfail    = 0
    K        = 8
    
    #> supplied redshifts (kept for every candidate of their galaxy)
    zin   = None if redshifts is None else np.broadcast_to(np.array(redshifts, dtype=object).reshape(-1, 2), (numGals, 2))
    given = np.zeros(numGals, dtype=bool) if zin is None else ~np.all(zin == None, axis=1)
    
    #> envelope: quad-area selection w/ prior halo masses + redshifts
    pD      = kwargs.get('priorDict', getPriorDict())
    drawn   = pD.get('nfw') and pD.get('hern') and (pD.get('red') or given.all())
    env     = None
    if env_on and qcs['on'] and drawn: env = network.envelope(loc, ER_max)
    use_env = env is not None
    
    #> global quad-area normalization (drawn redshifts)
    if aref_max is None: aref_max = network.aref_rows(ER_max, loc)['A_q_max'].max() # arcsec^2
    
    #> rejection rounds (K candidates per pending galaxy)
    for r in range(maxTries):
        
        #> candidates of the pending galaxies (no lookup selection, supplied redshifts kept)
        K     = int(min(K, max(1, max_cands // len(pending))))
        cand  = np.repeat(pending, K)
        z     = None if zin is None else zin[cand]
        s     = None if seed is None else int(np.random.SeedSequence([seed, r]).generate_state(1)[0])
        
        #> envelope: redshifts + halo masses first (own seed)
        logM = None
        if use_env and seed is not None: np.random.seed(np.random.SeedSequence([seed, r, 1]).generate_state(1)[0])
        if use_env: z, logM, E = envelope_draws(len(cand), z, env, **kwargs)
        
        #> galaxy arrays
        kw = kwargs | {'redshifts': z, 'log10_M_vir': logM, 'seed': s, 'selDict': getSelDict(all=False)}
        if pix_in is not None: kw['pix_arc'] = np.asarray(pix_in)[cand]
        G  = galaxy_arrays(len(cand), ranges, **kw)
        
        #> envelope halo masses kept by every candidate
        kept = not use_env or np.allclose(G['nfw'][0]['logmass'], logM)
        if not kept: error.phrase('andata envelope: the galaxies did not keep the drawn halo masses (run w/ andata_env=False)')
        
        #> einstein radii + quad areas
        ER, A_q = andata_values(G, loc)
        zl, zs  = G['zl'], G['zs']
        
        #> selection (per-bin normalization for supplied redshifts, global for drawn ones)
        acc = np.ones(len(cand), dtype=bool)
        if res['on']: acc &= (ER >= res.get('ER_resolution', 0.15)) & (ER < ER_max)
        if qcs['on']:
            A_ref  = np.where(given[cand], network.aref(zl, zs, loc, ER_max), aref_max) # arcsec^2
            if use_env: A_ref = E
            p      = A_q/A_ref
            nclip += int(np.sum(acc & (p > 1)))
            acc   &= np.random.random(len(cand)) < p
        
        #> first accepted candidate of each galaxy
        A    = acc.reshape(len(pending), K)
        has  = A.any(axis=1)
        take = np.arange(len(pending))*K + np.where(has, A.argmax(axis=1), K - 1)
        
        #> last round: the never accepted are kept (their last candidate)
        if r == maxTries - 1: nfail = int(np.sum(~has))
        if nfail: has[:] = True
        
        #> accepted galaxies: dicts (+ subhalos), pixel scale
        pa = newtlens.pixel_scale(ER, nph, rpix) # pix/arcsec
        for i, c, b in zip(pending[has], take[has], galaxy_dicts(G, take[has], ER, **kwargs)):
            if np.isfinite(pa[c]): b['pix_arc'] = pa[c]
            gals[i] = b
        
        #> still pending
        pending = pending[~has]
        if not len(pending): break
        K = 2*K
    
    #> warnings
    if nfail: error.highlight(f'Could not find accepted samples for {nfail} galaxies')
    if nclip: error.highlight(f'{nclip} galaxies had A_q above A_ref (selected w/ probability 1)')
    
    return list(gals)


""" #> GRID ==========================
================================== """

#> returns grid
def grid(nph):
    w_range = np.arange(-nph, nph, 1, dtype=float)
    xgrid, ygrid = np.meshgrid(w_range, w_range)
    return xgrid, ygrid
    

""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    print('> '+os.path.basename(__file__))
    
    #> import for test
    import plot
    import generate
    
    profiles = paramRanges()
    parse.toJSON('paramRanges-2', profiles)
    
    #> grid declarations
    nph = 50
    
    numgals = 1
    
    profiles = bprofiles(numgals)
    
    #> finding images (newton method)
    srt = time.time()
    out = generate.genQuadNewt(profiles[0], 1, nph=nph)

    plot.kappa(profiles[0], nph=nph, images=out['images'])
    
    print(time.time()-srt)
    print((time.time()-srt)/numgals)
    

    # end
# thank
