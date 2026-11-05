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
GLOBAL_KEYS = ['zl', 'zs', 'pix_arc']

#> non-param keys of profiles
META_KEYS = ['add', 'm', 'name']


""" #> PARAM RANGES ==================
================================== """

#> returns the default profile input parameters
def paramRanges():
    
    #> profiles
    ranges = {'zl': 0.5,     # lens redshift
              'zs': 1.0,     # source redshift
              'pix_arc': 60, # pix/arc conversion
              'nfw': [ # nfw
                     {'name': 'p01',
                      'x0':            {'init':  0.0, 'min':-0.1, 'max':0.1, 'fit': False},   # x center of profile 
                      'y0':            {'init':  0.0, 'min':-0.1, 'max':0.1, 'fit': False},   # y center of profile
                      'logmass':       {'init':   13, 'min':  10, 'max': 14, 'fit': False},   # log_10(M) [solMass]
                      'concentration': {'init':    7, 'min':   2, 'max': 10, 'fit': False},   # concentration []
                      'axisrat':       {'init': 0.85, 'min': 0.5, 'max':0.95,'fit': False},   # axis ratio []
                      'theta':         {'init':  0.0, 'min': 0.0, 'max':90.0,'fit': False},   # position angle [deg]
                      'add': True}],
              'hern': [ # hern
                      {'name': 'p02',
                       'x0':      {'init':  0.0, 'min':-0.1, 'max':0.1, 'fit': False},  # x center of profile 
                       'y0':      {'init':  0.0, 'min':-0.1, 'max':0.1, 'fit': False},  # y center of profile
                       'logmass': {'init': 11.1, 'min':   8, 'max': 12, 'fit': False},  # log_10(M) [solMass]
                       'effrad':  {'init':    5, 'min': 0.5, 'max': 10, 'fit': False},  # R_E; effective radius [kpc]
                       'axisrat': {'init':'p01', 'min': 0.5, 'max':0.95,'fit': False},  # axis ratio []
                       'theta':   {'init':  0.0, 'min':-180, 'max':180, 'fit': False},  # position angle [deg]
                       'add': True}],
              'mult': [ # multipoles
                      {'m': 1,  # m num
                       'x0':    {'init':'p02', 'min':-0.1, 'max': 0.1, 'fit': False},   # x center of profile 
                       'y0':    {'init':'p02', 'min':-0.1, 'max': 0.1, 'fit': False},   # y center of profile
                       'norm':  {'init': 5e-3, 'min': 0.0, 'max':0.05, 'fit': False},   # normalization []
                       'slope': {'init':  2.0, 'min': 2.0, 'max': 2.0, 'fit': False},   # slope []
                       'theta': {'init':  0.0, 'min': 0.0, 'max':  90, 'fit': False},   # position angle [deg]
                       'add': True},
                      {'m': 3,  # m num
                       'x0':    {'init':'p02', 'min':-0.1, 'max': 0.1, 'fit': False},   # x center of profile 
                       'y0':    {'init':'p02', 'min':-0.1, 'max': 0.1, 'fit': False},   # y center of profile
                       'norm':  {'init': 5e-3, 'min': 0.0, 'max':0.05, 'fit': False},   # normalization []
                       'slope': {'init':  2.0, 'min': 2.0, 'max': 2.0, 'fit': False},   # slope []
                       'theta': {'init':  0.0, 'min': -180,'max': 180, 'fit': False},   # position angle [deg]
                       'add': True},
                      {'m': 4,  # m num
                       'x0':    {'init':'p02', 'min':-0.1, 'max': 0.1, 'fit': False},   # x center of profile 
                       'y0':    {'init':'p02', 'min':-0.1, 'max': 0.1, 'fit': False},   # y center of profile
                       'norm':  {'init': 5e-3, 'min': 0.0, 'max':0.05, 'fit': False},   # normalization []
                       'slope': {'init':  2.0, 'min': 2.0, 'max': 2.0, 'fit': False},   # slope []
                       'theta': {'init':  0.0, 'min': -180,'max': 180, 'fit': False},   # position angle [deg]
                       'add': True}],
              'ex':   [ # ex shear
                      {'norm':  {'init': 1e-2, 'min': 0.0, 'max':0.03, 'fit': False},   # normalization []
                       'theta': {'init': 0.0,  'min':-180, 'max': 180, 'fit': False},   # position angle [deg]
                       'add': True}],
              'subh': [ # pyHalo subhalos (see ...)
                      {'sigma_sub':      {'init': 0.01, 'min':  0.0, 'max':  0.1, 'fit': False}, # amplitude of the SHMF at 10^8 solM [# of halos / kpc^2] (will triger automatic scaling from Gannon et al. 2025)
                       'shmf_log_slope': {'init':-1.93, 'min':-1.96, 'max': -1.9, 'fit': False}, # slope of the SHMF
                       'log_mlow':       {'init':  6.0, 'min':  6.0, 'max': 10.0, 'fit': False}, # log base 10 of the minimum halo mass to render
                       'log_mhigh':      {'init': 10.0, 'min':  6.0, 'max': 10.0, 'fit': False}, # log base 10 of the maximum halo mass to render
                       'r_tidal':        {'init': 0.25, 'min':  0.0, 'max':  0.5, 'fit': False}, # core size which is the % of halo scale radius 
                       'cone_opening_angle_ER': 3,                                               # diameter of the cone to generate subhalos in w.r.t. the Einstein radius of the lens
                       'truncation_model_subhalos': 'TRUNCATION_GALACTICUS_ZINFALL',             # lens plane truncation model
                       'concentration_model_subhalos': 'DIEMERJOYCE19',                          # lens plane subhalo concentration model
                       'add': True}],
    }
    
    return ranges

#> returns profile names (i.e., nfw='p01')
def profile_names(ranges):
    names = {}
    for profile in ranges:                  # each profile (nfw, etc.)
        if profile in GLOBAL_KEYS: continue # skipping redshifts & conversion
        for dic in ranges[profile]:         # each dic in profile array
            if 'name' in dic: names[dic['name']] = dic
    return names

#> true if value links to another profile (i.e., hern val='p01')
def is_link(value, all_names):
    return isinstance(value, str) and value in all_names

#> checks link is in names
def check_links(depend_params, names):
    import modules.error as error
    for param, dic, name in depend_params:
        if name not in names: error.phrase(f'{param} links to {name}, but {name} is not added')


#> prunes the non-varied params
def pruneParams(ranges=None):
    
    #> gets default ranges if none provided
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
                if not isinstance(dic[param], dict): continue # skipping non-dicts
                if not dic[param]['fit']:           # if not fitting
                    dic[param] = dic[param]['init'] # sets to init
                    if is_link(dic[param], all_names): depend_params.append([param, dic, dic[param]]) # if param depends on another
                else: varied_params.append([profile, j, param, dic[param]]) # if param is varied
    
    #> verifyiny links
    check_links(depend_params, names)
    
    return ranges, varied_params, depend_params, names


#> multipole dict for m (its own paramRanges entry, otherwise the first multipole's)
def mult_template(mults, m):
    for dic in mults:
        if dic['m'] == m: return deepcopy(dic)
    return deepcopy(mults[0]) | {'m': m}


#> toggles paramRanges (and prunes) based on paramDict values
def toggleParams(paramDict, ranges=None):
    
    #> gets default ranges if none provided
    if ranges is None: ranges = paramRanges()
    
    #> iterating through paramRanges
    for profile in ranges:                  # each profile (nfw, etc.)
        if profile in GLOBAL_KEYS: continue # skipping redshifts & conversion
        if profile != 'mult': # if not mult
            ranges[profile][0]['add'] = paramDict.get(profile, False) # changing add bool (off if not requested)
        else:
            mults = ranges[profile] # multipole dicts in paramRanges (m = 1, 3, 4)
            ranges[profile] = [mult_template(mults, m) for m in paramDict.get(profile, [])] # each requested m (off if not requested)
    
    return ranges
    

""" #> DICTIONARIES ==================
================================== """

#> returns prior dictionary (if drawing from priors)
def getPriorDict(nfw=False, hern=False, red=False, **kwargs):
    
    #> modules
    import modules.error as error
    
    #> kwargs
    all_ = kwargs.get('all', None)
    
    #> older individual keys (hmf & cmr --> nfw, shmr & msr --> hern; must be turned on/off together)
    for group, keys in {'nfw': ['hmf', 'cmr'], 'hern': ['shmr', 'msr']}.items():
        old = [kwargs[k] for k in keys if k in kwargs]
        if len(old) == 0: continue
        if len(old) == 1 or old[0] != old[1]: error.phrase(f'{keys[0]} and {keys[1]} must be turned on/off together (use {group}=)')
        if group == 'nfw': nfw = nfw or old[0]
        if group == 'hern': hern = hern or old[0]
    
    #> default if drawing from priors
    priorDict = {'nfw' : nfw,  # halo mass function (hmf) + mass-concentration relation (cmr)
                 'hern': hern, # stellar-to-halo mass relation (shmr) + mass-size relation (msr)
                 'red' : red}  # redshift distribution
    
    #> setting all
    if all_ is not None:
        for key in priorDict:
            priorDict[key] = all_
    
    return priorDict


#> returns selection dictionary (which selection effects reject galaxies when drawing from priors)
def getSelDict(res=True, slcs=True, **kwargs):
    
    #> kwargs
    all_          = kwargs.get('all', None)            # sets every selection effect
    ER_resolution = kwargs.get('ER_resolution', 0.15)  # min einstein radius [arcsec]
    
    #> selection effects
    selDict = {'res' : {'on': res,  'ER_resolution': ER_resolution}, # resolution: ER >= ER_resolution & finite
               'slcs': {'on': slcs}}                                 # quad cross section: random < q_area/q_area_max
    
    #> setting all
    if all_ is not None:
        for key in selDict:
            selDict[key]['on'] = all_
    
    return selDict


""" #> BPROFS SETUP ==================
================================== """

#> turns off the params that priors replace (not fit, init 0.0)
def apply_priors(ranges, priorDict):
    if not any(priorDict.values()): return ranges # if there are no priors
    for loc in PRIOR_LOCS.values():                # iterating thru each prior
        if not priorDict[loc['group']]: continue   # if not used, continue
        for prof in ranges[loc['prof']]:
            prof[loc['param']]['fit']  = False
            prof[loc['param']]['init'] = 0.0
    return ranges


#> halo mass definition, 'vir' or '200c'
def check_mdef(mdef='vir'):
    import modules.error as error
    if mdef not in ['vir', '200c']: 
        error.phrase(f"mdef={mdef} not understood. Please use 'vir' or '200c'")
    return mdef


#> same (zl, zs) for every galaxy (if not supplied & not drawn from priors)
def default_redshifts(numGals, ranges, priorDict, redshifts=None):
    if (redshifts is None) and (not priorDict['red']):
        redshifts = np.tile([ranges['zl'], ranges['zs']], (numGals,1))
    return redshifts


""" #> BPROFS SAMPLING ===============
================================== """

#> mean vector & lower/upper bounds of the varied params (init, min, max; unless supplied)
def sample_bounds(varied_params, mu=None, lb=None, ub=None):
    mu = np.array([ p[3]['init'] for p in varied_params ]) if mu is None else np.array(mu) # means (init)
    lb = np.array([ p[3]['min']  for p in varied_params ]) if lb is None else np.array(lb) # lower bound (min)
    ub = np.array([ p[3]['max']  for p in varied_params ]) if ub is None else np.array(ub) # upper bound (max)
    return mu, lb, ub


#> covariance matrix of the truncated gaussian
#  default: identity w/ std = std_range_perc % of the param range
def tgaus_cov(lb, ub, cov=None, std_range_perc=10):
    d = len(lb) # num dims
    if cov is not None: return np.array(cov).reshape(d,d)
    rng = np.subtract(ub, lb)                               # param range
    return np.identity(d) * (rng * std_range_perc / 100)**2 # squares std --> var


#> samples the varied params --> samples (d, numGals), tmvn (None if uniform)
def sample_varied(numGals, mu, cov, lb, ub, uniform=False, seed=None, verbose=False):
    
    #> if wanting a uniform distribution
    if uniform: return np.random.uniform(low=lb, high=ub, size=(numGals, len(lb))).T, None
    
    #> if want to print cov and std
    if verbose:
        print('> The mean vector is:\n', mu)
        print('> The covariance matrix is:\n', cov)
        print('> The standard deviation vector is:\n', np.diag(cov)**0.5)
        print()
    
    #> sampling from a truncated multivariate normal
    tmvn    = TruncatedMVN(mu, cov, lb, ub, seed=seed)
    samples = np.array(tmvn.sample(numGals))
    
    return samples, tmvn


#> draws from the priors
def sample_from_priors(numGals, ranges, varied_params, draws, **kwargs):
    
    #> modules
    import priors # importing priors
    import pandas as pd
    import modules.error as error
    
    #> kwargs
    priorDict = kwargs.get('priorDict')       # which priors are on
    redshifts = kwargs.get('redshifts', None) # (numGals, 2) or None
    mdef      = kwargs.get('mdef')            # halo mass definition
    
    #> varied draws (samples is edited in place by redraw)
    samples = draws['samples']
    tmvn    = draws['tmvn']
    lb      = draws['lb']
    ub      = draws['ub']
    uniform = draws['uniform']
    d       = len(varied_params) # num dims
    
    #> axis ratio: varied index + lower edge of its prior (p_quad normalization)
    jq = [k for k, p in enumerate(varied_params) if p[0] == 'nfw' and p[1] == 0 and p[2] == 'axisrat']
    q_min = lb[jq[0]] if jq else (float(ranges['nfw'][0]['axisrat']) if len(ranges['nfw']) else None)
    
    #> galaxy values of the prior inputs whose priors are off (sampled or fixed paramRanges)
    def prior_inputs(inds):
        cols = {}
        for key in PRIOR_LOCS:
            if priorDict[PRIOR_LOCS[key]['group']]: continue
            prof, param, col = PRIOR_LOCS[key]['prof'], PRIOR_LOCS[key]['param'], PRIOR_LOCS[key]['sample']
            if len(ranges[prof]) == 0: error.phrase(f'{prof} priors are off, but there is no {prof} profile to take {param} from')
            j = [k for k, p in enumerate(varied_params) if p[0] == prof and p[1] == 0 and p[2] == param]
            cols[col] = samples[j[0]][inds] if j else np.full(len(inds), float(ranges[prof][0][param]))
        
        #> axis ratio (nfw; hern shares it) for the look-up corrections
        if len(ranges['nfw']): cols['axisrat'] = samples[jq[0]][inds] if jq else np.full(len(inds), float(ranges['nfw'][0]['axisrat']))
        return pd.DataFrame(cols)
    
    #> redraws the varied params of rejected galaxies (only if a prior input is varied)
    def redraw(inds):
        if not uniform: samples[:, inds] = np.array(tmvn.sample(len(inds)))
        else: samples[:, inds] = np.random.uniform(low=lb, high=ub, size=(len(inds), d)).T
        return prior_inputs(inds)
    varied_inputs = [p for p in varied_params if any((not priorDict[v['group']]) and p[0] == v['prof'] and p[1] == 0 and p[2] == v['param']
                                                     for v in PRIOR_LOCS.values())]
    
    #> sampling (kwargs passed thru; updated w/ the values set here)
    df = priors.sample_priors(numGals, **(kwargs | {'priorDict': priorDict,                                 # what to draw
                                                    'redshifts': redshifts,                                 # (numGals, 2) or None
                                                    'mdef':      mdef,                                      # halo mass definition
                                                    'df_in':     prior_inputs(np.arange(numGals)),          # values for priors that are off
                                                    'q_min':     q_min,                                     # axis-ratio prior lower edge
                                                    'redraw_mass': bool(len(varied_inputs)),                # redraw changes masses
                                                    'redraw':    redraw if (len(varied_inputs) or jq) else None}))  # redraws rejected galaxies
    
    return df, df[['zl', 'zs']].to_numpy(), df['pix_arc']


""" #> BPROFS HELPERS ================
================================== """

#> sets galaxy i's varied params
def set_varied(ranges, varied_params, samples, i):
    for j, p in enumerate(varied_params):
        prof, ind, param, _ = p
        ranges[prof][ind][param] = samples[j][i]
    return ranges


#> sets galaxy i's prior draws (halo/stellar mass, concentration, R_e)
def set_prior_draws(ranges, df, i, priorDict):
    if not any(priorDict.values()): return ranges  # if there are no priors
    for loc in PRIOR_LOCS.values():                # iterating thru each prior
        if not priorDict[loc['group']]: continue   # if not used, continue
        for prof in ranges[loc['prof']]:
            prof[loc['param']] = df.loc[i][loc['sample']]
    return ranges


#> sets the depend params (i.e., hern axisrat = 'p01' --> nfw axisrat)
def set_depend(depend_params, names):
    for j, p in enumerate(depend_params):
        param, dic, name = p
        dic[param] = names[name][param] # names[dependant_name][dependant_param]


#> calculates cosmological params
def set_cosmo(ranges, cosmo):
    ranges['rhoc']    = cosmology.critDensity(ranges['zl'], cosmo=cosmo)              # solMass/kpc^3
    ranges['sigCrit'] = cosmology.sigmaCrit(ranges['zl'], ranges['zs'], cosmo=cosmo)  # solMass/kpc^2
    ranges['angDist'] = cosmology.angDist(0, ranges['zl'], cosmo=cosmo) * 1e3         # kpc
    return ranges


#> adding calculated params
def set_derived(ranges, mdef, cosmo):
    
    #> modules
    import profiles
    
    #> density contrast from the halo mass definition
    if mdef == 'vir': delta = cosmology.densityContrast(ranges['zl'], cosmo=cosmo)
    else: delta = 200.
    
    #> calculated params
    for prof in ranges.get('nfw', []):  profiles.nfw_params(prof, ranges['rhoc'], delta)    # radius, rho0
    for prof in ranges.get('hern', []): profiles.hern_params(prof)                          # radius, norm
    
    return ranges


""" #> BPROFS ========================
================================== """

#> returns batch profiles based on parameter ranges
def bprofiles(numGals, ranges=None, **kwargs):
    
    #>>># KWARGS, EDITS, & CHECKS #<<<#
    
    #> gets default ranges if none provided (copied, so the caller's ranges are not edited)
    ranges = paramRanges() if ranges is None else deepcopy(ranges)
    
    #> unpacking kwargs
    verbose   = kwargs.get('verbose', False)
    seed      = kwargs.get('seed', None)
    pix_arc   = kwargs.get('pix_arc', np.array([float(ranges['pix_arc'])] * numGals))
    uniform   = kwargs.get('uniform', False)
    cosmo     = kwargs.get('cosmo', u.cosmo)
    mu        = kwargs.get('mu', None)
    cov       = kwargs.get('cov', None)
    ub        = kwargs.get('ub', None)
    lb        = kwargs.get('lb', None)
    priorDict = kwargs.get('priorDict', getPriorDict())
    redshifts = kwargs.get('redshifts', None)
    mdef      = kwargs.get('mdef', 'vir') # halo mass definition ('vir' or '200c')
    std_range_perc = kwargs.get('std_range_perc', 10) # sets std based on % of parameter range
    
    #> priors, mass definition, & redshifts
    ranges    = apply_priors(ranges, priorDict)                         # params replaced by priors
    mdef      = check_mdef(mdef)                                        # 'vir' or '200c'
    redshifts = default_redshifts(numGals, ranges, priorDict, redshifts) # (numGals, 2) or None (drawn)
    
    
    #>>># GETTING RANGES #<<<#
    
    #> pruning non-varied params
    ranges, varied_params, depend_params, names = pruneParams(ranges)
    
    #> print the varied params
    if verbose: 
        print('> The varied params are:\n' + ''.join(f'>   {var[0]}, {var[1]}, {var[2]}\n' for var in varied_params))
    
    
    #>>># SAMPLING #<<<#
    
    #> sampling 'fit'=True params (empty if there are no varied params)
    samples, tmvn = np.empty((0, numGals)), None
    if len(varied_params):
        mu, lb, ub = sample_bounds(varied_params, mu, lb, ub)
        if not uniform: cov = tgaus_cov(lb, ub, cov, std_range_perc)
        samples, tmvn = sample_varied(numGals, mu, cov, lb, ub, uniform, seed, verbose)
    
    #> drawing from priors (overwrites redshifts & pix_arc)
    df = None
    if any(priorDict.values()):
        draws = {'samples': samples,    # (d, numGals), edited in place by redraw
                 'tmvn':    tmvn,       # truncated gaussian sampler (None if uniform)
                 'lb':      lb,         # lower bounds
                 'ub':      ub,         # upper bounds
                 'uniform': uniform}    # uniform dist
        df, redshifts, pix_arc = sample_from_priors(numGals, 
                                                    ranges, 
                                                    varied_params, 
                                                    draws, 
                                                    **(kwargs | {'priorDict': priorDict, 
                                                                 'redshifts': redshifts, 
                                                                 'mdef': mdef}))
    
    #>>># CREATING BPROFS #<<<#
    
    #> creating batch profiles!
    batch_profiles = [] # each element is a galaxy
    for i in range(numGals):
        
        #> setting redshifts & pix_arc
        ranges['zl'] = redshifts[i][0]
        ranges['zs'] = redshifts[i][1]
        ranges['pix_arc'] = pix_arc[i]
        
        #> galaxy params
        ranges = set_varied(ranges, varied_params, samples, i) # varied params
        ranges = set_prior_draws(ranges, df, i, priorDict)     # prior draws
        set_depend(depend_params, names)                       # depend params
        ranges = set_cosmo(ranges, cosmo)                      # rhoc, sigCrit, angDist
        ranges = set_derived(ranges, mdef, cosmo)              # nfw & hern params
        
        #> appending galaxy
        batch_profiles.append(deepcopy(ranges))
    
    return batch_profiles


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
