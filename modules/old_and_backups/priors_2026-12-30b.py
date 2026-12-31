#> name: priors.py
#> author: John Miller Jr
#> descrp: priors for cosmological population of elliptical galaxies

""" #> IMPORTS =======================
================================== """

#> standard imports
import json
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import skewnorm, gennorm
from scipy.integrate import cumulative_trapezoid, trapezoid
from functools import lru_cache

#> modules
import cosmology
import modules.lookup as lookup
from modules.units import u; u=u()
import modules.error as error
from modules.truncated_mvn_sampler.minimax_tilting_sampler import TruncatedMVN

#> colossus
from colossus.lss import mass_function

#> declarations
maxTries = 100
fontsize, labelpad = 15, 10
obs_redshift_file = '../observed_quads/data/combined/redshifts.csv'
oh25_loc = '../multipoleprior/multipoleprior/params_for_prior.json' # 2025 oh multipole prior fits

#> oh 2025 bounds
OH25_LIMITS = {'z_min':   0.40,
               'z_max':   0.99,
               'x3_min': -0.05,
               'x3_max':  0.05,
               'x4_min': -0.05,
               'x4_max':  0.05}


""" #> DRAWING SAMPLES ===============
================================== """

#> sampling from the priors (redshifts --> nfw --> hern --> autoscaling + selection)
def sample_priors(numGals, **kwargs):
    
    #> kwargs
    priorDict = kwargs.get('priorDict')         # which priors are on (nfw, hern, red)
    redshifts = kwargs.get('redshifts', None)   # (numGals, 2) redshifts, None = drawn
    seed      = kwargs.get('seed', None)        # random seed
    df_in     = kwargs.get('df_in', None)       # galaxy values for priors that are off (log10_M_vir, c_vir, log10_M_star, R_eff)
    redraw    = kwargs.get('redraw', None)      # redraw(inds) --> new df_in rows for rejected galaxies (varied params)
    
    #> fast sampler (every mass prior on, nothing else redrawn)
    if kwargs.get('fast', True) and priorDict['nfw'] and priorDict['hern'] and redraw is None:
        return sample_priors_fast(numGals, **kwargs)
    if priorDict.get('oh25'): error.phrase('oh25 priors need the fast sampler (nfw + hern priors on, nothing redrawn)')
    
    #> checking the galaxy values
    need = {'nfw': ['log10_M_vir', 'c_vir'], 'hern': ['log10_M_star', 'R_eff']}
    for group in need:
        if priorDict[group]: continue
        if df_in is None or any(col not in df_in for col in need[group]):
            error.phrase(f'{group} priors are off, but {need[group]} were not supplied (df_in)')
    
    #> setting random seed
    np.random.seed(seed)
    
    #> redshifts (rows w/ both redshifts drawn can be redrawn)
    if redshifts is None: z_drawn = np.ones(numGals, dtype=bool)
    else: z_drawn = np.broadcast_to(np.all(np.array(redshifts, dtype=object).reshape(-1,2) == None, axis=1), numGals)
    df = pd.DataFrame(draw_redshifts(numGals, **kwargs), columns=['zl', 'zs'])
    
    #> main sample function
    def sample(df, df_in=None):
        
        #> nfw priors (halo mass function + mass-concentration relation)
        if priorDict['nfw']: 
            nfw = draw_nfw(df['zl'], **kwargs)
            df, M_halos = df.join(nfw), nfw.attrs['M_halo']                     # solMass (exact)
        else: 
            df[need['nfw']] = df_in[need['nfw']].to_numpy(dtype=float)
            M_halos = 10**df['log10_M_vir'].to_numpy(dtype=float)               # solMass
        
        #> hernquist priors (stellar-to-halo mass relation + stellar mass-size relation)
        if priorDict['hern']: df = df.join(draw_hern(M_halos, df['zl'], **kwargs))
        else:
            df[need['hern']] = df_in[need['hern']].to_numpy(dtype=float)
            df['mstar_nsig'], df['re_nsig'] = lookup_nsig(df) # sigma offsets (look-up coordinates)
        
        #> axis ratios + shear (look-up corrections)
        for c in ['axisrat', 'axisrat_h', 'g', 'tg']:
            if df_in is not None and c in df_in: df[c] = df_in[c].to_numpy(dtype=float)
        
        return df
    
    #> initial sample
    df = sample(df, df_in)
    df = autoscale(df, **kwargs)
    
    #> rejected galaxies w/ fixed masses can only be selected by redrawing their redshifts
    fixed_mass = (not priorDict['nfw']) and (not priorDict['hern']) and (redraw is None or not kwargs.get('redraw_mass', True))
    nz = 0 # number of redshift redraws
    
    #> redraw rejected galaxies
    factor = 100
    tries = maxTries * factor
    while any(~df['sel']) and tries > 0:
        
        #> rejected galaxies
        mask = ~df['sel']
        
        #> redrawing varied params of the rejected galaxies (priors that are off)
        df_in_resample = None
        if df_in is not None:
            if redraw is not None: 
                df_in.loc[mask, :] = redraw(np.flatnonzero(mask))[df_in.columns].to_numpy()
            df_in_resample = df_in.loc[mask].reset_index(drop=True)
        
        #> redrawing redshifts of rejected galaxies w/ fixed masses
        zmask = mask & z_drawn
        if fixed_mass and zmask.any():
            df.loc[zmask, ['zl','zs']] = draw_redshifts(int(zmask.sum()), **(kwargs | {'redshifts': None})) # (only these galaxies)
            nz += int(zmask.sum())
        
        #> resampling at fixed redshifts
        df_resample = df.loc[mask,['zl','zs']].copy().reset_index(drop=True)
        df_resample = sample(df_resample, df_in_resample)
        df_resample = autoscale(df_resample, **kwargs)
        
        #> replacing
        cols = df_resample.columns
        df.loc[mask,cols] = df_resample.to_numpy()
        
        #> reducing tries
        tries -= 1
    
    #> checking if all lenses were accepted
    print(f'> Sampling priors took {maxTries*factor - tries} tries!')
    if nz > 0:
        error.highlight(f'Masses are fixed: redrew the redshifts of rejected galaxies {nz} time(s)')
    if any(~df['sel']):
        error.highlight(f'Could not find accepted samples for {sum(~df["sel"])} galaxies')
    
    return df


""" #> DRAW REDSHIFTS ================
================================== """

#> draws (zl, zs) for numGals galaxies; supplied redshifts are kept, None = drawn
def draw_redshifts(numGals, **kwargs):
    
    #> kwargs
    redshifts = kwargs.get('redshifts', None) # (numGals, 2) or (zl, zs) redshifts, None = drawn
    
    #> declarations
    if redshifts is None: redshifts = np.full((numGals,2), None, dtype=object)
    redshifts = np.array(redshifts, dtype=object).reshape(-1,2)
    if len(redshifts) == 1: redshifts = np.tile(redshifts, (numGals,1)) # same (zl, zs) for every galaxy
    no_zl = (redshifts[:,0] == None)
    no_zs = (redshifts[:,1] == None)
    
    #> both redshifts missing --> drawn from the redshift distribution
    both = no_zl & no_zs
    if both.any(): redshifts[both] = drawRedshifts(int(both.sum()), **kwargs)
    
    #> only zl missing --> zl | zs
    for i in np.flatnonzero(no_zl & ~no_zs):
        redshifts[i,0] = conditional_redshifts(z=float(redshifts[i,1]), known='zs', **kwargs)
    
    #> only zs missing --> zs | zl
    for i in np.flatnonzero(~no_zl & no_zs):
        redshifts[i,1] = conditional_redshifts(z=float(redshifts[i,0]), known='zl', **kwargs)
    
    return redshifts.astype(float)


""" #> DRAW NFW ======================
================================== """

#> draws halo masses (hmf) and concentrations (cmr) at lens redshifts zls (halo mass definition: mdef)
def draw_nfw(zls, **kwargs):
    
    #> declarations
    zls = np.asarray(zls, dtype=float)
    
    #> halo mass function
    halom = halo_mass_fn(zls, **kwargs)        # solMass
    
    #> halo mass-concentration relation
    haloc = mass_c_rel(halom, zls, **kwargs)   # concentration []
    
    #> (log10_M_vir & c_vir are the mdef halo mass & concentration)
    df = pd.DataFrame({'log10_M_vir': np.log10(halom), # log10(solMass)
                       'c_vir':       haloc})          # concentration []
    df.attrs['M_halo'] = halom                         # solMass (exact, for draw_hern)
    
    return df


""" #> DRAW HERN =====================
================================== """

#> draws stellar masses (shmr) and effective radii (msr) from halo masses M_halos [solMass] at zls
def draw_hern(M_halos, zls, **kwargs):
    
    #> kwargs
    msr_method = kwargs.get('msr_method', '18mowla') # what stellar mass-size relation to use
    
    #> declarations
    msr_func = {'14wel':   mass_r_relation_14wel,   # MSR from 14 van der Wel+
                '18mowla': mass_r_relation_18mowla, # MSR from 18 Mowla+
                '25cook':  mass_r_relation_25cook}  # MSR from 25 Cook+
    M_halos = np.asarray(M_halos, dtype=float)
    zls     = np.asarray(zls, dtype=float)
    
    #> stellar-to-halo mass relation
    mstar_nsig = np.random.normal(size=len(zls))
    starm = stellar_h_mass_rel(M_virs=M_halos,  # array of halo masses
                               zls=zls,         # array of lens redshifts
                               nsig=mstar_nsig) # sigma offset
    
    #> stellar mass-size relation
    re_nsig = np.random.normal(size=len(zls))
    reffs = msr_func[msr_method](M_stars=starm, # array of stellar masses [solM]
                                 zls=zls,       # array of lens redshifts
                                 nsig=re_nsig)  # sigma offset
    
    return pd.DataFrame({'log10_M_star': np.log10(starm), # log10(solMass)
                         'R_eff':        reffs,           # kpc
                         'mstar_nsig':   mstar_nsig,      # sigma offset from the shmr
                         're_nsig':      re_nsig})        # sigma offset from the msr


""" #> AUTOSCALING ===================
================================== """

#> look-up einstein radius --> pix_arc [pix/arcsec] and selection (selDict) for galaxies in df
#> df: zl, zs, log10_M_vir, log10_M_star, R_eff (+ mstar_nsig, re_nsig, otherwise calculated)
def autoscale(df, **kwargs):
    
    #> sigma offsets (look-up coordinates) if not given
    if 'mstar_nsig' not in df or 're_nsig' not in df:
        df = df.copy()
        df['mstar_nsig'], df['re_nsig'] = lookup_nsig(df)
    
    return lookup.firstLook_selFunc_newt(df, **kwargs)


#> sigma offsets of M_star & R_eff from the shmr & 18mowla msr (the v3 look-up coordinates)
def lookup_nsig(df):
    
    #> declarations
    zls     = df['zl'].to_numpy(dtype=float)
    M_halos = 10**df['log10_M_vir'].to_numpy(dtype=float)  # solMass
    M_stars = 10**df['log10_M_star'].to_numpy(dtype=float) # solMass
    R_effs  = df['R_eff'].to_numpy(dtype=float)            # kpc
    
    return shmr_nsig(M_stars, M_halos, zls), msr_nsig(R_effs, M_stars, zls)


""" #> REDSHIFT ======================
================================== """

#> main redshift prior function
def drawRedshifts(numGals, **kwargs):
    
    #> kwargs
    red_func = kwargs.get('red_func', 'random')
    
    #> getting function to sample redshifts
    z_funcs = {'assign': assign_redshifts,          # assigns redshifts from obs dist
               'random': ranRedshifts,              # draws randomly (can edit redshift dist)
               'sample1D': sample_obsRedshifts_1D,  # draws randomly from obs marginal dist
               'sample2D': sample_obsRedshifts_2D,  # draws randomly from obs joint dist
               'qso': qsoRedshifts,}                # lens prior zl + qso luminosity fn zs
    z_func = z_funcs[red_func]
    
    return z_func(numGals, **kwargs)
    

#> returns random redshifts
#> currently calibrated from obs distribution
def ranRedshifts(numGals, **kwargs):
    
    #> kwargs
    z_buffer = kwargs.get('z_buffer', 0.1)
    
    #> correlation matrix
    cross_corl = 0.15
    R = ( np.identity(n=2) * (1-cross_corl) ) + cross_corl
    
    #> deflector: lb, ub, mu, sigma
    ub_zl    = kwargs.get('ub_zl', 1.8)
    lb_zl    = kwargs.get('lb_zl', 0.01)
    mu_zl    = kwargs.get('mu_zl', 0.5)
    sigma_zl = kwargs.get('sigma_zl', 0.3)
    
    #> source: lb, ub, mu, sigma
    ub_zs    = kwargs.get('ub_zs', 5.0)
    lb_zs    = kwargs.get('lb_zs', 0.1)
    mu_zs    = kwargs.get('mu_zs', 2.0)
    sigma_zs = kwargs.get('sigma_zs', 0.95)
    
    #> constructing params
    lb = np.array([lb_zl, lb_zs])
    ub = np.array([ub_zl, ub_zs])
    mu = np.array([mu_zl, mu_zs])
    sigma = np.array([sigma_zl, sigma_zs])
    cov = np.diag(sigma) @ R @ np.diag(sigma) # converting correlation & std vectors to covariance matrix
    
    #> drawing samples
    tmvn = TruncatedMVN(mu, cov, lb, ub, seed=np.random.randint(2**31 - 1))
    samples = tmvn.sample(numGals)
    df_samples = pd.DataFrame(np.array(samples).T, columns=['zl', 'zs'])
    
    #> checking for unphysical samples
    tries = maxTries * 10
    mask = ( (df_samples['zs'] - df_samples['zl'] <= z_buffer) | # zs >= zl + buffer
             (df_samples['zl'] <= 0) |                           # zl > 0
             (df_samples['zs'] <= 0) )                           # zs > 0
    while any(mask) and tries > 0:
        
        #> re sampling
        re_samples = np.array(tmvn.sample(sum(mask))).T
        
        #> replacing unphysical samples
        df_samples.loc[mask, ['zl','zs']] = re_samples
        
        #> checking mask again
        mask = ( (df_samples['zs'] - df_samples['zl'] <= z_buffer) | 
                 (df_samples['zl'] <= 0) | 
                 (df_samples['zs'] <= 0) )
        tries -= 1
        
    #> checking if enough physical samples were found
    if any(mask):
        error.phrase('Could not find enough physical random redshift samples')
    
    return df_samples.to_numpy()


#> sampling lens redshifts from the observed sample
def sample_obsRedshifts_1D(numGals, **kwargs):
    
    #> kwargs
    verbose = kwargs.get('verbose', False)
    z_buffer = kwargs.get('z_buffer', 0.1)
    obsFile = kwargs.get('obsFile', obs_redshift_file)
    
    #> observed redshifts file
    df = pd.read_csv(obsFile)
    
    #> getting redshifts
    zl = df[ df['zl'] != '-' ]['zl'].astype(float).to_numpy()
    zs = df[ df['zs'] != '-' ]['zs'].astype(float).to_numpy()
    
    #> if wanting print
    if verbose:
        print(f'> There are {len(zl)} lens and {len(zs)} source obs redshifts')
    
    #> constructing 1D normals
    zl_mu  = np.mean(zl, axis=0)
    zl_std = np.std(zl, axis=0)
    
    zs_mu  = np.mean(zs, axis=0)
    zs_std = np.std(zs, axis=0)
    
    #> sample
    zl_samples = np.random.normal(zl_mu, zl_std, numGals)
    zs_samples = np.random.normal(zs_mu, zs_std, numGals)
    df_samples = pd.DataFrame(np.vstack([zl_samples, zs_samples]).T, columns=['zl','zs'])
    
    #> checking for unphysical samples
    tries = maxTries
    mask = ( (df_samples['zs'] - df_samples['zl'] <= z_buffer) | # zs >= zl + buffer
             (df_samples['zl'] <= 0) |                           # zl > 0
             (df_samples['zs'] <= 0) )                           # zs > 0
    while any(mask) and tries > 0:
        
        #> re sampling
        zl_samples = np.random.normal(zl_mu, zl_std, sum(mask))
        zs_samples = np.random.normal(zs_mu, zs_std, sum(mask))
        re_samples = np.vstack([zl_samples, zs_samples]).T
        
        #> replacing unphysical samples
        df_samples.loc[mask, ['zl','zs']] = re_samples
        
        #> checking mask again
        mask = ( (df_samples['zs'] - df_samples['zl'] <= z_buffer) | 
                 (df_samples['zl'] <= 0) | 
                 (df_samples['zs'] <= 0) )
        tries -= 1
        
    #> checking if tries
    if any(mask): error.phrase('Could not find enough physical samples')
    
    return df_samples.to_numpy()


#> constructs bivariate normal from obs lens redshifts and samples
def sample_obsRedshifts_2D(numGals, **kwargs):
    
    #> kwargs
    verbose = kwargs.get('verbose', False)
    z_buffer = kwargs.get('z_buffer', 0.1)
    obsFile = kwargs.get('obsFile', obs_redshift_file)
    
    #> observed redshifts file
    df = pd.read_csv(obsFile)
    
    #> getting redshifts
    both_mask = (df['zl'] != '-') & (df['zs'] != '-')
    redshifts = df[both_mask][['zl', 'zs']].astype(float).to_numpy()
    
    #> the minimum z separation from the observed redshift pairs
    if False:
        z_buffer_obs = min(redshifts[:,1] - redshifts[:,0])
        print(z_buffer_obs)
    
    #> if wanting print
    if verbose:
        print(f'> There are {len(redshifts)} obs galaxies with both redshifts')
    
    #> constructing bivariate normal
    mu  = np.mean(redshifts, axis=0)
    cov = np.cov(redshifts, rowvar=False, ddof=1)
    
    #> sampling
    redshift_samples = np.random.multivariate_normal(mu, cov, numGals)
    df_samples = pd.DataFrame(redshift_samples, columns=['zl','zs'])
    
    #> checking for unphysical samples
    tries = maxTries
    mask = ( (df_samples['zs'] - df_samples['zl'] <= z_buffer) | # zs >= zl + buffer
             (df_samples['zl'] <= 0) |                           # zl > 0
             (df_samples['zs'] <= 0) )                           # zs > 0
    while any(mask) and tries > 0:
        
        #> re sampling
        re_samples = np.random.multivariate_normal(mu, cov, sum(mask))
        
        #> replacing unphysical samples
        df_samples.loc[mask, ['zl','zs']] = re_samples
        
        #> checking mask again
        mask = ( (df_samples['zs'] - df_samples['zl'] <= z_buffer) | 
                 (df_samples['zl'] <= 0) | 
                 (df_samples['zs'] <= 0) )
        tries -= 1
        
    #> checking if tries
    if any(mask): error.phrase('Could not find enough physical samples')
    
    return df_samples.to_numpy()


#> returns zl or zs from conditional distribution of obs redshifts
def conditional_redshifts(z, known, **kwargs):
    
    #> kwargs
    z_buffer = kwargs.get('z_buffer', 0.1)
    obsFile = kwargs.get('obsFile', obs_redshift_file)
    
    #> observed redshifts file
    df = pd.read_csv(obsFile)
    
    #> getting redshifts
    both_mask = (df['zl'] != '-') & (df['zs'] != '-')
    redshifts = df[both_mask][['zl','zs']].astype(float).to_numpy()
    
    #> constructing bivariate normal
    mu  = np.mean(redshifts, axis=0)
    cov = np.cov(redshifts, rowvar=False, ddof=1)
    
    #> conditional distributions
    if known == 'zs': # if z is z_s; zl | zs
        
        #> sample zl | zs
        mu_cond = mu[0] + cov[0,1]/cov[1,1] * (z - mu[1])
        sig_cond = np.sqrt(cov[0,0] - cov[0,1]**2/cov[1,1])
        
        #> physical condition
        physical = lambda zl: zl > 0 and z - zl >= z_buffer
        
    elif known == 'zl': # if z is z_l; zs | zl
        
        #> sample zs | zl
        mu_cond = mu[1] + cov[0,1]/cov[0,0] * (z - mu[0])
        sig_cond = np.sqrt(cov[1,1] - cov[0,1]**2/cov[0,0])
        
        #> physical condition
        physical = lambda zs: zs > 0 and zs - z >= z_buffer
        
    else:
        error.phrase('ztype must be either zl or zs')
    
    #> sampling
    tries = maxTries
    while tries > 0:
        
        #> sampling
        z_sample = np.random.normal(mu_cond, sig_cond)
        
        #> checking if physical
        if physical(z_sample): return z_sample
        tries -= 1
    
    error.phrase('Could not find physical conditional redshift')


#> assigning redshifts based on obs population and sampling missing redshifts
def assign_redshifts(numGals, method='2D', **kwargs):
    
    #> declarations
    sampleFunc = {'1D': sample_obsRedshifts_1D, # 1D sampling (no cov)
                  '2D': sample_obsRedshifts_2D} # 2D sampling (w/ cov)
    
    #> loading obs redshifts
    obsFile = kwargs.get('obsFile', obs_redshift_file)
    df = pd.read_csv(obsFile)
    
    #> random sampling for lenses with no redshifts
    no_z_mask = (df['zl']==df['zs']) & (df['zl']=='-')       # mask
    no_z_samples = sampleFunc[method](numGals=no_z_mask.sum(), # sampling w/ num from mask
                                      obsFile=obsFile)       # passing obsFile if given
    df.loc[no_z_mask,['zl','zs']] = no_z_samples             # saving samples w/ mask
    
    #> conditional zl sampling (inherently method='2D')
    no_zl_mask    = (df['zl'] == '-')                        # mask
    no_zl_samples = [ conditional_redshifts(z=float(zs),     # passing known redshift
                                            known='zs',      # known redshift (=zs)
                                            obsFile=obsFile) # passing obsFile if given
                      for zs in df.loc[no_zl_mask,'zs'] ]    # for ecah zs in mask
    df.loc[no_zl_mask,'zl'] = no_zl_samples                  # saving samples w/ mask
    
    #> conditional zs sampling
    no_zs_mask    = (df['zs'] == '-')                        # mask
    no_zs_samples = [ conditional_redshifts(z=float(zl),     # passing known redshift
                                            known='zl',      # known redshift (=zl)
                                            obsFile=obsFile) # passing obsFile if given
                      for zl in df.loc[no_zs_mask,'zl'] ]    # for ecah zl in mask
    df.loc[no_zs_mask,'zs'] = no_zs_samples                  # saving samples w/ mask
    
    #>>># all missing redshifts have been sampled #<<<#
    
    #> declarations
    numObs = len(df)
    num_full_sample = numGals // numObs # num complete copies
    num_left_over   = numGals % numObs  # num remaining to randomly sample
        
    #> getting full samples
    redshifts = df[['zl','zs']].to_numpy(dtype=float)
    z_sample = np.tile(redshifts, (num_full_sample,1))
    
    #> sampling left overs
    ran_inds = np.random.choice(len(redshifts), 
                                size=num_left_over, 
                                replace=False)
    z_remaining = redshifts[ran_inds]
    
    return np.vstack([z_sample,z_remaining])



""" #> FAST SAMPLING =================
================================== """

#> shuntov 2022 table F.1 per lens-redshift bin: logM_1, logM_star_0, beta, delta, gamma, sigma_logM
SHMR_ZBINS  = np.array([0.5, 0.8, 1.1, 1.5, 2.0])
SHMR_COEFFS = np.array([[12.629, 10.855, 0.487, 0.935, 1.939, 0.268],
                        [12.793, 10.927, 0.502, 0.802, 3.132, 0.293],
                        [12.730, 11.013, 0.454, 1.109, 1.925, 0.250],
                        [12.673, 10.967, 0.393, 0.746, 0.335, 0.167],
                        [12.787, 11.04,  0.41,  0.716, 1.312, 0.211]])


#> halo cdf table on a lens-redshift grid (built once per cosmology + mass range)
@lru_cache(maxsize=None)
def halo_cdf_table(h, Om0, log10Mmin=11.5, log10Mmax=14.5, mdef='vir', ngrid=4096, dz=0.01, zmin=0.0, zmax=2.0):
    
    #> lens-redshift grid
    zg = np.linspace(zmin, zmax, int(round((zmax - zmin)/dz)) + 1)
    
    #> cdf of each row
    rows = [halo_cdf(z, h, log10Mmin, log10Mmax, mdef, ngrid, trim=False) for z in zg]
    
    return zg, rows[0][0], np.array([r[1] for r in rows])


#> halo cdf of each galaxy at log10 masses [solMass] (cdf linear in zl between rows)
def hmf_cdf_at(zl, log10M, table, h):
    
    #> neighbouring rows
    zg, lnm, F = table
    i = np.clip(np.searchsorted(zg, zl) - 1, 0, len(zg) - 2)
    w = np.clip((zl - zg[i]) / (zg[i+1] - zg[i]), 0, 1)
    
    #> masses on the lnM grid
    x = (np.log(10**np.asarray(log10M) * h) - lnm[0]) / (lnm[1] - lnm[0])
    j = np.clip(np.floor(x).astype(int), 0, len(lnm) - 2)
    t = np.clip(x - j, 0, 1)
    
    #> cdf of both rows, mixed
    Fi  = F[i[:,None], j]*(1 - t) + F[i[:,None], j + 1]*t
    Fi1 = F[i[:,None] + 1, j]*(1 - t) + F[i[:,None] + 1, j + 1]*t
    
    return (1 - w[:,None])*Fi + w[:,None]*Fi1, i, w


#> inverse halo cdf [ln(solMass/h)] (bisection on the mixed rows, then linear)
def hmf_invert(u, i, w, table):
    
    #> declarations
    zg, lnm, F = table
    lo = np.zeros(len(u), dtype=int)
    hi = np.full(len(u), len(lnm) - 1)
    
    #> bisection
    for _ in range(int(np.ceil(np.log2(len(lnm) - 1)))):
        mid = (lo + hi) // 2
        Fm  = (1 - w)*F[i, mid] + w*F[i + 1, mid]
        go  = Fm <= u
        lo  = np.where(go, mid, lo)
        hi  = np.where(go, hi, mid)
    
    #> linear inside the bracket
    F0 = (1 - w)*F[i, lo] + w*F[i + 1, lo]
    F1 = (1 - w)*F[i, hi] + w*F[i + 1, hi]
    t  = np.where(F1 > F0, (u - F0) / np.where(F1 > F0, F1 - F0, 1), 0)
    
    return lnm[lo] + np.clip(t, 0, 1)*(lnm[1] - lnm[0])


#> look-up tables stacked by lens redshift + envelope nodes
@lru_cache(maxsize=None)
def fast_lookup_tables(loc, max_er=2.4):
    
    #> grids
    bins = lookup.load_lookup_grid_newt(loc)
    nzl, nzs = len(bins['zl']), len(bins['zs'])
    nh, nm, nr = len(bins['logmvir']), len(bins['mstar_nsig']), len(bins['re_nsig'])
    
    #> tables (zl, zs, logmvir, mstar_nsig, re_nsig, values)
    T = np.stack([lookup.load_model_table_newt(izl, loc, max_er) for izl in range(nzl)])
    T = np.ascontiguousarray(T.reshape(nzl, nzs, nh, nm, nr, len(lookup.valCols)))
    lookup.load_model_table_newt.cache_clear()
    
    #> largest quad ratio + einstein radius over the scatter axes
    import warnings
    with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ratio = np.where(T[:,:,:,:,:,2] > 0, T[:,:,:,:,:,1] / T[:,:,:,:,:,2], 0.0)
        R     = np.nan_to_num(np.nanmax(ratio, axis=(3, 4)), nan=0.0)
        E     = np.nan_to_num(np.nanmax(T[:,:,:,:,:,0], axis=(3, 4)), nan=-np.inf)
    
    return bins, T, R, E


#> nearest grid index
def nearest_index(x, grid):
    i1 = np.clip(np.searchsorted(grid, x), 1, len(grid) - 1)
    i0 = i1 - 1
    i  = np.where(x - grid[i0] <= grid[i1] - x, i0, i1)
    i  = np.where(x <= grid[0], 0, i)
    return np.where(x >= grid[-1], len(grid) - 1, i)


#> look-up values of candidates (ER, q_area, q_area_max, r_area, t_area)
def fast_lookup(izl, izs, logmvir, mstar_nsig, re_nsig, bins, T):
    
    #> grid (redshift cells by index) + points
    axes = [np.arange(T.shape[0]), np.arange(T.shape[1]), bins['logmvir'], bins['mstar_nsig'], bins['re_nsig']]
    pts  = np.column_stack((izl, izs, logmvir, mstar_nsig, re_nsig)).astype(float)
    
    return lookup.interp_grid(*lookup.pack_axes(axes), T.reshape(-1, T.shape[-1]), pts)


#> envelope cells in log10 M_vir: edges + the look-up nodes of each cell
def envelope_cells(nodes, lo, hi):
    
    #> edges
    edges = np.unique(np.concatenate(([lo, hi], nodes[(nodes > lo) & (nodes < hi)])))
    mid   = 0.5*(edges[:-1] + edges[1:])
    
    #> nodes covering each cell
    j  = np.clip(np.searchsorted(nodes, mid) - 1, 0, len(nodes) - 2)
    n0 = np.where(mid <= nodes[0], 0, np.where(mid >= nodes[-1], len(nodes) - 1, j))
    n1 = np.where(mid <= nodes[0], 0, np.where(mid >= nodes[-1], len(nodes) - 1, j + 1))
    
    return edges, n0, n1


#> largest q corrections of each galaxy (over rho): f_q_area / normalization, f_ER
def q_bounds(q_n, q_h, q_min, g=0.0, tg=0.0):
    
    #> fits
    qf   = lookup.load_qfactor()
    rho  = 10**qf['lrho']
    q_lo = qf['q'][0] if q_min is None else q_min
    
    #> every rho node
    n         = len(q_n)
    q_n, q_h, g, tg = [np.repeat(np.broadcast_to(v, n), len(rho)) for v in (q_n, q_h, g, tg)]
    f_ER, f_q = lookup.q_factors(q_n, q_h, np.tile(rho, n), g, tg)
    f_ER, f_q = f_ER.reshape(n, -1), f_q.reshape(n, -1)
    
    return f_q.max(axis=1) / lookup.q_factor_max(q_lo), f_ER.max(axis=1)


#> stellar masses [solMass] from the shmr (inverse tabulated per redshift bin)
def stellar_mass_fast(M_virs, zls, nsig, sigma_logM=None, n=70001):
    
    #> declarations
    h_shuntov = 0.7
    ib = np.searchsorted(SHMR_ZBINS, zls, side='right')
    if np.any(ib >= len(SHMR_ZBINS)): error.phrase(f'Lens redshift of {np.max(zls)} is beyond z=2')
    
    #> forward relation on a fine grid (log10(solMass/h^2))
    x = np.linspace(np.log10(1e6*h_shuntov**2), np.log10(1e13*h_shuntov**2), n)
    logM_vir  = np.log10(M_virs*h_shuntov)
    logM_star = np.empty(len(zls))
    for b in np.unique(ib):
        logM_1, logM_star_0, beta, delta, gamma, _ = SHMR_COEFFS[b]
        ratio = 10**(x - logM_star_0)
        y     = logM_1 + beta*np.log10(ratio) + ratio**delta/(1 + ratio**(-gamma)) - 0.5
        m     = ib == b
        logM_star[m] = np.interp(logM_vir[m], y, x)
    
    #> scatter
    sig = SHMR_COEFFS[ib, 5] if sigma_logM is None else sigma_logM
    
    return 10**(logM_star + nsig*sig) / h_shuntov**2 # solMass


#> effective radii [kpc] from the mowla 2018 msr
def eff_radius_fast(M_stars, zls, nsig):
    logA = -0.52*np.log10(1 + zls) + 0.31
    return 10**(logA + 0.57*np.log10(M_stars/5e10) + nsig*0.25) # kpc


#> vectorized rejection sampling of the priors w/ an envelope on the halo mass
def sample_priors_fast(numGals, **kwargs):
    
    #> kwargs
    seed      = kwargs.get('seed', None)             # random seed
    redshifts = kwargs.get('redshifts', None)        # (numGals, 2) redshifts, None = drawn
    df_in     = kwargs.get('df_in', None)            # axis ratios
    nph       = kwargs.get('nph', 50)                # half grid width
    rpix      = kwargs.get('r_pix_percentage', 0.5)  # ER fraction of the grid
    q_min     = kwargs.get('q_min', None)            # axis-ratio prior lower edge
    max_er    = kwargs.get('max_er', 2.4)            # max ER for area normalization
    max_tries = kwargs.get('max_tries', 100_000)     # tries before a galaxy is replaced
    max_cands = kwargs.get('max_cands', 200_000)     # candidates per round
    cosmo     = kwargs.get('cosmo', u.cosmo)         # cosmology
    log10Mmin = kwargs.get('hmf_log10Mmin', 11.5)    # min log10(M/solM)
    log10Mmax = kwargs.get('hmf_log10Mmax', 14.5)    # max log10(M/solM)
    mdef      = kwargs.get('mdef', 'vir')            # halo mass definition
    ngrid     = kwargs.get('hmf_ngrid', 4096)        # hmf grid
    msr       = kwargs.get('msr_method', '18mowla')  # stellar mass-size relation
    verbose   = kwargs.get('verbose', False)         # prints
    envelope  = kwargs.get('envelope', True)         # envelope on the halo mass (False = plain rejection)
    oh25      = (kwargs.get('priorDict') or {}).get('oh25', False) # oh 2025 axis ratios + multipoles
    q_nfw     = kwargs.get('oh25_nfw', None)         # nfw axis-ratio std, min, max
    shear     = kwargs.get('shear', None)            # ex shear settings (drawn w/ the oh 2025 axis ratios)
    theta_h   = kwargs.get('theta_h', 0.0)           # light position angle [deg]
    
    #> selection
    selDict = kwargs.get('selDict', None) or {'res':  {'on': kwargs.get('sel_res', True)},
                                              'qcs':  {'on': kwargs.get('sel_qcs', True)}}
    res_on  = selDict['res']['on']
    qcs_on  = selDict['qcs']['on']
    ER_res  = selDict['res'].get('ER_resolution', kwargs.get('ER_resolution', 0.15))
    
    #> random seed
    np.random.seed(seed)
    
    #> redshifts (only drawn ones can be replaced)
    if redshifts is None: z_drawn = np.ones(numGals, dtype=bool)
    else: z_drawn = np.broadcast_to(np.all(np.array(redshifts, dtype=object).reshape(-1,2) == None, axis=1), numGals).copy()
    z = draw_redshifts(numGals, **kwargs)
    
    #> tables
    loc = kwargs['lookup_loc'] if 'lookup_loc' in kwargs else lookup.lookup_dir_newt(mdef)
    bins, T, Rnode, Enode = fast_lookup_tables(loc, max_er)
    ccosmo = cosmology.colossus_cosmology(cosmo)
    h      = ccosmo.H0 / 100
    table  = halo_cdf_table(h, ccosmo.Om0, log10Mmin, log10Mmax, mdef, ngrid)
    edges, n0, n1 = envelope_cells(bins['logmvir'], log10Mmin, log10Mmax)
    
    #> axis ratios (nfw, hernquist)
    q  = None if oh25 or df_in is None or 'axisrat' not in df_in else df_in['axisrat'].to_numpy(dtype=float)
    qh = None if q is None else df_in.get('axisrat_h', df_in['axisrat']).to_numpy(dtype=float)
    if oh25: q_min = min(oh25_fit(**kwargs)[1]['z_min'], q_nfw['min'])
    
    #> shear (fixed per galaxy, or drawn w/ the oh 2025 axis ratios)
    gs  = df_in['g'].to_numpy(dtype=float)  if df_in is not None and 'g'  in df_in else np.zeros(numGals)
    tgs = df_in['tg'].to_numpy(dtype=float) if df_in is not None and 'tg' in df_in else np.zeros(numGals)
    
    #> q-correction bounds
    w, bbar, cap = None, 1.0, 1.0
    if q is not None: B_all, FER_all = q_bounds(q, qh, q_min, gs, tgs - theta_h)
    elif oh25:
        qf     = lookup.load_qfactor()
        axes   = (qf['q'], qf['q'], qf['g'], qf['tg'])
        nodes  = [a.ravel() for a in np.meshgrid(*axes, indexing='ij')]
        B, FER = q_bounds(nodes[0], nodes[1], q_min, nodes[2], nodes[3])
        B_all, FER_all = np.ones(numGals), np.full(numGals, FER.max())
        
        #> oh 2025 axis ratios + shear drawn w/ weight w(q_n, q_h, g, tg)
        if envelope and qcs_on:
            grid = lookup.pack_axes(axes)
            def w(q_n, q_h, g, tg):
                pts = np.column_stack((q_n, q_h, g, lookup.fold_angle(tg - theta_h)))
                return lookup.interp_grid(*grid, B[:,None], pts)[:,0]
            bbar = w(*oh25_axisrat(100_000, q_nfw, **kwargs)).mean()
            cap  = np.inf
    else:             B_all, FER_all = np.ones(numGals), np.ones(numGals)
    
    #> outputs
    cols = ['log10_M_vir', 'mstar_nsig', 're_nsig', 'ER', 'q_area', 'q_area_max', 'p_quad', 'axisrat', 'axisrat_h', 'g', 'theta_g']
    out  = {c: np.full(numGals, np.nan) for c in cols}
    sel  = np.zeros(numGals, dtype=bool)
    
    #> rejection rounds
    tries   = np.zeros(numGals)
    pending = np.arange(numGals)
    K, rounds, ncand, nrep, nviol = 8, 0, 0, 0, 0
    while len(pending) and rounds < 100_000:
        rounds += 1
        g = pending
        
        #>>># ENVELOPE OF EACH GALAXY #<<<#
        
        #> look-up redshift cells
        izl = nearest_index(z[g,0], bins['zl'])
        izs = nearest_index(z[g,1], bins['zs'])
        
        #> hmf mass + bound in each cell
        Fe, iz, wz = hmf_cdf_at(z[g,0], edges, table, h)
        Pk = np.clip(np.diff(Fe, axis=1), 0, None)
        Ek = np.ones_like(Pk)
        if qcs_on and envelope: Ek = np.minimum(cap, B_all[g,None]*np.maximum(Rnode[izl,izs][:,n0], Rnode[izl,izs][:,n1]))
        if res_on and envelope: Ek = np.where(FER_all[g,None]*np.maximum(Enode[izl,izs][:,n0], Enode[izl,izs][:,n1]) >= ER_res, Ek, 0.0)
        W = Ek*Pk
        Z = W.sum(axis=1)
        
        #>>># CANDIDATES #<<<#
        
        #> galaxies that can be accepted, K candidates each
        live = np.flatnonzero(Z > 0)
        K    = int(min(K, max(1, max_cands // max(len(live), 1))))
        gi   = np.repeat(live, K)
        ncand += len(gi)
        
        #> cell, then mass inside the cell
        cw  = np.cumsum(W[live], axis=1)
        uc  = np.random.random(len(gi)) * Z[gi]
        k   = np.minimum((np.repeat(cw, K, axis=0) <= uc[:,None]).sum(axis=1), Pk.shape[1] - 1)
        uu  = Fe[gi, k] + np.random.random(len(gi))*Pk[gi, k]
        lnM = hmf_invert(uu, iz[gi], wz[gi], table)
        logM = lnM/np.log(10) - np.log10(h)
        
        #> scatter offsets + look-up
        nsm  = np.random.normal(size=len(gi))
        nsr  = np.random.normal(size=len(gi))
        vals = fast_lookup(izl[gi], izs[gi], logM, nsm, nsr, bins, T)
        
        #> axis ratios + shear
        qn_c = q[g[gi]]  if q is not None else np.full(len(gi), np.nan)
        qh_c = qh[g[gi]] if q is not None else np.full(len(gi), np.nan)
        g_c, tg_c = gs[g[gi]], tgs[g[gi]]
        if oh25: qn_c, qh_c, g_c, tg_c = oh25_axisrat(len(gi), q_nfw, w, **kwargs)
        wq = w(qn_c, qh_c, g_c, tg_c) if w is not None else 1.0
        
        #> q corrections
        if q is not None or oh25: ER, qa, qam = lookup.q_correct(vals, qn_c, qh_c, q_min, g_c, tg_c - theta_h)
        else:                     ER, qa, qam = vals[:,0], vals[:,1], vals[:,2]
        p_quad = lookup.quad_probability(qa, qam)
        
        #> selection (accept w/ p_quad / bound)
        acc = np.ones(len(gi), dtype=bool)
        if res_on:  acc &= (ER >= ER_res) & np.isfinite(ER)
        if qcs_on:
            bound  = Ek[gi, k]*wq
            nviol += int(np.sum(acc & (p_quad > bound + 1e-12)))
            acc   &= np.random.random(len(gi))*bound < p_quad
        
        #>>># FIRST ACCEPTED CANDIDATE OF EACH GALAXY #<<<#
        
        A     = acc.reshape(len(live), K)
        has   = A.any(axis=1)
        first = np.arange(len(live))*K + A.argmax(axis=1)
        take  = first[has]
        gal   = g[live[has]]
        for c, v in zip(cols, [logM, nsm, nsr, ER, qa, qam, p_quad, qn_c, qh_c, g_c, tg_c]): out[c][gal] = v[take]
        sel[gal] = True
        
        #> last candidate of the others (kept if they are never accepted)
        last = first[~has]
        for c, v in zip(cols, [logM, nsm, nsr, ER, qa, qam, p_quad, qn_c, qh_c, g_c, tg_c]): out[c][g[live[~has]]] = v[last]
        
        #>>># GALAXIES THAT CANNOT BE ACCEPTED #<<<#
        
        #> equivalent tries of the plain sampler
        tries[g[live]] += K / (Z[live]*bbar)
        stuck = np.zeros(len(g), dtype=bool)
        stuck[live[~has]] = tries[g[live[~has]]] >= max_tries
        stuck[Z <= 0] = True
        
        #> replacing (new redshifts) if drawn, otherwise left unaccepted
        new = g[stuck & z_drawn[g]]
        if len(new):
            z[new] = draw_redshifts(len(new), **(kwargs | {'redshifts': None}))
            tries[new] = 0
            nrep += len(new)
        
        #> still pending
        keep    = np.ones(len(g), dtype=bool)
        keep[live[has]] = False
        keep[stuck & ~z_drawn[g]] = False
        pending = g[keep]
        K = min(2*K, 4096)
    
    #>>># ACCEPTED GALAXY PROPERTIES #<<<#
    
    #> halo
    M_vir = 10**out['log10_M_vir']                          # solMass
    c_vir = mass_c_rel(M_vir, z[:,0], **kwargs)             # []
    
    #> stars
    M_star = stellar_mass_fast(M_vir, z[:,0], out['mstar_nsig'], kwargs.get('sigma_logM', None))
    if msr == '18mowla': R_eff = eff_radius_fast(M_star, z[:,0], out['re_nsig'])
    else: R_eff = {'14wel': mass_r_relation_14wel, '25cook': mass_r_relation_25cook}[msr](M_star, z[:,0], nsig=out['re_nsig'])
    
    #> dataframe (same columns as sample_priors)
    df = pd.DataFrame({'zl':           z[:,0],
                       'zs':           z[:,1],
                       'log10_M_vir':  out['log10_M_vir'],
                       'c_vir':        c_vir,
                       'log10_M_star': np.log10(M_star),
                       'R_eff':        R_eff,
                       'mstar_nsig':   out['mstar_nsig'],
                       're_nsig':      out['re_nsig']})
    if q is not None or oh25: df['axisrat'], df['axisrat_h'] = out['axisrat'], out['axisrat_h']
    if shear is not None:     df['g'], df['theta_g'] = out['g'], out['theta_g']
    df['ER']         = out['ER']
    df['q_area']     = out['q_area']
    df['q_area_max'] = out['q_area_max']
    df['p_quad']     = out['p_quad']
    df['pix_arc']    = lookup.pixel_scale(out['ER'], nph, rpix)
    df['sel']        = sel
    
    #> oh 2025 multipoles
    if oh25:
        q_h = np.nan_to_num(out['axisrat_h'], nan=1.0)
        df['a3'], df['theta3'], df['a4'], df['theta4'] = oh25_mult(q_h, **kwargs)
    
    #> prints
    df.attrs['fast'] = {'rounds': rounds, 'candidates': ncand, 'replaced': nrep, 'violations': nviol}
    if verbose: print(f'> Fast priors: {rounds} rounds, {ncand} candidates, {nrep} replaced, {nviol} bound violations')
    if any(~sel): error.highlight(f'Could not find accepted samples for {sum(~sel)} galaxies')
    
    return df


""" #> OH 2025 SHAPES ================
================================== """

#> oh 2025 fits
@lru_cache(maxsize=None)
def oh25_json(loc=oh25_loc):
    with open(loc) as f: return json.load(f)


#> oh 2025 fits + bounds
def oh25_fit(**kwargs):
    fit = oh25_json()
    return fit['params'], fit['limits'] | OH25_LIMITS | kwargs.get('oh25_limits', {})


#> rvs(i) for indices i, redrawn until inside [lo, hi]
def trunc_rvs(rvs, n, lo, hi):
    x, i = np.full(n, np.nan), np.arange(n)
    while len(i):
        x[i] = rvs(i)
        i    = i[(x[i] < lo) | (x[i] > hi)]
    return x


#> hernquist axis ratios
def oh25_q(n, **kwargs):
    
    #> fits
    p, l = oh25_fit(**kwargs)
    
    #> skew normal
    rvs = lambda i: skewnorm.rvs(p['alpha_Z'], p['xi_Z'], p['omega_Z'], size=len(i))
    
    return trunc_rvs(rvs, n, l['z_min'], l['z_max'])


#> nfw + hernquist axis ratios + shear, kept w/ probability w(q_n, q_h, g, tg)
def oh25_axisrat(n, q_nfw, w=None, **kwargs):
    
    #> declarations
    out, rate = [np.empty(0)]*4, 1.0
    
    #> hernquist from oh 2025, nfw around it, shear from paramRanges
    while len(out[0]) < n:
        m     = int(1.2*(n - len(out[0]))/rate) + 1
        h     = oh25_q(m, **kwargs)
        nn    = trunc_rvs(lambda j: np.random.normal(h[j], q_nfw['std']), m, q_nfw['min'], q_nfw['max'])
        g, tg = draw_shear(m, kwargs.get('shear', None))
        keep  = np.random.random(m) < w(nn, h, g, tg) if w is not None else np.ones(m, dtype=bool)
        rate  = max(keep.mean(), 0.01)
        out   = [np.r_[o, v[keep]] for o, v in zip(out, (nn, h, g, tg))]
    
    return [o[:n] for o in out]


#> ex shear strength + angle [deg] from paramRanges' ex settings (none if shear is None)
def draw_shear(n, shear):
    
    #> no shear
    if shear is None: return np.zeros(n), np.zeros(n)
    
    #> declarations
    norm, theta = shear['norm'], shear['theta']
    lo, hi      = np.log10(norm['min'] or 1e-300), np.log10(norm['max'])
    
    #> strength (truncated log-normal, fixed if not varied)
    g = np.full(n, float(norm['init']))
    if norm['fit']: g = 10**trunc_rvs(lambda j: np.random.normal(np.log10(norm['init']), norm['std'], len(j)), n, lo, hi)
    
    #> angle (uniform, fixed if not varied)
    tg = np.full(n, float(theta['init']))
    if theta['fit']: tg = np.random.uniform(theta['min'], theta['max'], n)
    
    return g, tg


#> m=3, m=4 amplitudes and angles | q
def oh25_mult(q, **kwargs):
    
    #> fits
    p, l = oh25_fit(**kwargs)
    n    = len(q)
    spl  = lambda k, m, x: np.interp(x, p[f'{k}_x_ctrl_{m}'], p[f'{k}_y_ctrl_{m}'])
    
    #> m=3: gaussian amplitude, uniform angle
    s3 = spl('sigma_z', 3, q)
    a3 = trunc_rvs(lambda i: np.random.normal(0, s3[i]), n, l['x3_min'], l['x3_max'])
    t3 = np.random.uniform(l['y3_min'], l['y3_max'], n)                                      # rad
    
    #> m=4: skew-normal amplitude
    al, xi, om = spl('alpha_z', 4, q), spl('xi_z', 4, q), spl('omega_z', 4, q)
    a4 = trunc_rvs(lambda i: skewnorm.rvs(al[i], xi[i], om[i]), n, l['x4_min'], l['x4_max'])
    
    #> m=4: generalized gaussian angle | a4
    sc, be = spl('alpha', 4, a4), spl('beta', 4, a4)
    t4 = trunc_rvs(lambda i: gennorm.rvs(be[i], scale=sc[i]), n, l['y4_min'], l['y4_max'])   # rad
    
    return a3, np.degrees(t3), a4, np.degrees(t4)


""" #> HALO MASS FN ==================
================================== """

#> colossus halo mass function
def halo_mass_fn(zls, cosmo=u.cosmo, **kwargs):
    
    #> halo-mass function
    log10Mmin  = kwargs.get('hmf_log10Mmin', 11.5) # min log10(M/solM)
    log10Mmax  = kwargs.get('hmf_log10Mmax', 14.5) # max log10(M/solM)
    mdef       = kwargs.get('mdef', 'vir')         # halo mass definition ('vir' or '200c')
    ngrid      = kwargs.get('hmf_ngrid', 4096)     # number grid
    
    #> declarations
    ccosmo = cosmology.colossus_cosmology(cosmo)
    # colossus.cosmology.setCosmology('planck18')
    
    #> reduced hubble param
    h = ccosmo.H0 / 100
    
    #> iterating through lens redshifts
    halom = np.zeros(len(zls))
    for i, zl in enumerate(zls):

        #> halo cdf at lens redshift
        lnm, cdf = halo_cdf(zl,                  # lens redshift
                            h=h,                 # H0/100
                            log10Mmin=log10Mmin, # min log10(M/solM)
                            log10Mmax=log10Mmax, # max log10(M/solM)
                            mdef=mdef,           # halo mass definition
                            ngrid=ngrid)         # number grid
        
        #> inverse-cdf sampling
        #> interps cdf based on U random #, with lnm values, then gets solM/h
        halom_h  = np.exp(np.interp(np.random.random(), cdf, lnm)) # solM/h
        halom[i] = halom_h / h # solMass
    
    return halom


#> obtaining colossus mass function and cdf
# https://bdiemer.bitbucket.io/colossus/lss_mass_function.html#lss.mass_function.massFunction
def halo_cdf(zl, h, log10Mmin=11.5, log10Mmax=14.5, mdef='vir', ngrid=4096, trim=True):
    
    #> logarithmic mass grid
    lnMmin = np.log(h * 10**log10Mmin)       # changing to solM/h and base e
    lnMmax = np.log(h * 10**log10Mmax)       # changing to solM/h and base e
    lnm = np.linspace(lnMmin, lnMmax, ngrid) # grid in base e
    mass_h = np.exp(lnm)                     # changing to Msol/h
    
    #> mass function ( returns dn/d[ln(solM/h)] per ln(solM/h) )
    dndlnm = mass_function.massFunction(x=mass_h,          # solM/h bins
                                        z=zl,              # lens redshift
                                        q_in='M',          # in mass = solM/h (halo masses)
                                        q_out='dndlnM',    # out mass = dn/dlnM(solM/h)
                                        mdef=mdef,         # halo mass definition
                                        model='despali16', # model for mass function
                                        ellipsoidal=False) # If True, return the results for an ellipsoidal halo finder, otherwise standard SO.
    
    #> removing nans and infs
    dndlnm = np.asarray(dndlnm)
    dndlnm[~np.isfinite(dndlnm)] = 0
    dndlnm[dndlnm < 0] = 0
    
    #> integrating in ln(mass)
    cdf = cumulative_trapezoid(dndlnm, lnm, initial=0) # integrating full curve
    if cdf[-1] <= 0: error.phrase('HMF is zero over the selected mass range!')
    cdf /= cdf[-1] # normalizing based on total comoving numer density of halos in the selected mass interval
                   # i.e., normalizing between (0, 1)
    
    #> full grid (halo cdf table)
    if not trim: return lnm, cdf
    
    #> removing repeated values in the high-mass tail
    #> i.e., keeping only positively increasing cdf values
    keep = np.concatenate(([True], np.diff(cdf) > 0)) 
    lnm, cdf = lnm[keep], cdf[keep]
    cdf[-1] = 1
        
    return lnm, cdf # ln(solM/h), normalized cdf


""" #> HMASS-C REL ===================
================================== """

#> main mass-concentration relation
def mass_c_rel(halom, zls, **kwargs):
    
    #> kwargs
    cosmo      = kwargs.get('cosmo', u.cosmo)        # cosmology
    mdef       = kwargs.get('mdef', 'vir')           # halo mass definition ('vir' or '200c')
    scatter    = kwargs.get('c_scatter_dex', 0.15)   # lognormal scatter of the concentration [dex]
    c_nsig     = kwargs.get('c_nsig', None)          # sigma offsets of the concentration (None = drawn)
    
    #> for virial mass
    if mdef in ['vir']:
        return mass_c_vir_rel(M_virs=halom,        # array of virial halo masses
                              zls=zls,             # array of lens redshifts
                              cosmo=cosmo,         # cosmology
                              scatter_dex=scatter, # lognormal scatter [dex]
                              nsig=c_nsig)         # sigma offsets
    
    #> for m 200
    if mdef in ['200c']:
        return mass_c_200_rel(M_200=halom,         # array of m200 halo masses
                              zl=np.asarray(zls, dtype=float), # array of lens redshifts
                              cosmo=cosmo,         # cosmology
                              scatter_dex=scatter, # lognormal scatter [dex]
                              nsig=c_nsig)         # sigma offsets
    
    #> if mdef not found
    error.phrase(f'Mass definition of {mdef} not found in mass-concentration relation')
    return

#> lognormal scatter of the concentration: log10 c = log10 c_mean + nsig * scatter_dex
#> (scatter_dex = 0 returns c_mean, no random draws)
def c_scatter(c_mean, scatter_dex=0.15, nsig=None):
    
    #> no scatter (median relation)
    if scatter_dex == 0: return c_mean
    
    #> sigma offsets
    if nsig is None: nsig = np.random.normal(size=np.shape(c_mean))
    
    return c_mean * 10**(np.asarray(nsig) * scatter_dex)


#> mass-concentration_vir relation
#> taken from Table 3 of 2014 Dutton & Maccio, plus eq 12 & 13
#> w/ Planck cosmology
#> scatter_dex: lognormal scatter [dex] (0.15, all halos: Maccio 2007, Diemer & Kravtsov 2015), nsig: sigma offsets (None = drawn)
def mass_c_vir_rel(M_virs, zls, cosmo=u.cosmo, scatter_dex=0.15, nsig=None):
    
    #> declarations
    h = cosmo['h0'] / 100      # reduced hubble param
    Ms = (M_virs * h / (1e12)) # solMass/h
    
    #> interating thru each lens
    haloc = np.zeros(len(zls))
    for i, M, zl in zip(range(len(zls)), Ms, zls):
        
        #> getting coeffs (for c_vir vs. M_vir)
        a = 0.537 + ( (1.025-0.537) * np.exp(-0.718 * zl**(1.08)) )
        b = -0.097 + 0.024*zl
        
        #> mass-concentration relation
        log10_c_vir = a + ( b * np.log10(M) )
        haloc[i] = 10**(log10_c_vir)
    
    #> lognormal scatter
    haloc = c_scatter(haloc, scatter_dex, nsig)
    
    return haloc


#> mass-concentration_200 relation
#> taken from Table 3 of 2014 Dutton & Maccio, plus eq 10 & 11
#> w/ Planck cosmology
#> scatter_dex: lognormal scatter [dex] (0.15, all halos: Maccio 2007, Diemer & Kravtsov 2015), nsig: sigma offsets (None = drawn)
def mass_c_200_rel(M_200, zl, cosmo=u.cosmo, scatter_dex=0.15, nsig=None):
    
    #> declarations
    h = cosmo['h0'] / 100    # reduced hubble param
    M = (M_200 * h / (1e12)) # solMass/h
    
    #> getting coeffs (for c_vir vs. M_vir)
    a = 0.520 + ( (0.905 - 0.520) * np.exp(-0.617 * zl**(1.21)) )
    b = -0.101 + 0.026*zl
    
    #> mass-concentration relation
    log10_c_200 = a + ( b * np.log10(M) )
    c_200 = 10**(log10_c_200)
    
    #> lognormal scatter
    c_200 = c_scatter(c_200, scatter_dex, nsig)
    
    return c_200


""" #> STELLAR-M-H REL ===============
================================== """

#> stellar-to-halo mass relation
def stellar_h_mass_rel(M_virs, zls, **kwargs):
    
    #> kwargs
    return_sample = kwargs.get('return_sample', True) # returns lognorm params instead
    nsig = kwargs.get('nsig', None)
    
    #> declarations
    h_shuntov = 0.7 # reduced hubble param of 2022 Shuntov
    
    #> iterating thru each lens
    starm = np.zeros(len(zls))
    logNorm_params = np.empty((len(zls), 2),  dtype='object')
    for i, M_vir, zl in zip(range(len(zls)), M_virs, zls):
        
        #> converting
        logM_vir = np.log10(M_vir * h_shuntov) # log(solMass/h_shuntov)
        
        #> coefficients 
        #> table F.1 bounds are x<z<y, setting to x<=z<y for continuity
        #> the first bounds are 0.2 < z < 0.5 --> changing to z < 0.5
        #> implying no significant evolution between z=0.2 and z=0
        if zl < 0.5:
            logM_1, logM_star_0 = 12.629, 10.855
            beta, delta, gamma  = 0.487, 0.935, 1.939
            sigma_logM          = 0.268
        elif zl < 0.8:
            logM_1, logM_star_0 = 12.793, 10.927
            beta, delta, gamma  = 0.502, 0.802, 3.132
            sigma_logM          = 0.293
        elif zl < 1.1:
            logM_1, logM_star_0 = 12.730, 11.013
            beta, delta, gamma  = 0.454, 1.109, 1.925
            sigma_logM          = 0.250
        elif zl < 1.5:
            logM_1, logM_star_0 = 12.673, 10.967
            beta, delta, gamma  = 0.393, 0.746, 0.335
            sigma_logM          = 0.167
        elif zl < 2.0:
            logM_1, logM_star_0 = 12.787, 11.04
            beta, delta, gamma  = 0.41, 0.716, 1.312
            sigma_logM          = 0.211
        else: # limiting to z<2.0 due to lensing probability
            error.phrase(f'Lens redshift of {zl} is beyond z=2')
            
        #> residual of Eq. 9 from 2022 Shuntov
        def residual(logM_star):
            
            ratio = 10**(logM_star - logM_star_0)
            
            logM_vir_model = ( logM_1 + ( beta * np.log10(ratio) ) 
                              + ( ratio**delta / (1 + ratio**(-gamma)) )
                              - 0.5)
            
            return logM_vir_model - logM_vir
    
        #> minimizing
        lb_logM_star = 6                 # log10(solMass)
        ub_logM_star = 13                # log10(solMass)
        a = np.log10(10**lb_logM_star * h_shuntov**2) # log10(solMass/h_shuntov^2)
        b = np.log10(10**ub_logM_star * h_shuntov**2) # log10(solMass/h_shuntov^2)
        logM_star = brentq(f = residual, # function to minimize
                           a = a,        # lower bound
                           b = b)        # upper bound
        
        #> sampling from Gaussian with mu=logM_star
        if kwargs.get('sigma_logM', None) is not None:
            sigma_logM = kwargs.get('sigma_logM')
        draw = np.random.normal() if nsig is None else nsig[i]
        sample_logM_star = logM_star + draw*sigma_logM
        
        #> saving logNorm params
        logNorm_params[i] = np.array([logM_star, sigma_logM])
        
        #> converting
        M_star = 10**sample_logM_star / h_shuntov**2 # solMass
        starm[i] = M_star
    
    #> returning samples (default)
    if return_sample: return starm
    
    #> returning logNorm params (must be requested)
    return np.array(logNorm_params)


#> sigma offset of given stellar masses from the shmr (inverse of stellar_h_mass_rel)
def shmr_nsig(M_stars, M_virs, zls):
    
    #> declarations
    h_shuntov = 0.7 # reduced hubble param of 2022 Shuntov
    
    #> lognormal params (nsig=0 so no random draws)
    p = stellar_h_mass_rel(M_virs, zls, return_sample=False, nsig=np.zeros(len(zls))).astype(float)
    logM_star, sigma_logM = p[:,0], p[:,1] # log10(solMass/h_shuntov^2), dex
    
    return (np.log10(np.asarray(M_stars) * h_shuntov**2) - logM_star) / sigma_logM


""" #> STELLAR-M-S REL ===============
================================== """

#> stellar mass-size relation (half-light radius)
#> taken from 2025 Cook; Table 4 spheroid-dominated, Eq. 2
def mass_r_relation_25cook(M_stars, zls, morph='spheroid', **kwargs):
    
    #> 2025 Cook mass range of M_* >~ 3e9 M_sol, and 0.3 < z < 1.0
    
    #> setting slope and norm coeffs
    if morph == 'spheroid':
        a_alpha, a_beta =  0.82, 0.36
        b_alpha, b_beta = -1.66, 0.42
    elif morph == 'spheroid-dominated':
        a_alpha, a_beta =  2.9, 0.25
        b_alpha, b_beta = -3.1, 0.60
    
    #> iterating thru each lens
    r_eff = np.zeros(len(zls))
    for i, (M_star, zl) in enumerate(zip(M_stars, zls)):
        
        #> solving for slope and norm
        a = a_beta*(1+zl)**(a_alpha)
        b = b_beta*(1+zl)**(b_alpha)
        
        #> mean logarithmic effective radius
        logR_eff = np.log10(b) + a*np.log10(M_star/1e10) # log10(kpc)
        
        #> sigma eff radius (sigma_log_R_eff = 0.158)
        sigma_perp = 0.158
        sigma_log_R_eff = (sigma_perp) * np.sqrt(1 + a**2)
        
        #> sampling intrinsic size scatter
        if kwargs.get('sigma_log_R_eff', None) is not None:
            sigma_log_R_eff = kwargs.get('sigma_log_R_eff')
        draw = np.random.normal() if kwargs.get('nsig', None) is None else kwargs.get('nsig')[i]
        sample_log_R_eff = logR_eff + draw*sigma_log_R_eff
        r_eff[i] = 10**(sample_log_R_eff) # kpc
    
    return r_eff


#> stellar mass-size relation (half-light radius)
#> taken from Eq. 3, Table 1 of 2014 Van der Wel
def mass_r_relation_14wel(M_stars, zls, **kwargs):
    
    #> kwargs
    nsig = kwargs.get('nsig', None)
    
    #### TWO THINGS -- IS IT 5E10? AND NEW COEFFS FROM 2018 MOWLA -- CAN I USE?
    
    #> iterating thru each lens
    r_eff = np.zeros(len(zls))
    for i, (M_star, zl) in enumerate(zip(M_stars, zls)):
        
        #> early-type coefficients from van der Wel 2014
        if zl < 0.5:
            logA, alpha, sigma_logR = 0.60, 0.75, 0.10
        elif zl < 1.0:
            logA, alpha, sigma_logR = 0.42, 0.71, 0.11
        elif zl < 1.5:
            logA, alpha, sigma_logR = 0.22, 0.76, 0.12
        elif zl < 2.0:
            logA, alpha, sigma_logR = 0.09, 0.76, 0.14
        else: # limiting to z<2.0 due to lensing probability
            error.phrase(f'Lens redshift of {zl} is beyond z=2')
        
        #> mean logarithmic effective radius
        #> Eq. 3 says m*=7e10, but it should be 5e10
        mean_logR = logA + (alpha * np.log10(M_star/(5e10)) ) # log10(kpc)
        
        #> sampling intrinsic size scatter
        draw = np.random.normal() if nsig is None else nsig[i]
        sample_logR = mean_logR + draw*sigma_logR
        
        #> converting to physical kpc
        r_eff[i] = 10**sample_logR
    
    return r_eff


#> stellar mass-size relation (half-light radius)
#> taken from Eq. 4, Table 2 of 2018 Mowla
def mass_r_relation_18mowla(M_stars, zls, **kwargs):
    
    #> kwargs
    return_sample = kwargs.get('return_sample', True) # returns lognorm params instead
    nsig = kwargs.get('nsig', None)
    
    #> iterating thru each lens
    r_eff = np.zeros(len(zls))
    logNorm_params = np.empty(len(zls), dtype='object')
    for i, (M_star, zl) in enumerate(zip(M_stars, zls)):
        
        #> redshift evolution of the params
        #> taken from last paragraph of 6.1 2018 Mowla, quiescent
        logA = -0.52 * np.log10(1+zl) + 0.31
        alpha = 0.57
        sigma_logR = 0.25 # average of Table 1, quiescent
        
        #> mean logarithmic effective radius
        #> Eq. 4 says m*=7e10, but it should be 5e10
        mean_logR = logA + (alpha * np.log10(M_star/(5e10)) ) # log10(kpc)
        
        #> sampling intrinsic size scatter
        draw = np.random.normal() if nsig is None else nsig[i]
        sample_logR = mean_logR + draw*sigma_logR
        
        #> saving logNorm params
        logNorm_params[i] = [mean_logR, sigma_logR]
        
        #> converting to physical kpc
        r_eff[i] = 10**sample_logR
    
    #> returning samples (default)
    if return_sample: return r_eff
    
    #> returning logNorm params (must be requested)
    return logNorm_params


#> sigma offset of given effective radii from the 18mowla msr (inverse; the v3 look-up is built w/ 18mowla)
def msr_nsig(R_effs, M_stars, zls):
    
    #> lognormal params (nsig=0 so no random draws)
    p = np.array(list(mass_r_relation_18mowla(M_stars, zls, return_sample=False, nsig=np.zeros(len(zls)))), dtype=float)
    mean_logR, sigma_logR = p[:,0], p[:,1] # log10(kpc), dex
    
    return (np.log10(np.asarray(R_effs)) - mean_logR) / sigma_logR


#> stellar mass-size relation (half-mass radius)
#> taken from Eq. 1, Table 3 of 2026 Xin
def mass_r_relation_26xin(M_stars, zls):
    
    #> iterating thru each lens
    r_eff = np.zeros(len(zls))
    for i, (M_star, zl) in enumerate(zip(M_stars, zls)):
        
        pass
        
    return r_eff


""" #> QSO LUMINOSITY FN =============
================================== """

#> the quasar luminosity function [from 2010 Oguri & Marshall]
#  quasars per comoving volume per magnitude [Mpc^-3 mag^-1]
def qso_luminosity_fn(z, M, cosmo=u.cosmo):
    
    # M = absolute i-band magnitude of quasars, Mi(z=0)
    
    #> declarations
    h           = cosmo['h0'] / 100
    phi_star    = 5.34e-6 * h**3      # Mpc^-3 mag^-1  [from 2005 Richards+]
    alpha_lt_z3 = -3.31               # alpha at z < 3 [from 2005 Richards+] bright-end slope
    alpha_gt_z3 = -2.58               # alpha at z > 3 [from 2001 Fan+]
    beta        = -1.45               #                [from 2005 Richards+] faint-end slope
    
    #> redshift evolution [from 1999 Madau, Haardt, & Rees]
    zeta   = 2.98  # calibrated from z=0-5 [from 2006 Richards+]
    xi     = 4.05  # ...
    z_star = 1.60  # ...
    xizs   = xi * z_star
    f      = (np.exp(zeta * z) * (1 + np.exp(xizs))) / (np.sqrt(np.exp(xi * z)) + np.sqrt(np.exp(xizs)))**2
    
    #> break absolute magnitude
    M_star = -20.90 + (5 * np.log10(h)) - (2.5 * np.log10(f))
    
    #> bright-end slope
    alpha = np.where(z < 3, alpha_lt_z3, alpha_gt_z3)
    
    #> qso luminosity function
    dM = M - M_star
    return phi_star / (10**(0.4 * (alpha + 1) * dM) + 10**(0.4 * (beta + 1) * dM)) # Mpc^-3 mag^-1

#> richards 2006 i-band k-correction
kcorr_file = './priors/richards2006_table4.csv'
KCORR_Z0   = 0.596 # mag

#> loads the k-correction table
@lru_cache(maxsize=1)
def kcorr_table(loc=kcorr_file):
    df = pd.read_csv(loc)
    return df['z'].to_numpy(), df['K'].to_numpy()

#> returns appropriate K correction value based on z
def kcorr(z, loc=kcorr_file):
    
    #> reading table
    zt, Kt = kcorr_table(loc)
    
    #> checking bounds
    if np.any(np.asarray(z) > zt[-1]): error.phrase('redshift beyond the k-correction table')
    return np.interp(z, zt, Kt) - KCORR_Z0 # mag

#> returns k-corrected apparent magnitude
def appMag(z, absMag, **kwargs):
    return absMag + cosmology.distMod(z, **kwargs) + kcorr(z)

#> returns k-corrected absolute magnitude
def absMag(z, appMag, **kwargs):
    return appMag - cosmology.distMod(z, **kwargs) - kcorr(z)


#> qso source grids
QSO_ZS    = np.linspace(0.05, 5.0, 500) # source redshift grid
QSO_M_MIN = -32                         # mag
QSO_DEPTH = 3.5                         # mag

#> source redshift cdf of qsos brighter than m_faint
@lru_cache(maxsize=4)
def qso_zs_cdf(m_faint, h0, om):
    
    #> cosmology
    cosmo = {'h0': h0, 'omega_m_0': om, 'omega_lam_0': 1 - om}
    
    #> absolute magnitude grid at each redshift
    M = np.linspace(QSO_M_MIN, absMag(QSO_ZS, m_faint, cosmo=cosmo), 400) # mag
    
    #> qsos per redshift
    n    = trapezoid(qso_luminosity_fn(QSO_ZS, M, cosmo), M, axis=0) # Mpc^-3
    dNdz = n * cosmology.dVdz_fast(QSO_ZS, cosmo)                     # sr^-1
    return cumulative_trapezoid(dNdz, QSO_ZS, initial=0)

#> draws source redshifts
def draw_qso_zs(n, m_faint, rng=np.random, cosmo=u.cosmo):
    cdf = qso_zs_cdf(m_faint, cosmo['h0'], cosmo['omega_m_0'])
    return np.interp(rng.random(n) * cdf[-1], cdf, QSO_ZS)

#> draws unlensed apparent magnitudes of n sources at one source redshift
def draw_qso_mag(zs, m_faint, n, rng=np.random, cosmo=u.cosmo):
    M   = np.linspace(QSO_M_MIN, absMag(zs, m_faint, cosmo=cosmo)[0], 400) # mag
    cdf = cumulative_trapezoid(qso_luminosity_fn(zs, M, cosmo), M, initial=0)
    Ms  = np.interp(rng.random(n) * cdf[-1], cdf, M)                     # mag
    return appMag(zs, Ms, cosmo=cosmo)                                   # mag

#> lens redshifts + qso source redshifts
def qsoRedshifts(numGals, **kwargs):
    
    #> kwargs
    z_buffer = kwargs.get('z_buffer', 0.1)  # min zs - zl
    m_lim    = kwargs.get('m_lim', 24.9)    # survey i-band limit [mag]
    cosmo    = kwargs.get('cosmo', u.cosmo) # cosmology
    
    #> redrawing pairs until every zs is behind its zl
    z   = np.zeros((numGals, 2))
    bad = np.arange(numGals)
    for _ in range(maxTries):
        z[bad,0] = ranRedshifts(len(bad), **kwargs)[:,0]
        z[bad,1] = draw_qso_zs(len(bad), m_lim + QSO_DEPTH, cosmo=cosmo)
        bad      = bad[z[bad,1] <= z[bad,0] + z_buffer]
        if not len(bad): break
    if len(bad): error.phrase('Could not find qso sources behind the lenses')
    
    return z


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    import os
    print('> '+os.path.basename(__file__))
    
    #> imports
    import params
    
    #> declarations
    numgals = 1000
    np.random.seed(13)
    
    #> each step on its own
    # redshifts = draw_redshifts(numgals)                                  # (zl, zs)
    redshifts = np.tile([0.5, 2], numgals).reshape(numgals, 2)
    nfw       = draw_nfw(redshifts[:,0], mdef='vir')                     # log10_M_vir, c_vir
    hern      = draw_hern(10**nfw['log10_M_vir'], redshifts[:,0])        # log10_M_star, R_eff, nsigs
    df        = pd.DataFrame(redshifts, columns=['zl', 'zs']).join(nfw).join(hern)
    df        = autoscale(df, nph=50, selDict=params.getSelDict())       # ER, pix_arc, sel
    print(df[ abs(df['ER'] - 1) < 0.05].to_string())
    # print(df.to_string())
    
    
    #> everything together
    # df = sample_priors(numgals, priorDict=params.getPriorDict(all=True), nph=50, seed=13)
    # print(df.to_string())
    
    # end
# thank