#> name: redshifts.py
#> author: John Miller Jr
#> descrp: lens + source redshift priors

""" #> IMPORTS =======================
================================== """

#> standard imports
import numpy as np
import pandas as pd

#> modules
from modules.units import u; u=u()
import modules.error as error
from modules.truncated_mvn_sampler.minimax_tilting_sampler import TruncatedMVN

#> priors
from .qso import QSO_DEPTH, draw_qso_zs
from .halo import draw_halo_zl

#> declarations
maxTries = 100
obs_redshift_file = '../observed_quads/data/combined/redshifts.csv'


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
               'qso': qsoRedshifts,}                # halo-population zl + qso luminosity fn zs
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


""" #> QSO REDSHIFTS =================
================================== """

#> lens redshifts + qso source redshifts
def qsoRedshifts(numGals, **kwargs):
    
    #> kwargs
    z_buffer = kwargs.get('z_buffer', 0.1)  # min zs - zl
    m_lim    = kwargs.get('m_lim', 24.9)    # survey i-band limit [mag]
    zl_func  = kwargs.get('zl_func', 'hmf') # lens redshifts: 'hmf' halo population, 'obs' observed calibration
    cosmo    = kwargs.get('cosmo', u.cosmo) # cosmology
    
    #> redrawing pairs until every zs is behind its zl
    z   = np.zeros((numGals, 2))
    bad = np.arange(numGals)
    for _ in range(maxTries):
        if zl_func == 'hmf': z[bad,0] = draw_halo_zl(len(bad), **kwargs)
        if zl_func == 'obs': z[bad,0] = ranRedshifts(len(bad), **kwargs)[:,0]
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
    

    # end
# thank