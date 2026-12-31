#> name: stellar.py
#> author: John Miller Jr
#> descrp: stellar priors: stellar-to-halo mass relation + stellar mass-size relation (R_eff)

""" #> IMPORTS =======================
================================== """

#> standard imports
import numpy as np
import pandas as pd
from scipy.optimize import brentq

#> modules
import modules.error as error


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


""" #> STELLAR-M-H REL ===============
================================== """

#> shuntov 2022 table F.1 per lens-redshift bin: logM_1, logM_star_0, beta, delta, gamma, sigma_logM
SHMR_ZBINS  = np.array([0.5, 0.8, 1.1, 1.5, 2.0, 2.5, 3.0])
SHMR_COEFFS = np.array([[12.629, 10.855, 0.487, 0.935, 1.939, 0.268],
                        [12.793, 10.927, 0.502, 0.802, 3.132, 0.293],
                        [12.730, 11.013, 0.454, 1.109, 1.925, 0.250],
                        [12.673, 10.967, 0.393, 0.746, 0.335, 0.167],
                        [12.787, 11.04,  0.41,  0.716, 1.312, 0.211],
                        [13.097, 11.254, 0.495, 0.668, 1.077, 0.050],
                        [12.627, 10.92,  0.393, 0.274, 0.446, 0.083]])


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
        elif zl < 2.5:
            logM_1, logM_star_0 = 13.097, 11.254
            beta, delta, gamma  = 0.495, 0.668, 1.077
            sigma_logM          = 0.050
        elif zl < 3.0:
            logM_1, logM_star_0 = 12.627, 10.92
            beta, delta, gamma  = 0.393, 0.274, 0.446
            sigma_logM          = 0.083
        else: # limiting to z<3.0 due to lensing probability
            error.phrase(f'Lens redshift of {zl} is beyond z=3')
            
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


#> stellar masses [solMass] from the shmr (inverse tabulated per redshift bin)
def stellar_mass_fast(M_virs, zls, nsig, sigma_logM=None, n=70001):
    
    #> declarations
    h_shuntov = 0.7
    ib = np.searchsorted(SHMR_ZBINS, zls, side='right')
    if np.any(ib >= len(SHMR_ZBINS)): error.phrase(f'Lens redshift of {np.max(zls)} is beyond z=3')
    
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


#> effective radii [kpc] from the mowla 2018 msr
def eff_radius_fast(M_stars, zls, nsig):
    logA = -0.52*np.log10(1 + zls) + 0.31
    return 10**(logA + 0.57*np.log10(M_stars/5e10) + nsig*0.25) # kpc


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


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    import os
    print('> '+os.path.basename(__file__))
    

    # end
# thank