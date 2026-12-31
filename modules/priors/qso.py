#> name: qso.py
#> author: John Miller Jr
#> descrp: quasar luminosity function [2010 Oguri & Marshall], i-band k-correction + qso source draws

""" #> IMPORTS =======================
================================== """

#> standard imports
import numpy as np
import pandas as pd
from functools import lru_cache
from scipy.integrate import cumulative_trapezoid, trapezoid

#> modules
import cosmology
from modules.units import u; u=u()
import modules.error as error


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
kcorr_file = './modules/priors/richards2006_table4.csv'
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


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    import os
    print('> '+os.path.basename(__file__))
    

    # end
# thank