#> name: halo.py
#> author: John Miller Jr
#> descrp: dark matter halo priors: halo mass function + mass-concentration relation

""" #> IMPORTS =======================
================================== """

#> standard imports
import numpy as np
import pandas as pd
from functools import lru_cache
from scipy.integrate import cumulative_trapezoid

#> modules
import cosmology
from modules.units import u; u=u()
import modules.error as error
from colossus.lss import mass_function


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
def halo_cdf(zl, h, log10Mmin=11.5, log10Mmax=14.5, mdef='vir', ngrid=4096, trim=True, norm=True):
    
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
    if norm: cdf /= cdf[-1] # normalizing based on total comoving numer density of halos in the selected mass interval
                            # i.e., normalizing between (0, 1)
    
    #> full grid (halo cdf table)
    if not trim: return lnm, cdf
    
    #> removing repeated values in the high-mass tail
    #> i.e., keeping only positively increasing cdf values
    keep = np.concatenate(([True], np.diff(cdf) > 0)) 
    lnm, cdf = lnm[keep], cdf[keep]
    cdf[-1] = 1
        
    return lnm, cdf # ln(solM/h), normalized cdf


#> halo cdf table on a lens-redshift grid (built once per cosmology + mass range)
@lru_cache(maxsize=None)
def halo_cdf_table(h, Om0, log10Mmin=11.5, log10Mmax=14.5, mdef='vir', ngrid=4096, dz=0.01, zmin=0.0, zmax=3.0):
    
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


#> halo masses [log10(solMass)] drawn at lens redshifts zl from the halo cdf table
def hmf_draw(zl, table, h):
    
    #> neighbouring rows
    zg = table[0]
    i  = np.clip(np.searchsorted(zg, zl) - 1, 0, len(zg) - 2)
    w  = np.clip((zl - zg[i]) / (zg[i+1] - zg[i]), 0, 1)
    
    return hmf_invert(np.random.random(len(zl)), i, w, table)/np.log(10) - np.log10(h)


""" #> LENS REDSHIFTS ================
================================== """

#> lens-redshift cdf of the halo population: comoving volume x halos in the mass range
@lru_cache(maxsize=None)
def halo_zl_cdf(h, Om0, log10Mmin=11.5, log10Mmax=14.5, mdef='vir', ngrid=4096, zmin=0.01, zmax=3.0, dz=0.005):
    
    #> lens-redshift grid
    zg = np.linspace(zmin, zmax, int(round((zmax - zmin)/dz)) + 1)
    
    #> halos per redshift
    n    = np.array([halo_cdf(z, h, log10Mmin, log10Mmax, mdef, ngrid, trim=False, norm=False)[1][-1] for z in zg]) # (Mpc/h)^-3
    dNdz = n * cosmology.dVdz_fast(zg, {'h0': 100*h, 'omega_m_0': Om0, 'omega_lam_0': 1 - Om0})
    
    return zg, cumulative_trapezoid(dNdz, zg, initial=0)


#> draws lens redshifts from the halo population
def draw_halo_zl(n, **kwargs):
    
    #> kwargs
    cosmo     = kwargs.get('cosmo', u.cosmo)          # cosmology
    log10Mmin = kwargs.get('hmf_log10Mmin', 11.5)     # min log10(M/solM)
    log10Mmax = kwargs.get('hmf_log10Mmax', 14.5)     # max log10(M/solM)
    mdef      = kwargs.get('mdef', 'vir')             # halo mass definition
    ngrid     = kwargs.get('hmf_ngrid', 4096)         # number grid
    zl_min    = kwargs.get('zl_min', 0.01)            # min lens redshift
    zl_max    = kwargs.get('zl_max', 3.0)             # max lens redshift
    
    #> cdf
    ccosmo  = cosmology.colossus_cosmology(cosmo)
    zg, cdf = halo_zl_cdf(ccosmo.H0/100, ccosmo.Om0, log10Mmin, log10Mmax, mdef, ngrid, zl_min, zl_max)
    
    return np.interp(np.random.random(n) * cdf[-1], cdf, zg)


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


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    import os
    print('> '+os.path.basename(__file__))
    

    # end
# thank