#> name: cosmology.py
#> author: John Miller Jr
#> descrp: calculates various cosmological params for lensing

""" #> IMPORTS =======================
================================== """

#> standard imports
import numpy as np
import scipy as sp

#> modules
from modules.units import u; u=u()


""" #> COSMOLOGY =====================
================================== """

#> calculates angular diameter distance (Mpc) between z_1 and z_2
def angDist(z1, z2, cosmo=u.cosmo):
    """
    z1 [float]: first redshift
    
    z2 [float]: second redshift

    cosmo [dict, opt.]: cosmo params
    
    returns: D12 # Mpc
    """

    #> dimensionless friedman eq; 2023 Birrer Eq. 12
    #! technically 1/E
    E = lambda z: 1 / ( cosmo['omega_m_0']*(1 + z)**3 + 
                        cosmo['omega_lam_0'] )**0.5
    
    #> comoving distance; 2023 Birrer Eq. 10 & 11
    X_1 = (u.c_km/cosmo['h0']) * sp.integrate.quad(E, 0, z1)[0]
    X_2 = (u.c_km/cosmo['h0']) * sp.integrate.quad(E, 0, z2)[0]
    
    #> angular diameter distance; 2024 Saha Eq. 19
    D12 = ( X_2 - X_1 ) / ( 1 + z2 )
    
    return D12 # Mpc


#> returns the comoving distance between two redshifts
def comovingDist(z1, z2, cosmo=u.cosmo):
    """
    z1 [float]: first redshift
    
    z2 [float]: second redshift

    cosmo [dict, opt.]: cosmo params
    
    returns: X_1 # Mpc
    """

    #> dimensionless friedman eq; 2023 Birrer Eq. 12
    E = lambda z: 1 / ( cosmo['omega_m_0']*(1 + z)**3 + 
                        cosmo['omega_lam_0'] )**0.5
    
    #> comoving distance; 2023 Birrer Eq. 10 & 11
    X_1 = (u.c_km/cosmo['h0']) * sp.integrate.quad(E, z1, z2)[0]
    
    return X_1 # Mpc


#> returns hubble constant at given redshift
def hubble(z, cosmo=u.cosmo):
    """
    z [float]: redshift

    cosmo [dict, opt.]: cosmo params
    
    returns: H(z) # 1 / s
    """

    #> hubble constant at a given redshift (km/s/Mpc)
    Hz = cosmo['h0'] * ( cosmo['omega_m_0']*(1 + z)**3 + cosmo['omega_lam_0'] )**0.5 # km/s/Mpc

    return Hz / u.km_mpc # 1/s


#> calculates kappa constant
def sigmaCrit(zd, zs, cosmo=u.cosmo):
    """
    zd [float]: lens redshift
    
    zs [float]: source redshift

    cosmo [dict, opt.]: cosmo params
    
    returns: sigmaCrit # solMass / kpc^2
    """
    
    #> angular diameter distances
    Dd  = angDist( 0, zd, cosmo)
    Ds  = angDist( 0, zs, cosmo)
    Dds = angDist(zd, zs, cosmo)
    
    #> sigmaCrit
    kC = ( u.c_cm**2 * Ds ) / ( 4*np.pi*u.G * Dds * Dd * u.cm_mpc ) # g/cm^2
    
    #> converting from g/cm^2 --> solMass/kpc^2
    kC /= u.solMass      # g/cm^2 --> solMass/cm^2
    kC *= (u.cm_kpc**2)  # solMass/cm^2 --> solMass/kpc^2
    
    return kC # solMass/kpc^2


#> calculates the critical density at a given redshift
def critDensity(z, cosmo=u.cosmo):
    """
    z [float]: redshift

    cosmo [dict, opt.]: cosmo params
    
    returns: rhoc # solMass / kpc^3
    """
    
    #> hubble param at redshift
    Hz = hubble(z, cosmo)
    
    #> rho crit
    rhoc = (3 * Hz**2) / (8*np.pi*u.G) # g/cm^3
    
    #> converting
    rhoc /= u.solMass     # g/cm^3 --> solMass/cm^3
    rhoc *= (u.cm_kpc**3) # solMass/cm^3 --> solMass/kpc^3

    return rhoc # solMass/kpc^3


#> returns the density contrast for a virialized halo at redshift z
#> from eq 6 of 1997 Bryan & Norman, and eq 1 of 2014 van den Bosch 
def densityContrast(z, cosmo=u.cosmo):
    
    #> dimensionless friedman eq; 2023 Birrer Eq. 12
    E = lambda z: ( cosmo['omega_m_0']*(1 + z)**3 + cosmo['omega_lam_0'] )**0.5
    
    #> omega_m(z); 1997 Bryan & Norman
    omega_m_z = ( cosmo['omega_m_0'] * (1+z)**3 ) / E(z)**2
    x = omega_m_z - 1
    
    #> density contrast; 1997 Bryan & Norman Eq. 6
    delta_vir_c = 18*(np.pi**2) + 82*x - 39*(x**2)
    
    return delta_vir_c


#> calculates the einstein radius for a given lens M, zl, zs
def einRadius(logM, zd, zs, cosmo=u.cosmo):

    #> angular diameter distances
    Dd  = angDist( 0, zd, cosmo) # Mpc
    Ds  = angDist( 0, zs, cosmo) # Mpc
    Dds = angDist(zd, zs, cosmo) # Mpc
    
    #> fractions
    frac1 = ( (4 * u.G_kpc_solMass * (10**logM) ) / u.c_kpc**2 ) / 1e3 # Mpc
    ER = ( (frac1 * Dds) / (Ds * Dd) )**0.5 * u.arc_rad # arcsecond

    return ER # arcsec

#> calculates redshifts from linear einstein radius bins
def linear_ER_bins(bprof, zs_min, zs_max, ER_bins, **kwargs):
    
    #> imports
    import newtlens
    from copy import deepcopy
    from scipy.optimize import brentq
    
    #> unpacking kwargs
    nph_ref = kwargs.get('nph_ref', 50)   # nph of bprof's pix_arc
    xtol    = kwargs.get('xtol', 1e-3)    # zs tolerance
    
    #> einstein radius at a source redshift
    def ER_zs(zs):
        
        #> galaxy at zs
        b            = deepcopy(bprof)
        b['zs']      = zs
        b['sigCrit'] = sigmaCrit(b['zl'], zs) # solMass/kpc^2
        
        #> first estimate
        ER = newtlens.ER_bprof(b, **kwargs) # arcsec
        
        #> rescaling pix_arc so the ER is half the grid, then refining
        if np.isfinite(ER) and ER > 0:
            b['pix_arc'] = 0.5 * nph_ref / ER   # pix/arcsec
            ER = newtlens.ER_bprof(b, **kwargs) # arcsec
        
        return ER
    
    #> getting min + max ER
    min_ER = ER_zs(zs_min) # arcsec
    max_ER = ER_zs(zs_max) # arcsec
    
    #> linear spacing between ER
    ER_points = np.linspace(min_ER, max_ER, ER_bins)
    
    #> function to find the root of
    def func(zs, tER):
        return ER_zs(zs) - tER
    
    #> end points
    zs_points     = np.zeros_like(ER_points)
    zs_points[0]  = zs_min
    zs_points[-1] = zs_max
    
    #> iterating thru each ER point
    for i in range(1, ER_bins - 1):
        zs_points[i] = brentq(func, zs_min, zs_max, args=(ER_points[i],), xtol=xtol)
    
    return zs_points, ER_points


""" #> VECTORIZED DISTANCES ========
================================== """

#> gauss-legendre nodes + weights for the comoving integral
GL_X, GL_W = np.polynomial.legendre.leggauss(48)

#> comoving distance [Mpc] at each redshift
def comoving_fast(z, cosmo=u.cosmo):
    z  = np.atleast_1d(np.asarray(z, dtype=float))
    zz = 0.5 * z[:,None] * (GL_X[None,:] + 1)
    iE = 1 / np.sqrt(cosmo['omega_m_0']*(1 + zz)**3 + cosmo['omega_lam_0'])
    return (u.c_km/cosmo['h0']) * 0.5 * z * (iE*GL_W).sum(axis=1) # Mpc


#> angular diameter distance [Mpc] between z1 and z2 (arrays)
def angDist_fast(z1, z2, cosmo=u.cosmo):
    return (comoving_fast(z2, cosmo) - comoving_fast(z1, cosmo)) / (1 + np.asarray(z2, dtype=float)) # Mpc


#> critical surface density [solMass/kpc^2] (arrays)
def sigmaCrit_fast(zd, zs, cosmo=u.cosmo):
    
    #> angular diameter distances
    Dd  = angDist_fast(0*np.asarray(zd), zd, cosmo) # Mpc
    Ds  = angDist_fast(0*np.asarray(zs), zs, cosmo) # Mpc
    Dds = angDist_fast(zd, zs, cosmo)               # Mpc
    
    #> sigma crit
    kC  = ( u.c_cm**2 * Ds ) / ( 4*np.pi*u.G * Dds * Dd * u.cm_mpc )  # g/cm^2
    return kC / u.solMass * u.cm_kpc**2                               # solMass/kpc^2


#> distance modulus at each redshift
def distMod(z, cosmo=u.cosmo):
    DL = (1 + np.asarray(z, dtype=float)) * comoving_fast(z, cosmo) # Mpc
    return (5 * np.log10(DL)) + 25                                  # mag [+25 is from Mpc]


#> comoving volume per redshift per steradian
def dVdz_fast(z, cosmo=u.cosmo):
    E = np.sqrt(cosmo['omega_m_0']*(1 + z)**3 + cosmo['omega_lam_0'])
    return comoving_fast(z, cosmo)**2 * (u.c_km/cosmo['h0']) / E # Mpc^3 sr^-1


""" #> CONVERSIONS ===================
================================== """

#> changes kpc to arcsec
def kpc_to_arcsec(r, zl):
    return (r / 1000) / angDist(0, zl) * u.arc_rad # kpc --> arcsec


""" #> MASS / COLOSSUS ===============
================================== """


#> changes mass and concentration based on a difference in mdef
def change_mdef(logmass, c, z, mdef_in='vir', mdef_out='200c', cosmo=u.cosmo):
    
    #> imports
    from colossus.halo import mass_defs
    
    #> colossus cosmology
    ccosmo = colossus_cosmology(cosmo)
    h = ccosmo.H0 / 100 # reduced hubble param
    
    #> converting
    M_in                = 10**logmass * h  # solMass --> solMass/h
    M_out, R_out, c_out = mass_defs.changeMassDefinition(M_in, c, z, mdef_in, mdef_out, profile='nfw')
    
    return np.log10(M_out / h), c_out # log10(solMass), []


#> returns colossus cosmology
def colossus_cosmology(cosmo=u.cosmo):
    
    #> imports
    from colossus.cosmology import cosmology as ccos
    
    ccosmo = ccos.setCosmology('myCosmo', 
                               params=ccos.cosmologies['planck18'], # initial base cosmology (keeps Ob0, sigma8, and ns)
                               H0 =cosmo['h0'],            # H0
                               Om0=cosmo['omega_m_0'],     # omega_m_0
                               relspecies=True,            # allows for non-zero omega_gamma
                               flat=True)                  # ignores Ode0
    return ccosmo
        

""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    import os
    print('> '+os.path.basename(__file__))
    
    
    
    # end
# thank