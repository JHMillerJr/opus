#> name: profiles.py
#> author: John Miller Jr
#> descrp: analytic lens profiles for opus (CSE NFW/hernquist, multipoles, external shear): deflections, jacobians, lens potentials

""" #> IMPORTS =======================
================================== """

#> standard imports
import numpy as np

#> modules
from modules.units import u; u=u()

""" #> CSE COEFFICIENTS ==============
================================== """

#> NFW CSE coefficients (Ai, Si) (16; lower accuracy); 10^-2 in kappa
NFW_COEFFS = np.array([
    [1.434960e-16, 4.041628e-06], [5.232413e-14, 3.086267e-05],
    [2.666660e-12, 1.298542e-04], [7.961761e-11, 4.131977e-04],
    [2.306895e-09, 1.271373e-03], [6.742968e-08, 3.912641e-03],
    [1.991691e-06, 1.208331e-02], [5.904388e-05, 3.740521e-02],
    [1.693069e-03, 1.153247e-01], [4.039850e-02, 3.472038e-01],
    [5.665072e-01, 1.017550e+00], [3.683242e+00, 3.253031e+00],
    [1.582481e+01, 1.190315e+01], [6.340984e+01, 4.627701e+01],
    [2.576763e+02, 1.842613e+02], [1.422619e+03, 8.206569e+02]
    ], dtype=np.float32).astype(np.float64)

#> hernquist CSE coefficients (Ai, Si) (13; lower accuracy); 10^-2 in kappa
HERN_COEFFS = np.array([
    [7.775712e-16, 4.426947e-06], [3.279878e-13, 3.551219e-05],
    [2.374931e-11, 1.639271e-04], [1.137151e-09, 6.047024e-04],
    [5.314908e-08, 2.180958e-03], [2.466940e-06, 7.843573e-03],
    [1.125917e-04, 2.809420e-02], [4.700637e-03, 9.893403e-02],
    [1.257748e-01, 3.246017e-01], [9.744152e-01, 9.409923e-01],
    [1.434502e+00, 2.929948e+00], [5.548243e-01, 1.545137e+01],
    [6.123431e-01, 1.883671e+03]
    ], dtype=np.float32).astype(np.float64)


""" #> NFW + HERNQUIST PARAMS ========
================================== """

#> NFW: logmass, concentration, rhoc(z), delta --> radius (r_s), rho0 (= 4 rho_s, CSE normalization)
def nfw_params(prof, rhoc, delta):
    
    #> declarations
    c = prof['concentration']      # []
    M = 10**prof['logmass']        # solMass (mdef halo mass)
    
    #> scale radius: r_s = r_delta / c
    prof['radius'] = (1/c) * ((3. * M) / (delta * 4 * np.pi * rhoc))**(1./3.)   # kpc
    
    #> CSE normalization: rho0 = 4 rho_s
    prof['rho0'] = 4 * (delta/3.) * (c**3.) / (np.log(1+c) - (c/(1+c))) * rhoc  # solMass/kpc^3
    
    return prof


#> HERN: effrad (R_e) --> radius (r_b); logmass, r_b --> norm
def hern_params(prof):
    
    #> scale radius: r_b = 0.551 R_e
    prof['radius'] = prof['effrad'] * 0.551  # kpc
    
    #> CSE normalization (radius = r_b, NOT R_e!!)
    prof['norm'] = (10**prof['logmass']) / (2.*np.pi*(prof['radius'])**3)  # solMass/kpc^3
    
    return prof


""" #> CSE PROFILE ===================
================================== """

#> CSE initialization
def cse_frame(x, y, prof, norm_key, angDist, sigCrit):
    
    #> unpacking kwargs
    arc_rad = u.arc_rad                             # arcsec/rad
    x0      = prof.get('x0', 0.0)                   # arcsec
    y0      = prof.get('y0', 0.0)                   # arcsec
    q       = prof.get('axisrat', 1.0)              # []
    r0      = prof.get('radius', 1.0)               # kpc
    rho0    = prof.get(norm_key, 0.0)               # solMass/kpc^3
    th      = prof.get('theta', 0.0) * np.pi/180    # deg --> rad
    
    #> declarations
    ct    = np.cos(th)
    st    = np.sin(th)
    denom = (r0 / np.sqrt(q) / angDist) * arc_rad   # r0' [arcsec]
    bnorm = r0*rho0 / sigCrit                       # b_norm []
    
    #> shifting, rotating, and scaling points (arcsec --> units of r0')
    Xr  = (  (x - x0)*ct + (y - y0)*st ) / denom
    Yr  = ( -(x - x0)*st + (y - y0)*ct ) / denom
    shp = Xr.shape
    
    #> flattening and reshaping
    Xr = Xr.ravel()[None]                           # shape=(1,N)
    Yr = Yr.ravel()[None]                           # shape=(1,N)
    
    return Xr, Yr, shp, q, ct, st, denom, bnorm


#> CSE deflection angles
def cse_alpha(x, y, prof, coeffs, norm_key, angDist, sigCrit):
    
    #> profile frame
    Xr, Yr, shp, q, ct, st, denom, bnorm = cse_frame(x, y, prof, norm_key, angDist, sigCrit)
    
    #> getting coefficents
    Ai = coeffs[:,0,None]                 # shape=(Nc,1)
    Si = coeffs[:,1,None]                 # shape=(Nc,1)
    
    #> declarations
    X2 = Xr*Xr
    Y2 = Yr*Yr
    q2 = q*q
    
    #>>># DEFLECT #<<<#
    
    #> separating equations
    lowp = np.sqrt(q2*(Si*Si + X2) + Y2)  # eq 18, shape=(Nc,N)
    upp  = (lowp + Si)**2 + (1 - q2)*X2   # eq 17
    w    = Ai*q / (Si * lowp * upp)       # part of eq 19/20
    
    #> calculating deflection angles! (and reshapes)
    gx = (w*Xr*(lowp + q2*Si)).sum(axis=0).reshape(shp)  # eq 19
    gy = (w*Yr*(lowp + Si)   ).sum(axis=0).reshape(shp)  # eq 20
    
    #> scaling (--> arcsec)
    scale = bnorm * denom
    gx   *= scale          # arcsec
    gy   *= scale          # arcsec
    
    #> rotating back
    gx_ = gx*ct - gy*st
    gy_ = gx*st + gy*ct
    
    return gx_, gy_ # arcsec, arcsec


#> CSE deflection angles + jacobian (Oguri 2021 eqs 19-23)
def cse_alpha_jac(x, y, prof, coeffs, norm_key, angDist, sigCrit):
    
    #> profile frame
    Xr, Yr, shp, q, ct, st, denom, bnorm = cse_frame(x, y, prof, norm_key, angDist, sigCrit)
    
    #> getting coefficents
    Ai = coeffs[:,0,None]                 # shape=(Nc,1)
    Si = coeffs[:,1,None]                 # shape=(Nc,1)
    
    #> declarations
    X2    = Xr*Xr                         # shape=(1,N)
    Y2    = Yr*Yr                         # shape=(1,N)
    XY    = Xr*Yr                         # shape=(1,N)
    q2    = q*q
    Si2   = Si*Si
    q2Si  = q2*Si                         # q^2 s
    q2Si2 = q2Si*Si                       # q^2 s^2
    Aiq_Si = Ai*q/Si                      # A q/s
    
    #>>># DEFLECT + JACOBIAN #<<<#
    
    #> separating equations
    lowp   = np.sqrt(q2*(Si2 + X2) + Y2)  # eq 18, shape=(Nc,N)
    lowps  = lowp + Si                    # psi + s
    upp    = lowps*lowps + (1 - q2)*X2    # eq 17
    A      = Aiq_Si / upp                 # Ai q/(s Psi)
    ilowp  = 1/lowp                       # 1/psi
    ilowp2 = ilowp*ilowp                  # 1/psi^2
    
    #> numerators
    ax     = Xr*(lowp + q2Si)             # X (psi + q^2 s)
    ay     = Yr*lowps                     # Y (psi + s)
    
    #> calculating deflection angles!
    pil    = A*ilowp                      # A q/(s psi Psi)
    gx     = (pil*ax).sum(axis=0)         # eq 19
    gy     = (pil*ay).sum(axis=0)         # eq 20
    
    #> shared jacobian terms
    B      = q2Si*ilowp2*ilowp            # q^2 s/psi^3
    C      = 2*ilowp2/upp                 # 2/(psi^2 Psi)
    
    #> calculating alpha derivatives
    gxx    = ( A*(1 + B*(q2Si2 + Y2) - ax*ax*C)).sum(axis=0)  # eq 21
    gyy    = ( A*(1 + B*(Si2 + X2)   - ay*ay*C)).sum(axis=0)  # eq 22
    gxy    = (-A*(XY*B + ax*ay*C)).sum(axis=0)                # eq 23
    
    #> back to original shape
    gx  = gx.reshape(shp)
    gy  = gy.reshape(shp)
    gxx = gxx.reshape(shp)
    gxy = gxy.reshape(shp)
    gyy = gyy.reshape(shp)
    
    #>>># DEFLECT #<<<#
    
    #> scaling (--> arcsec)
    scale = bnorm * denom
    gx   *= scale          # arcsec
    gy   *= scale          # arcsec
    
    #> rotating deflection angles back
    gx_ = gx*ct - gy*st
    gy_ = gx*st + gy*ct
    
    #>>># JACOBIAN #<<<#
    
    #> scaling jacobian
    gxx *= bnorm
    gxy *= bnorm
    gyy *= bnorm
    
    #> rotating jacobian back
    c2   = ct*ct
    s2   = st*st
    cs   = ct*st
    gxx_ = gxx*c2 - 2*gxy*cs + gyy*s2
    gyy_ = gxx*s2 + 2*gxy*cs + gyy*c2
    gxy_ = (gxx - gyy)*cs + gxy*(c2 - s2)
    
    return gx_, gy_, gxx_, gxy_, gxy_, gyy_ # arcsec, arcsec, [], [], [], []


#> CSE: lens potential
def cse_lpot(x, y, prof, coeffs, norm_key, angDist, sigCrit):
    
    #> profile frame
    Xr, Yr, shp, q, ct, st, denom, bnorm = cse_frame(x, y, prof, norm_key, angDist, sigCrit)
    
    #> getting coefficents
    Ai = coeffs[:,0,None]                 # shape=(Nc,1)
    Si = coeffs[:,1,None]                 # shape=(Nc,1)
    
    #> declarations
    X2 = Xr*Xr
    q2 = q*q
    q_Si = q/Si
    
    #> separating equations
    lowp = np.sqrt(q2*(Si*Si + X2) + Yr*Yr)
    upp = (lowp + Si)**2 + X2*(1 - q2)
    
    #> calculating lpot!
    lpot = (Ai * ((q_Si/2)*np.log(upp) - (q_Si)*np.log((1+q)*Si))).sum(axis=0)

    #> scaling (--> rad^2)
    r0    = prof.get('radius', 1.0)
    scale = bnorm * (r0 / np.sqrt(q) / angDist)**2     # rad^2
    lpot  = (lpot * scale).reshape(shp)

    return lpot # rad^2


""" #> MULT CONVERSIONS ==============
================================== """

#> oh 2025 conversions
def oh25(prof, direction='from', **kwargs):
    
    #> unpacking kwargs
    am    = prof.get('norm', 0.0)             # a_m/a or a_m
    gam   = prof.get('slope', 2)              # []
    th    = prof.get('theta', 0.0)            # deg
    th_E  = kwargs.get('theta_E', 1.0)        # SIE einstein radius [arcsec]
    q     = kwargs.get('axisrat', 1.0)        # SIE axis ratio
    th_st = kwargs.get('theta_host', 0.0)     # host position angle [deg]
    
    #> declarations
    th0 = th_E / np.sqrt(q)                   # arcsec
    fac = th0**(2 - gam)                      # arcsec^(2-gam)
    
    #> oh25 --> opus
    if direction == 'from': return prof | {'norm': am*fac, 'theta': th_st + th}
    
    #> opus --> oh25
    return prof | {'norm': am/fac, 'theta': th - th_st}


#> MULT: oh25 --> opus norm + theta
def mult_params(prof, df, host):
    
    #> modules
    import modules.error as error
    
    #> host center
    if host is not None: prof |= {'x0': host['x0'], 'y0': host['y0']}
    
    #> host position angle
    if host is not None: th_st = host['theta'] # deg
    else:                th_st = 0.0           # deg
    
    #> m=1: host angle only (no oh25)
    if prof.get('m', 1) == 1: 
        prof['theta'] = th_st + prof.get('theta', 0.0)        # deg
        return prof
    
    #> no lookup ER
    if df is None and prof.get('slope', 2) != 2: 
        error.phrase('oh25 conversion with slope != 2 needs the lookup ER (priors on)')
    
    #> declarations
    th_E  = df['ER'] if df is not None else 1.0               # arcsec
    q     = host['axisrat'] if host is not None else 1.0
    
    #> converting
    prof |= oh25(prof, 'from', theta_E=th_E, axisrat=q, theta_host=th_st)
    
    return prof


""" #> MULTIPOLES ====================
================================== """

#> MULT initialization
def mult_frame(x, y, prof):
    
    #> unpacking kwargs
    x0  = prof.get('x0', 0.0)                 # arcsec
    y0  = prof.get('y0', 0.0)                 # arcsec
    m   = prof.get('m', 1)                    # []
    am  = prof.get('norm', 0.0)               # a_m []
    gam = prof.get('slope', 2)                # []
    th  = prof.get('theta', 0.0) * np.pi/180  # deg --> rad
    
    #> declarations
    if gam == m:
        k = 0
        import modules.error as error
        error.highlight(f'For multipoles, gamma != m: {gam}={m}')
    else:
        k = am / (gam**2 - m**2)              # keeton 2003 convention
    
    #> shifting points
    Xr = x - x0                               # arcsec
    Yr = y - y0                               # arcsec
    r2 = Xr*Xr + Yr*Yr
    
    #> angular terms
    mphi = m*(np.arctan2(Yr, Xr) - th)
    cm   = np.cos(mphi)
    sm   = np.sin(mphi)
    
    return Xr, Yr, r2, cm, sm, m, gam, k


#> MULT deflection angles
def mult_alpha(x, y, prof):
    
    #> multipole frame
    Xr, Yr, r2, cm, sm, m, gam, k = mult_frame(x, y, prof)
    
    #> declarations
    pos = r2 > 0                                 # avoids r=0
    r2s = np.where(pos, r2, 1.0)                 # arcsec^2
    R   = np.where(pos, r2s**(0.5*gam - 1), 0.0) # r^(gam-2)
    
    #>>># DEFLECT #<<<#
    
    #> numerators
    F = gam*Xr*cm + m*Yr*sm                      # gam X cos + m Y sin
    G = gam*Yr*cm - m*Xr*sm                      # gam Y cos - m X sin
    
    #> calculating deflection angles!
    gx = k*R*F
    gy = k*R*G
    
    return gx, gy # arcsec, arcsec


#> MULT deflection angles + jacobian
def mult_alpha_jac(x, y, prof):
    
    #> multipole frame
    Xr, Yr, r2, cm, sm, m, gam, k = mult_frame(x, y, prof)
    
    #> declarations
    pos = r2 > 0                                 # avoids r=0
    r2s = np.where(pos, r2, 1.0)                 # arcsec^2
    R   = np.where(pos, r2s**(0.5*gam - 1), 0.0) # r^(gam-2)
    R4  = R / r2s                                # r^(gam-4)
    X2  = Xr*Xr                                  # arcsec^2
    Y2  = Yr*Yr                                  # arcsec^2
    XY  = Xr*Yr                                  # arcsec^2
    g_2 = gam - 2                                # gam - 2
    m2  = m*m                                    # m^2
    gm  = gam*m                                  # gam m
    
    #>>># DEFLECT + JACOBIAN #<<<#
    
    #> numerators
    F = gam*Xr*cm + m*Yr*sm                      # gam X cos + m Y sin
    G = gam*Yr*cm - m*Xr*sm                      # gam Y cos - m X sin
    
    #> calculating deflection angles!
    gx = k*R*F
    gy = k*R*G
    
    #> calculating derivatives
    gxx = k*R4*(g_2*Xr*F + gam*r2*cm + gm*XY*sm - m2*Y2*cm)
    gxy = k*R4*(g_2*Yr*F + m*r2*sm   - gm*X2*sm + m2*XY*cm)
    gyy = k*R4*(g_2*Yr*G + gam*r2*cm - gm*XY*sm - m2*X2*cm)
    
    return gx, gy, gxx, gxy, gxy, gyy # arcsec, arcsec, [], [], [], []


#> MULT: lens potential
def mult_lpot(x, y, prof):
    
    #> multipole frame
    Xr, Yr, r2, cm, sm, m, gam, k = mult_frame(x, y, prof)
    
    #> calculating lpot
    lpot = k * r2**(0.5*gam) * cm / u.arc_rad**2
    
    return lpot # rad^2


""" #> EXTERNAL SHEAR ================
================================== """

#> EX initialization
def shear_frame(prof):
    
    #> unpacking kwargs
    g  = prof.get('norm',  0.0)              # gamma []
    th = prof.get('theta', 0.0) * np.pi/180  # deg --> rad
    
    #> declarations
    c2 = np.cos(2*th)
    s2 = np.sin(2*th)
    
    return g, th, c2, s2


#> EX: deflection angles
def shear_alpha(x, y, prof):
    
    #> shear frame
    g, th, c2, s2 = shear_frame(prof)
    
    #>>># DEFLECT #<<<#
    
    #> calculating deflection angles!
    gx = -g*(x*c2 + y*s2)
    gy = -g*(x*s2 - y*c2)
    
    return gx, gy # arcsec, arcsec


#> EX: deflection angles + jacobian
def shear_alpha_jac(x, y, prof):
    
    #> shear frame
    g, th, c2, s2 = shear_frame(prof)
    
    #>>># DEFLECT + JACOBIAN #<<<#
    
    #> calculating deflection angles!
    gx = -g*(x*c2 + y*s2)
    gy = -g*(x*s2 - y*c2)
    
    #> calculating alpha derivatives (constant)
    gxx = -g*c2
    gxy = -g*s2
    gyy =  g*c2
    
    return gx, gy, gxx, gxy, gxy, gyy # arcsec, arcsec, [], [], [], []


#> EX: lens potential
def shear_lpot(x, y, prof):

    #> shear frame
    g, th, c2, s2 = shear_frame(prof)
    
    #> calculating lpot
    lpot = -g/2 * ((x*x - y*y)*c2 + 2*x*y*s2) / u.arc_rad**2
    
    return lpot # rad^2


""" #> SUBHALO PARAMS ================
================================== """

#> TNFW subhalos (pyHalo): cone diameter [arcsec], logmass, concentration (mdef) --> log_m_host, c_host (200c)
def subh_params(prof, df, ranges, mdef, cosmo):
    
    #> modules
    import cosmology
    import modules.error as error
    
    #>>># ADJUSTS PARAMS #<<<#
    
    #> declarations
    coa_arcsec = prof['cone_opening_angle_arcsec'] # cone diameter [arcsec]
    coa_ER     = prof['cone_opening_angle_ER']     # cone diameter [ER]
    
    #> lookup Einstein radius (only when drawing from priors)
    if df is not None: ER = df['ER'] # arcsec
    else:              ER = None
    
    #> neither set --> 3 ER
    if coa_arcsec is None and coa_ER is None:
        coa_ER = 3
        error.highlight('Neither cone_opening_angle_arcsec nor _angle_ER is set, setting cone_opening_angle_ER = 3')
    
    #> cone diameter: cone_opening_angle_arcsec if set, otherwise cone_opening_angle_ER * ER
    if coa_arcsec is None:
        if ER is None: 
            error.phrase('cone_opening_angle_ER needs the lookup ER (priors on), otherwise set cone_opening_angle_arcsec')
        prof['cone_opening_angle_arcsec'] = coa_ER * ER # arcsec
    
    #> host halo mass & concentration in 200c (for pyHalo)
    log_m_host, c_host = cosmology.change_mdef(prof['logmass'], 
                                               prof['concentration'], 
                                               ranges['zl'], 
                                               mdef_in=mdef, 
                                               mdef_out='200c', 
                                               cosmo=cosmo)
    prof['log_m_host'] = log_m_host # log10(solMass)
    prof['c_host']     = c_host     # []
    
    
    #>>># CALLS PYHALO #<<<#
    
    #> subhalos (tnfw arrays; pyHalo renders about (0, 0) --> shifted to the host's x0, y0)
    tnfw = call_pyHalo(prof, ranges, cosmo) # tnfw params of every subhalo
    tnfw['x0'] = tnfw['x0'] + prof['x0']    # arcsec
    tnfw['y0'] = tnfw['y0'] + prof['y0']    # arcsec
    
    #> dropping subhalos w/ negligible bound mass (m_bound < 10^log_mbound_min; None = keep all)
    if prof.get('log_mbound_min', None) is not None:
        keep = tnfw['m_bound'] >= 10**prof['log_mbound_min']
        for key in tnfw: tnfw[key] = tnfw[key][keep]
        
        
    #>>># MASS SHEET #<<<#
    
    #> mass sheet (removes the kept subhalos' bound mass from the cone)
    R_cone = 0.5 * prof['cone_opening_angle_arcsec'] / u.arc_rad * ranges['angDist'] # kpc
    k0     = -np.sum(tnfw['m_bound']) / (ranges['sigCrit'] * np.pi * R_cone**2)      # []
    
    #> adding to ranges (one entry each, vectorized over subhalos)
    ranges['tnfw'] = [tnfw]
    ranges['ms']   = [{'x0': prof['x0'], 'y0': prof['y0'], 'k0': k0}]
    
    return prof


#> calls pyHalo and converts output to tnfws & ms
def call_pyHalo(prof, ranges, cosmo):
    
    #> imports
    import cosmology
    from pyHalo.PresetModels.cdm import CDM
    
    #> cosmology (same as colossus_cosmology: H0, Om0 from cosmo; Ob0, sigma8, ns from planck18)
    ccosmo       = cosmology.colossus_cosmology(cosmo)
    kwargs_cosmo = {'H0':     ccosmo.H0,     # km/s/Mpc
                    'Om0':    ccosmo.Om0,
                    'Ob0':    ccosmo.Ob0,
                    'sigma8': ccosmo.sigma8,
                    'ns':     ccosmo.ns}
    
    #> loading presets
    subhalos = CDM(z_lens=ranges['zl'],                          # lens redshift
                   z_source=ranges['zs'],                        # source redshift
                   sigma_sub=prof['sigma_sub'],                  # amplitude of the SHMF at 10^8 solM [# of halos / kpc^2] (will triger automatic scaling from Gannon et al. 2025)
                   log_mlow=prof['log_mlow'],                    # log base 10 of the minimum halo mass to render
                   log_mhigh=prof['log_mhigh'],                  # log base 10 of the maximum halo mass to render
                   concentration_model_subhalos=prof['concentration_model_subhalos'], # lens plane subhalo concentration model (Gannon 2025 uses DIEMERJOYCE19)
                   truncation_model_subhalos=prof['truncation_model_subhalos'],       # lens plane truncation model (default is TRUNCATION_GALACTICUS_ZINFALL)
                   infall_redshift_model='HYBRID_INFALL',        # redshift infall model
                   subhalo_spatial_distribution=prof['subhalo_spatial_distribution'], # 'UNIFORM' (uniform in projection out to cone_opening_angle_arcsec / 2) or 'PROJECTED_NFW' (cored NFW w/ r_tidal)
                   shmf_log_slope=prof['shmf_log_slope'],        # slope of the SHMF
                   cone_opening_angle_arcsec=prof['cone_opening_angle_arcsec'], # diameter of the cone to generate subhalos in
                   log_m_host=prof['log_m_host'],                # log10(M) solMass of the host halo
                   r_tidal=prof['r_tidal'],                      # the core radius of the host halo in units of the host halo scale radius. Subhalos are distributed in 3D with a cored NFW profile with this core radius
                   LOS_normalization=0.0,                        # =0 to remove LOS subhalos
                   geometry_type='DOUBLE_CONE',                  # string that specifies the geometry of the rendering volume; options include DOUBLE_CONE, CONE, CYLINDER
                   kwargs_cosmo=kwargs_cosmo,                    # sets cosmology
                   host_scaling_factor=0.55,                     # k1 in F_b(M_h, z) !!! THIS IS THE UNEVOLVED !!!
                   redshift_scaling_factor=0.37,                 # k2 in F_b(M_h, z) !!! THIS IS THE UNEVOLVED !!!
                   c_host=prof['c_host'],                        # manually set host halo concentration
                   galaxy_model='GNFW',                          # the profile of massive line-of-sight galaxies; either SIS or GNFW
                   halo_mass_profile= 'TNFW')                    # sets the subhalo mass profile for field halos and subhalos

    return pyHalo_to_tnfw(subhalos)


#> tnfw profile (opus format) of every subhalo: arrays over subhalos
def pyHalo_to_tnfw(subhalos):
    
    #> subhalos only (main lens plane)
    subs = [h for h in subhalos.halos if h.is_subhalo]
    
    #> physical params (sets r_t + f_t before reading rho_s)
    phys  = [h.params_physical for h in subs]
    rho_s = np.array([p['rhos'] for p in phys])        # solMass/kpc^3 (x f_t)
    rs    = np.array([p['rs'] for p in phys])          # kpc
    rt    = np.array([p['r_trunc_kpc'] for p in phys]) # kpc
    
    #> collecting
    return {'x0':       np.array([h.x for h in subs]),            # arcsec (about the cone centre)
            'y0':       np.array([h.y for h in subs]),            # arcsec
            'rs':       rs,                                       # kpc
            'rt':       rt,                                       # kpc
            'm0':       4 * np.pi * rho_s * rs**3,                # solMass (M0 = 4 pi f_t rho_s r_s^3)
            'm_infall': np.array([h.mass for h in subs]),         # solMass (m200c at z_infall)
            'z_infall': np.array([h.z_infall for h in subs]),     # []
            'c200':     np.array([h.c for h in subs]),            # c200c at z_infall []
            'f_t':      np.array([h.rescale_norm for h in subs]), # []
            'm_bound':  np.array([h.bound_mass for h in subs])}   # solMass (inside c r_s)



""" #> TNFW ==========================
================================== """

#> TNFW param --> (M, 1, ...) (M = number of subhalos), so it broadcasts against the points
def tnfw_param(prof, key, default, x):
    return np.reshape(prof.get(key, default), (-1,) + (1,) * np.ndim(x))


#> TNFW subhalos in chunks of ~max_elem / (number of points) subhalos (cache-sized arrays)
#  few points (i.e., images): all subhalos at once; large grids: ~1 subhalo at a time
def tnfw_chunks(prof, x, max_elem=20000):
    n    = np.size(prof['x0'])                   # number of subhalos
    size = max(1, int(max_elem // np.size(x)))   # subhalos per chunk
    for i in range(0, n, size):
        chunk = {}
        for key in ['x0', 'y0', 'rs', 'rt', 'm0']: chunk[key] = np.atleast_1d(prof[key])[i:i+size]
        yield chunk


#> TNFW initialization (vectorized: params (M, 1, ...) x points --> (M, ...))
def tnfw_frame(x, y, prof, angDist):
    
    #> unpacking kwargs
    x0  = tnfw_param(prof, 'x0', 0.0, x)      # arcsec
    y0  = tnfw_param(prof, 'y0', 0.0, x)      # arcsec
    rt  = tnfw_param(prof, 'rt', 1.0, x)      # kpc
    rs  = tnfw_param(prof, 'rs', 1.0, x)      # kpc
    M0  = tnfw_param(prof, 'm0', 0.0, x)      # solM
    
    #> normalizing (kpc --> arcsec)
    theta_s = rs * u.arc_rad / angDist
    
    #> shifting points
    Xr = (x - x0) / theta_s                   # []
    Yr = (y - y0) / theta_s                   # []
    u_ = np.maximum(Xr**2 + Yr**2, 1e-12)     # []
    
    #> declarations
    tau = rt / rs
    ru  = np.sqrt(u_)
    
    return u_, ru, tau, rs, M0


#> function F(x) from 2008 Baltz (eq. A.5)
#  f(1) = 1; for x<1, F(x) > 0
def tnfw_F(x):
    
    #> declarations
    x  = np.asarray(x, dtype=float)
    lo = np.minimum(x, 1 - 1e-12)   # x < 1 branch
    hi = np.maximum(x, 1 + 1e-12)   # x > 1 branch
    
    #> both branches
    f = np.where(x < 1, np.arccosh(1/lo) / np.sqrt(1 - lo**2), # x < 1, F(x) > 0
                        np.arccos(1/hi)  / np.sqrt(hi**2 - 1)) # x > 1
    
    #> near x = 1: series (F(1) = 1)
    e = x - 1
    return np.where(np.abs(e) < 1e-3, 1 - (2/3)*e + (7/15)*e**2, f)

#> function L(x) from 2008 Baltz (eq. A.6)
def tnfw_L(x, tau):
    return np.log( x / (np.sqrt(tau**2 + x**2) + tau) )

#> arccos^2(1/x), continued to arccosh
def tnfw_acos2(x):
    lo = np.minimum(x, 1.0) # x < 1
    hi = np.maximum(x, 1.0) # x > 1
    return np.where(x < 1, -np.arccosh(1/lo)**2, np.arccos(1/hi)**2)


#> TNFW: mass projected (08 Baltz, Eq. A.11)
#  in A.11: u=x^2, ru=x
def tnfw_mproj(x, y, prof, angDist):
    
    #> tnfw frame
    u_, ru, tau, rs, M0 = tnfw_frame(x, y, prof, angDist)
    
    #> declarations
    pi     = np.pi
    tau2   = tau**2
    tau2m1 = tau2 - 1
    
    #> initializing mproj(x) (M, ...)
    mproj = np.zeros_like(u_, dtype=np.float64)
    
    #> calculating mproj
    mproj += (tau2 + 1 + 2*(u_-1)) * tnfw_F(ru) + (tau*pi)
    mproj += (tau2m1 * np.log(tau)) + np.sqrt(tau2 + u_)*(-pi + (tau2m1 * tnfw_L(ru, tau) / tau))
    mproj *= (M0 * tau2) / (tau2 + 1)**2
    
    return mproj, u_ # solMas, []


#> TNFW: Sigma(x) (08 Baltz, Eq. A.8)
#  in A.8: ru=x
def tnfw_sigma(x, y, prof, angDist):
    
    #> tnfw frame
    u_, ru, tau, rs, M0 = tnfw_frame(x, y, prof, angDist)
    
    #> declarations
    F        = tnfw_F(ru)
    L        = tnfw_L(ru, tau)
    pi       = np.pi
    tau2     = tau**2
    tau2p1   = tau2 + 1
    rtau2pu = np.sqrt(tau2 + u_)
    
    #> initializing sigma(x) (M, ...)
    sigma = np.zeros_like(u_, dtype=np.float64)
    
    #> (1 - F) / (u - 1), with its series near x = 1 (limit 1/3)
    e    = ru - 1
    near = np.abs(e) < 1e-3
    G    = np.where(near, 1/3 - 0.4*e + (13/35)*e**2, (1 - F) / np.where(near, 1.0, u_ - 1))
    
    #> calculating sigma
    sigma += tau2p1 * G + 2*F
    sigma += - (pi / rtau2pu) + (tau2 - 1) * L / (tau * rtau2pu)
    sigma *= (M0 * tau2) / (rs**2 * 2 * pi * tau2p1**2)
    
    return sigma, u_ # solMass/kpc^2, []
    

#> TNFW: deflection angles
def tnfw_alpha(x, y, prof, angDist, sigCrit):
    
    #> unpacking kwargs (M, 1, ...)
    x0 = tnfw_param(prof, 'x0', 0.0, x)  # arcsec
    y0 = tnfw_param(prof, 'y0', 0.0, x)  # arcsec
    rs = tnfw_param(prof, 'rs', 1.0, x)  # kpc

    #> getting projected mass
    mproj, u_ = tnfw_mproj(x, y, prof, angDist)    # solMas, []
    
    #> mean convergence (kappa bar)
    kbar = mproj / (np.pi * sigCrit * rs**2 * u_)  # []
    
    #>>># DEFLECT #<<<#
    
    #> calculating deflection angles!
    gx = kbar * (x - x0)      # arcsec
    gy = kbar * (y - y0)      # arcsec
    
    return gx.sum(axis=0), gy.sum(axis=0) # arcsec (summed over subhalos)


#> TNFW: deflection angles + jacobian
def tnfw_alpha_jac(x, y, prof, angDist, sigCrit):
    
    #> unpacking kwargs (M, 1, ...)
    x0 = tnfw_param(prof, 'x0', 0.0, x)  # arcsec
    y0 = tnfw_param(prof, 'y0', 0.0, x)  # arcsec
    rs = tnfw_param(prof, 'rs', 1.0, x)  # kpc
    
    #> getting projected mass
    mproj, u_ = tnfw_mproj(x, y, prof, angDist)    # solMas, []
    
    #> getting surface mass density
    sigma, u_ = tnfw_sigma(x, y, prof, angDist)    # solMas/kpc^2, []
    
    #> kappa
    kappa = sigma / sigCrit
    
    #> mean convergence inside each point
    kbar = mproj / (np.pi * sigCrit * rs**2 * u_)  # []
    
    #> gamma
    gamma = kbar - kappa
    
    #>>># DEFLECT + JACOBIAN #<<<#
    
    #> offsets from the subhalo centre
    dx = x - x0                                    # arcsec
    dy = y - y0                                    # arcsec
    r2 = np.maximum(dx*dx + dy*dy, 1e-30)          # arcsec^2
    
    #> calculating deflection angles!
    gx = kbar * dx          # arcsec
    gy = kbar * dy          # arcsec
    
    #> calculating jacobian!
    gxx = kbar - (2 * gamma * dx**2 / r2)
    gyy = kbar - (2 * gamma * dy**2 / r2)
    gxy =      - (2 * gamma * dx*dy / r2)
    
    #> summed over subhalos
    gx  = gx.sum(axis=0)  # arcsec
    gy  = gy.sum(axis=0)  # arcsec
    gxx = gxx.sum(axis=0) # []
    gxy = gxy.sum(axis=0) # []
    gyy = gyy.sum(axis=0) # []
    
    return gx, gy, gxx, gxy, gxy, gyy # arcsec, arcsec, [], [], [], []


#> TNFW: lens potential
def tnfw_lpot(x, y, prof, angDist, sigCrit):
    
    #> tnfw frame
    u_, ru, tau, rs, M0 = tnfw_frame(x, y, prof, angDist)
    
    #> declarations
    pi     = np.pi
    tau2   = tau**2
    ttau   = 2*tau
    tau2m1 = (tau2 - 1)
    lntau  = np.log(tau)
    rtau2u = np.sqrt(tau2 + u_)
    Lru    = tnfw_L(ru, tau)
    
    #> initializing lpot (M, ...)
    lpot = np.zeros_like(u_, dtype=np.float64)
    
    #> calculating lpot!
    lpot += (2*tau2*pi) * (tau - rtau2u + tau*np.log(tau + rtau2u))
    lpot += (2 * tau2m1 * tau * rtau2u * Lru) + (tau2 * tau2m1 * Lru**2)
    lpot += (4 * tau2 * (u_-1) * tnfw_F(ru)) + (tau2 * tau2m1 * tnfw_acos2(ru))
    lpot += (tau2 * np.log(u_)) * (tau2m1 * lntau - tau2 - 1)
    lpot -= tau2 * (tau2m1 * lntau * np.log(2*ttau) + 2*np.log(tau/2) - ttau*(tau-pi)*np.log(ttau))
    lpot *= M0 / ((tau2 + 1)**2 * 2 * pi * sigCrit * angDist**2) 
    
    return lpot.sum(axis=0) # rad^2 (summed over subhalos)



""" #> MASS SHEET ====================
================================== """

#> mass sheet initialization
def ms_frame(x, y, prof):
    
    #> unpacking kwargs
    x0 = prof.get('x0', 0.0)  # arcsec
    y0 = prof.get('y0', 0.0)  # arcsec
    k0 = prof.get('k0', 0.0)  # []
    
    return x0, y0, k0

#> mass sheet: deflection angles
def ms_alpha(x, y, prof):
    
    #> ms frame
    x0, y0, k0 = ms_frame(x, y, prof)
    
    #>>># DEFLECT #<<<#
    
    #> calculating deflection angles!
    gx = k0 * (x - x0)      # arcsec
    gy = k0 * (y - y0)      # arcsec
    
    return gx, gy # arcsec, arcsec

#> mass sheet: deflection angles + jacobian
def ms_alpha_jac(x, y, prof):
    
    #> ms frame
    x0, y0, k0 = ms_frame(x, y, prof)
    
    #>>># DEFLECT + JACOBIAN #<<<#
    
    #> calculating deflection angles!
    gx = k0 * (x - x0)      # arcsec
    gy = k0 * (y - y0)      # arcsec
    
    #> calculating jacobian
    gxx = k0
    gxy = 0
    gyy = k0
    
    return gx, gy, gxx, gxy, gxy, gyy # arcsec, arcsec, [], [], [], []

#> mass sheet: lens potential
def ms_lpot(x, y, prof):
        
    #> ms frame
    x0, y0, k0 = ms_frame(x, y, prof)
    
    #> declarations
    Xr = (x - x0)     # arcsec
    Yr = (y - y0)     # arcsec
    u_ = Xr**2 + Yr**2
    
    #>>># LPOT #<<<#
    lpot = (k0 / 2) * u_ / u.arc_rad**2
    
    return lpot # rad^2




""" #> COMPILED KERNELS (NUMBA) ======
================================== """

#> numba (optional: numpy versions are used without it)
try:
    from numba import njit
    NUMBA = True
except ImportError:
    NUMBA = False
    def njit(*a, **k): return (lambda f: f) if not (len(a) == 1 and callable(a[0])) else a[0]


#> cse group deflections, summed into ax, ay [arcsec]
@njit(cache=True, fastmath=True)
def cse_alpha_nb(x, y, x0, y0, q2, ct, st, S, q2S2, iden2, c1, c2x, c2y, ax, ay):
    omq2 = 1.0 - q2
    for p in range(x.size):
        dx, dy = x[p] - x0, y[p] - y0
        X, Y   = dx*ct + dy*st, -dx*st + dy*ct
        base, XX = q2*X*X + Y*Y, omq2*X*X
        s0 = 0.0; sx = 0.0; sy = 0.0
        for r in range(S.size):
            lowp = np.sqrt(q2S2[r] + base*iden2[r])
            t    = lowp + S[r]
            iu   = 1.0 / (t*t + XX*iden2[r])
            v    = iu / lowp
            s0  += c1[r]*iu
            sx  += c2x[r]*v
            sy  += c2y[r]*v
        gx, gy = X*(s0 + sx), Y*(s0 + sy)
        ax[p] += gx*ct - gy*st
        ay[p] += gx*st + gy*ct


#> cse group deflections + jacobian, summed into out (ax, ay, axx, axy, ayy)
@njit(cache=True, fastmath=True)
def cse_alpha_jac_nb(x, y, x0, y0, q2, ct, st, S, Si2, q2S, q2S2, Aq_S, iden, bn, bnden, ax, ay, axx, axy, ayy):
    c2, s2, cs = ct*ct, st*st, ct*st
    for p in range(x.size):
        dx, dy = x[p] - x0, y[p] - y0
        X, Y   = dx*ct + dy*st, -dx*st + dy*ct
        gx = 0.0; gy = 0.0; gxx = 0.0; gyy = 0.0; gxy = 0.0
        for r in range(S.size):
            Xr, Yr = X*iden[r], Y*iden[r]
            X2, Y2, XY = Xr*Xr, Yr*Yr, Xr*Yr
            lowp  = np.sqrt(q2*(Si2[r] + X2) + Y2)
            lowps = lowp + S[r]
            upp   = lowps*lowps + (1.0 - q2)*X2
            A     = Aq_S[r] / upp
            il    = 1.0 / lowp
            il2   = il*il
            axr   = Xr*(lowp + q2S[r])
            ayr   = Yr*lowps
            pil   = A*il
            B     = q2S[r]*il2*il
            C     = 2.0*il2/upp
            gx   += bnden[r]*pil*axr
            gy   += bnden[r]*pil*ayr
            gxx  += bn[r]*A*(1.0 + B*(q2S2[r] + Y2) - axr*axr*C)
            gyy  += bn[r]*A*(1.0 + B*(Si2[r] + X2) - ayr*ayr*C)
            gxy  -= bn[r]*A*(XY*B + axr*ayr*C)
        ax[p]  += gx*ct - gy*st
        ay[p]  += gx*st + gy*ct
        axx[p] += gxx*c2 - 2.0*gxy*cs + gyy*s2
        axy[p] += (gxx - gyy)*cs + gxy*(c2 - s2)
        ayy[p] += gxx*s2 + 2.0*gxy*cs + gyy*c2


#> multipole deflections (+ jacobian), summed into the outputs
@njit(cache=True, fastmath=True)
def mult_nb(x, y, x0, y0, ms, gams, ks, cths, sths, jac, ax, ay, axx, axy, ayy):
    for p in range(x.size):
        X, Y = x[p] - x0, y[p] - y0
        r2   = X*X + Y*Y
        if r2 == 0.0: continue
        r    = np.sqrt(r2)
        c1, s1 = X/r, Y/r
        for j in range(ms.size):
            m, gam, k = ms[j], gams[j], ks[j]
            if k == 0.0: continue
            cm = 1.0; sm = 0.0
            for _ in range(m):
                cm, sm = cm*c1 - sm*s1, sm*c1 + cm*s1
            cm_ = cm*cths[j] + sm*sths[j]
            sm_ = sm*cths[j] - cm*sths[j]
            R   = 1.0 if gam == 2.0 else r2**(0.5*gam - 1.0)
            F   = gam*X*cm_ + m*Y*sm_
            G   = gam*Y*cm_ - m*X*sm_
            ax[p] += k*R*F
            ay[p] += k*R*G
            if jac:
                R4, g_2 = R/r2, gam - 2.0
                axx[p] += k*R4*(g_2*X*F + gam*r2*cm_ + gam*m*X*Y*sm_ - m*m*Y*Y*cm_)
                axy[p] += k*R4*(g_2*Y*F + m*r2*sm_   - gam*m*X*X*sm_ + m*m*X*Y*cm_)
                ayy[p] += k*R4*(g_2*Y*G + gam*r2*cm_ - gam*m*X*Y*sm_ - m*m*X*X*cm_)


""" #> COMPILED GALAXY ===============
================================== """

#> per-galaxy constants: cse rows grouped by frame, multipoles grouped by centre, shears
def compile_lens(bprof):
    
    #> declarations
    angDist = bprof['angDist']   # kpc
    sigCrit = bprof['sigCrit']   # solMass/kpc^2
    lens    = {'cse': [], 'mult': [], 'ex': []}
    
    #>>># NFW + HERNQUIST #<<<#
    
    #> rows (A, S, denom, bnorm) of every profile, grouped by frame
    groups = {}
    for key, coeffs, norm_key in [('nfw', NFW_COEFFS, 'rho0'), ('hern', HERN_COEFFS, 'norm')]:
        for prof in bprof.get(key, []):
            q     = prof.get('axisrat', 1.0)
            r0    = prof.get('radius', 1.0)
            denom = (r0 / np.sqrt(q) / angDist) * u.arc_rad              # arcsec
            bnorm = r0*prof.get(norm_key, 0.0) / sigCrit                 # []
            frame = (prof.get('x0', 0.0), prof.get('y0', 0.0), q, prof.get('theta', 0.0))
            groups.setdefault(frame, []).append(np.column_stack((coeffs, np.full(len(coeffs), denom), np.full(len(coeffs), bnorm))))
    
    #> group constants
    for (x0, y0, q, th), rows in groups.items():
        A, S, den, bn = np.vstack(rows).T
        t = th*np.pi/180
        lens['cse'].append({'x0':    x0,
                            'y0':    y0,
                            'q2':    q*q,
                            'ct':    np.cos(t),
                            'st':    np.sin(t),
                            'S':     S[:,None],
                            'Si2':   (S*S)[:,None],
                            'q2S':   (q*q*S)[:,None],
                            'q2S2':  (q*q*S*S)[:,None],
                            'Aq_S':  (A*q/S)[:,None],
                            'iden':  (1/den)[:,None],
                            'iden2': (1/den**2)[:,None],
                            'c1':    bn*A*q/S,
                            'c2x':   bn*A*q**3,
                            'c2y':   bn*A*q,
                            'bn':    bn,
                            'bnden': bn*den})
    
    #>>># MULTIPOLES #<<<#
    mg = {}
    for prof in bprof.get('mult', []):
        if prof.get('norm', 0.0) == 0: continue
        m, gam = prof.get('m', 1), prof.get('slope', 2)
        if gam == m:
            import modules.error as error
            error.highlight(f'For multipoles, gamma != m: {gam}={m}')
            k = 0
        else: k = prof['norm'] / (gam**2 - m**2)
        t = prof.get('theta', 0.0)*np.pi/180
        mg.setdefault((prof.get('x0', 0.0), prof.get('y0', 0.0)), []).append((m, gam, k, np.cos(m*t), np.sin(m*t)))
    lens['mult'] = [(x0, y0, terms) for (x0, y0), terms in mg.items()]
    lens['mult_nb'] = [(x0, y0, np.array([t[0] for t in terms], dtype=np.int64), *[np.array([t[i] for t in terms], dtype=float) for i in range(1, 5)])
                       for x0, y0, terms in lens['mult']]
    for g in lens['cse']: g['nb'] = {k: (np.ascontiguousarray(np.ravel(v)) if isinstance(v, np.ndarray) else v) for k, v in g.items()}
    
    #>>># EX #<<<#
    for prof in bprof.get('ex', []):
        if prof.get('norm', 0.0) == 0: continue
        t = prof.get('theta', 0.0)*np.pi/180
        lens['ex'].append((prof['norm'], np.cos(2*t), np.sin(2*t)))
    
    return lens


#> rotated frame of a cse group (flattened) [arcsec]
def group_frame(x, y, g):
    dx, dy = np.ravel(x) - g['x0'], np.ravel(y) - g['y0']
    return dx*g['ct'] + dy*g['st'], -dx*g['st'] + dy*g['ct']


#> deflections of a cse group [arcsec] (all rows at once, sums as matrix products)
def cse_group_alpha(x, y, g):
    
    #> frame
    X, Y = group_frame(x, y, g)
    
    #> rows (in place)
    lowp  = (g['q2']*X*X + Y*Y)[None,:]*g['iden2']
    lowp += g['q2S2']
    np.sqrt(lowp, out=lowp)
    upp   = lowp + g['S']
    upp  *= upp
    upp  += ((1 - g['q2'])*X*X)[None,:]*g['iden2']
    iu    = np.reciprocal(upp, out=upp)
    v     = iu / lowp
    
    #> deflections
    s0 = g['c1'] @ iu
    gx = X*(s0 + g['c2x'] @ v)
    gy = Y*(s0 + g['c2y'] @ v)
    
    #> rotating back
    return gx*g['ct'] - gy*g['st'], gx*g['st'] + gy*g['ct']


#> deflections + jacobian of a cse group [arcsec, .] (oguri 2021 eqs 19-23, all rows at once)
def cse_group_alpha_jac(x, y, g):
    
    #> frame (units of each row's r0')
    X, Y = group_frame(x, y, g)
    Xr, Yr = X[None,:]*g['iden'], Y[None,:]*g['iden']
    X2, Y2, XY = Xr*Xr, Yr*Yr, Xr*Yr
    
    #> separating equations
    lowp  = np.sqrt(g['q2']*(g['Si2'] + X2) + Y2)
    lowps = lowp + g['S']
    upp   = lowps*lowps + (1 - g['q2'])*X2
    A     = g['Aq_S'] / upp
    il    = 1/lowp
    il2   = il*il
    ax    = Xr*(lowp + g['q2S'])
    ay    = Yr*lowps
    pil   = A*il
    B     = g['q2S']*il2*il
    C     = 2*il2/upp
    
    #> deflections + derivatives (row weights: bnorm r0', bnorm)
    gx  = g['bnden'] @ (pil*ax)
    gy  = g['bnden'] @ (pil*ay)
    gxx = g['bn'] @ (A*(1 + B*(g['q2S2'] + Y2) - ax*ax*C))
    gyy = g['bn'] @ (A*(1 + B*(g['Si2'] + X2) - ay*ay*C))
    gxy = g['bn'] @ (-A*(XY*B + ax*ay*C))
    
    #> rotating back
    ct, st = g['ct'], g['st']
    c2, s2, cs = ct*ct, st*st, ct*st
    return (gx*ct - gy*st, gx*st + gy*ct,
            gxx*c2 - 2*gxy*cs + gyy*s2, (gxx - gyy)*cs + gxy*(c2 - s2), gxx*s2 + 2*gxy*cs + gyy*c2)


#> deflections (+ jacobian) of multipoles sharing a centre (angles shared)
def mult_group(x, y, x0, y0, terms, jac=False):
    
    #> frame
    X, Y = np.ravel(x) - x0, np.ravel(y) - y0
    r2   = X*X + Y*Y
    pos  = r2 > 0
    r2s  = np.where(pos, r2, 1.0)
    r    = np.sqrt(r2s)
    c1   = np.where(pos, X/r, 1.0)
    s1   = np.where(pos, Y/r, 0.0)
    
    #> cos, sin of m phi
    cs = {1: (c1, s1)}
    cm, sm = c1, s1
    for m in range(2, max(t[0] for t in terms) + 1):
        cm, sm = cm*c1 - sm*s1, sm*c1 + cm*s1
        cs[m]  = (cm, sm)
    
    #> deflections only, gam = 2 (r^(gam-2) = 1): sums over multipoles first
    if not jac and all(t[1] == 2 for t in terms):
        C, Sx = np.zeros(X.shape), np.zeros(X.shape)
        for m, gam, k, cth, sth in terms:
            if k == 0: continue
            cmp, smp = cs[m]
            C  += (k*gam*cth)*cmp
            C  += (k*gam*sth)*smp
            Sx += (k*m*cth)*smp
            Sx -= (k*m*sth)*cmp
        return [X*C + Y*Sx, Y*C - X*Sx]
    
    #> each multipole
    out = [np.zeros(X.shape) for _ in range(5 if jac else 2)]
    for m, gam, k, cth, sth in terms:
        if k == 0: continue
        cmp, smp = cs[m]
        cm_ = cmp*cth + smp*sth                                  # cos m(phi - theta)
        sm_ = smp*cth - cmp*sth                                  # sin m(phi - theta)
        R   = pos.astype(float) if gam == 2 else np.where(pos, r2s**(0.5*gam - 1), 0.0)
        F   = gam*X*cm_ + m*Y*sm_
        G   = gam*Y*cm_ - m*X*sm_
        out[0] += k*R*F
        out[1] += k*R*G
        if jac:
            R4, g_2 = R/r2s, gam - 2
            out[2] += k*R4*(g_2*X*F + gam*r2*cm_ + gam*m*X*Y*sm_ - m*m*Y*Y*cm_)
            out[3] += k*R4*(g_2*Y*F + m*r2*sm_   - gam*m*X*X*sm_ + m*m*X*Y*cm_)
            out[4] += k*R4*(g_2*Y*G + gam*r2*cm_ - gam*m*X*Y*sm_ - m*m*X*X*cm_)
    return out


#> deflections [arcsec] w/ a compiled galaxy
def alpha_points_fast(x, y, bprof, lens=None, chunk=2048):
    
    #> galaxy
    if lens is None: lens = compile_lens(bprof)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ax, ay = np.zeros(x.size), np.zeros(x.size)
    
    #> compiled kernels
    xr, yr = np.ascontiguousarray(x.ravel()), np.ascontiguousarray(y.ravel())
    if NUMBA:
        for g in lens['cse']:
            n = g['nb']
            cse_alpha_nb(xr, yr, n['x0'], n['y0'], n['q2'], n['ct'], n['st'], n['S'], n['q2S2'], n['iden2'], n['c1'], n['c2x'], n['c2y'], ax, ay)
        for x0, y0, ms, gams, ks, cths, sths in lens['mult_nb']:
            mult_nb(xr, yr, x0, y0, ms, gams, ks, cths, sths, False, ax, ay, ax, ax, ax)
        for gam, c2, s2 in lens['ex']:
            ax += -gam*(xr*c2 + yr*s2); ay += -gam*(xr*s2 - yr*c2)
        return [ax.reshape(x.shape), ay.reshape(x.shape)]
    
    #> profiles (cse in cache-sized chunks)
    for g in lens['cse']:
        for i in range(0, x.size, chunk):
            gx, gy = cse_group_alpha(xr[i:i+chunk], yr[i:i+chunk], g); ax[i:i+chunk] += gx; ay[i:i+chunk] += gy
    for x0, y0, terms in lens['mult']:
        gx, gy = mult_group(x, y, x0, y0, terms); ax += gx; ay += gy
    xr, yr = x.ravel(), y.ravel()
    for gam, c2, s2 in lens['ex']:
        ax += -gam*(xr*c2 + yr*s2); ay += -gam*(xr*s2 - yr*c2)
    
    return [ax.reshape(x.shape), ay.reshape(x.shape)]


#> deflections + jacobian [arcsec, .] w/ a compiled galaxy
def alpha_jac_points_fast(x, y, bprof, lens=None):
    
    #> galaxy
    if lens is None: lens = compile_lens(bprof)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    out = [np.zeros(x.size) for _ in range(5)]
    
    #> compiled kernels
    if NUMBA:
        xr, yr = np.ascontiguousarray(x.ravel()), np.ascontiguousarray(y.ravel())
        for g in lens['cse']:
            n = g['nb']
            cse_alpha_jac_nb(xr, yr, n['x0'], n['y0'], n['q2'], n['ct'], n['st'], n['S'], n['Si2'], n['q2S'], n['q2S2'], n['Aq_S'], n['iden'], n['bn'], n['bnden'], *out)
        for x0, y0, ms, gams, ks, cths, sths in lens['mult_nb']:
            mult_nb(xr, yr, x0, y0, ms, gams, ks, cths, sths, True, *out)
        for gam, c2, s2 in lens['ex']:
            out[0] += -gam*(xr*c2 + yr*s2); out[1] += -gam*(xr*s2 - yr*c2)
            out[2] += -gam*c2; out[3] += -gam*s2; out[4] += gam*c2
        ax, ay, axx, axy, ayy = [o.reshape(x.shape) for o in out]
        return [ax, ay, axx, axy, axy, ayy]
    
    #> profiles
    for g in lens['cse']:
        for o, v in zip(out, cse_group_alpha_jac(x, y, g)): o += v
    for x0, y0, terms in lens['mult']:
        for o, v in zip(out, mult_group(x, y, x0, y0, terms, jac=True)): o += v
    xr, yr = x.ravel(), y.ravel()
    for gam, c2, s2 in lens['ex']:
        out[0] += -gam*(xr*c2 + yr*s2); out[1] += -gam*(xr*s2 - yr*c2)
        out[2] += -gam*c2; out[3] += -gam*s2; out[4] += gam*c2
    
    ax, ay, axx, axy, ayy = [o.reshape(x.shape) for o in out]
    return [ax, ay, axx, axy, axy, ayy]


""" #> GALAXY PROFILES ===============
================================== """

#> deflection angles [arcsec]
def alpha_points(x, y, bprof, lens=None):
    
    #> compiled galaxy (no subhalos / mass sheets)
    if not bprof.get('tnfw') and not bprof.get('ms'): return alpha_points_fast(x, y, bprof, lens)
    
    #> unpacking kwargs
    angDist = bprof['angDist'] # kpc
    sigCrit = bprof['sigCrit'] # solMass/kpc^2
    
    #> declarations (profile, coeffs, norm key)
    cse_profs = [('nfw',  NFW_COEFFS,  'rho0'),
                 ('hern', HERN_COEFFS, 'norm')]
    
    #> initializing deflection angles (ax, ay)
    #> format: ax, ay
    out = [np.zeros_like(x, dtype=np.float64) for _ in range(2)]
    
    #>>># NFW + HERNQUIST #<<<#
    for key, coeffs, norm_key in cse_profs:
        for prof in bprof.get(key, []): # both nfw and hern
            for o, v in zip(out, cse_alpha(x, y, prof, coeffs, norm_key, angDist, sigCrit)): o += v
    
    #>>># MULTIPOLES #<<<#
    for prof in bprof.get('mult', []):
        if prof.get('norm', 0.0) == 0: continue
        for o, v in zip(out, mult_alpha(x, y, prof)): o += v
    
    #>>># EX #<<<#
    for prof in bprof.get('ex', []):
        if prof.get('norm', 0.0) == 0: continue
        for o, v in zip(out, shear_alpha(x, y, prof)): o += v
        
    #>>># TNFW #<<<#
    for prof in bprof.get('tnfw', []):
        for chunk in tnfw_chunks(prof, x): # subhalos (vectorized in chunks)
            for o, v in zip(out, tnfw_alpha(x, y, chunk, angDist, sigCrit)): o += v
        
    #>>># MS #<<<#
    for prof in bprof.get('ms', []):
        if prof.get('k0', 0.0) == 0: continue
        for o, v in zip(out, ms_alpha(x, y, prof)): o += v
    
    return out # summed (ax, ay)


#> deflection angles + jacobian [arcsec, .]
def alpha_jac_points(x, y, bprof, lens=None):
    
    #> compiled galaxy (no subhalos / mass sheets)
    if not bprof.get('tnfw') and not bprof.get('ms'): return alpha_jac_points_fast(x, y, bprof, lens)
    
    #> unpacking kwargs
    angDist = bprof['angDist'] # kpc
    sigCrit = bprof['sigCrit'] # solMass/kpc^2
     
    #> declarations (profile, coeffs, norm key)
    cse_profs = [('nfw',  NFW_COEFFS,  'rho0'),
                 ('hern', HERN_COEFFS, 'norm')]  
    
    #> initializing deflection angles (ax, ay) and jacobian (axx, axy, ayx, ayy)
    #> format: ax, ay, axx, axy, ayx, ayy
    out = [np.zeros_like(x, dtype=np.float64) for _ in range(6)] 
    
    #>>># NFW + HERNQUIST #<<<#
    for key, coeffs, norm_key in cse_profs:
        for prof in bprof.get(key, []): # both nfw and hern
            for o, v in zip(out, cse_alpha_jac(x, y, prof, coeffs, norm_key, angDist, sigCrit)): o += v
    
    #>>># MULTIPOLES #<<<#
    for prof in bprof.get('mult', []):
        if prof.get('norm', 0.0) == 0: continue
        for o, v in zip(out, mult_alpha_jac(x, y, prof)): o += v
    
    #>>># EX #<<<#
    for prof in bprof.get('ex', []):
        if prof.get('norm', 0.0) == 0: continue
        for o, v in zip(out, shear_alpha_jac(x, y, prof)): o += v
        
    #>>># TNFW #<<<#
    for prof in bprof.get('tnfw', []):
        for chunk in tnfw_chunks(prof, x): # subhalos (vectorized in chunks)
            for o, v in zip(out, tnfw_alpha_jac(x, y, chunk, angDist, sigCrit)): o += v
        
    #>>># MS #<<<#
    for prof in bprof.get('ms', []):
        if prof.get('k0', 0.0) == 0: continue
        for o, v in zip(out, ms_alpha_jac(x, y, prof)): o += v
    
    return out # summed (ax, ay, axx, axy, ayx, ayy)


#> lens potential [rad^2]
def lpot_points(x, y, bprof):

    #> declarations
    angDist = bprof['angDist'] # kpc
    sigCrit = bprof['sigCrit'] # solMass/kpc^2
    
    #> declarations (profile, coeffs, norm key)
    cse_profs = [('nfw',  NFW_COEFFS,  'rho0'),
                 ('hern', HERN_COEFFS, 'norm')]  
    
    #> initlaize lpot
    lpot = np.zeros_like(x, dtype=np.float64)

    #>>># NFW + HERNQUIST #<<<#
    for key, coeffs, norm_key in cse_profs:
        for prof in bprof.get(key, []):
            lpot += cse_lpot(x, y, prof, coeffs, norm_key, angDist, sigCrit)

    #>>># MULTIPOLES #<<<#
    for prof in bprof.get('mult', []):
        if prof.get('norm', 0.0) == 0: continue
        lpot += mult_lpot(x, y, prof)

    #>>># EX #<<<#
    for prof in bprof.get('ex', []):
        if prof.get('norm', 0.0) == 0: continue
        lpot += shear_lpot(x, y, prof)
        
    #>>># TNFW #<<<#
    for prof in bprof.get('tnfw', []):
        for chunk in tnfw_chunks(prof, x): # subhalos (vectorized in chunks)
            lpot += tnfw_lpot(x, y, chunk, angDist, sigCrit)
        
    #>>># MS #<<<#
    for prof in bprof.get('ms', []):
        if prof.get('k0', 0.0) == 0: continue
        lpot += ms_lpot(x, y, prof)

    return lpot # rad^2



""" #> BATCHED GALAXIES ==============
================================== """

#> profiles of K galaxies repeated over their P points (bprofs: a bprof w/ (K,) arrays)
def batch_points(bprofs, P):
    
    #> declarations
    out = dict(bprofs)
    
    #> repeating each galaxy's params
    for key in ['nfw', 'hern', 'mult', 'ex']:
        out[key] = []
        for prof in bprofs.get(key, []):
            new = dict(prof)
            for k, v in prof.items():
                if np.ndim(v) == 1: new[k] = np.repeat(v, P)
            out[key].append(new)
    
    return out


#> sum of a profile function over K galaxies at their own points x, y (K, P)
def batch_sum(x, y, bprofs, cse_f, mult_f, ex_f):
    
    #> declarations
    K, P = x.shape
    bp   = batch_points(bprofs, P)
    xf   = x.ravel()
    yf   = y.ravel()
    out  = 0
    
    #> nfw + hernquist
    for key, coeffs, norm_key in [('nfw', NFW_COEFFS, 'rho0'), ('hern', HERN_COEFFS, 'norm')]:
        for prof in bp[key]:
            out = out + np.array(np.broadcast_arrays(*cse_f(xf, yf, prof, coeffs, norm_key, bp['angDist'], bp['sigCrit'])))
    
    #> multipoles
    for prof in bp['mult']:
        out = out + np.array(np.broadcast_arrays(*mult_f(xf, yf, prof)))
    
    #> ex
    for prof in bp['ex']:
        out = out + np.array(np.broadcast_arrays(*ex_f(xf, yf, prof)))
    
    return out.reshape(-1, K, P)


#> deflection angles of K galaxies [arcsec]
def alpha_batch(x, y, bprofs):
    return tuple(batch_sum(x, y, bprofs, cse_alpha, mult_alpha, shear_alpha))


#> deflection angles + jacobians of K galaxies [arcsec, .]
def alpha_jac_batch(x, y, bprofs):
    return tuple(batch_sum(x, y, bprofs, cse_alpha_jac, mult_alpha_jac, shear_alpha_jac))


#> lensing potentials of K galaxies [rad^2]
def lpot_batch(x, y, bprofs):
    return batch_sum(x, y, bprofs, lambda *a: (cse_lpot(*a),), lambda *a: (mult_lpot(*a),), lambda *a: (shear_lpot(*a),))[0]


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    import os
    print('> '+os.path.basename(__file__))    
    
    

    # end
# thank