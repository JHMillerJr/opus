#> name: profiles.py
#> author: John Miller Jr
#> descrp: analytic lens profiles for opus (CSE NFW/hernquist, multipoles, external shear, tnfw subhalos, mass sheets):
#>         deflections, jacobians, lens potentials of compiled galaxies (numba kernels; numpy versions without numba)
#>         per-profile version: research/archive/opus/profiles_per.py

""" #> IMPORTS =======================
================================== """

#> standard imports
import numpy as np

#> modules
from modules.units import u; u=u()
import modules.error as error

#> numba (numpy versions are used without it)
try:
    from numba import njit
    NUMBA = True
except ImportError:
    NUMBA = False
    error.highlight('numba is not installed: profiles.py defaulting to slower numpy')
    def njit(*args, **kwargs): return lambda f: f # no compiling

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

#> cse profiles: key, coefficients, normalization key
CSE_PROFS = [('nfw',  NFW_COEFFS,  'rho0'),
             ('hern', HERN_COEFFS, 'norm')]


""" #> COMPILED CONSTANTS ============
================================== """

#> constants of each kernel (in order)
CSE_ALPHA = ['x0', 'y0', 'q2', 'ct', 'st', 'S', 'q2S2', 'iden2', 'c1', 'c2x', 'c2y']
CSE_JAC   = ['x0', 'y0', 'q2', 'ct', 'st', 'S', 'Si2', 'q2S', 'q2S2', 'Aq_S', 'iden', 'bn', 'bnden']
CSE_LPOT  = ['x0', 'y0', 'q2', 'ct', 'st', 'S', 'q2S2', 'iden2', 'clp', 'lp0']
MULT_KEYS = ['x0', 'y0', 'm', 'gam', 'k', 'cth', 'sth']
TNFW_KEYS = ['x0', 'y0', 'its2', 'tau', 'tau2', 'lntau', 'ck']
TNFW_LPOT = ['x0', 'y0', 'its2', 'tau', 'tau2', 'lntau', 'clp', 'clp0']

#> points per numpy cse chunk (cache-sized arrays)
CHUNK = 2048

#> arcsec per radian (numba kernels)
ARC_RAD = u.arc_rad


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

#> CSE: group frame (shifted + rotated points) [arcsec]
def cse_frame(x, y, x0, y0, ct, st):
    
    #> shifting points
    dx = x - x0
    dy = y - y0
    
    #> rotating points
    X =  dx*ct + dy*st
    Y = -dx*st + dy*ct
    
    return X, Y # arcsec, arcsec


#> CSE deflection angles of a group, summed into out (Oguri 2021 eqs 17-20; all rows at once, points in chunks)
def cse_alpha(x, y, x0, y0, q2, ct, st, S, q2S2, iden2, c1, c2x, c2y, out):
    
    #> iterating through points
    for i in range(0, x.size, CHUNK):
        
        #> group frame
        X, Y = cse_frame(x[i:i+CHUNK], y[i:i+CHUNK], x0, y0, ct, st)
        
        #> separating equations (each row in units of its r0')
        lowp = np.sqrt(q2S2[:,None] + (q2*X*X + Y*Y)*iden2[:,None])     # eq 18
        upp  = (lowp + S[:,None])**2 + (1 - q2)*X*X*iden2[:,None]       # eq 17
        iu   = 1/upp
        
        #>>># DEFLECT #<<<#
        
        #> calculating deflection angles! (row weights c1, c2x, c2y)
        s0 = c1 @ iu
        gx = X*(s0 + c2x @ (iu/lowp))  # eq 19
        gy = Y*(s0 + c2y @ (iu/lowp))  # eq 20
        
        #> rotating back
        out[0,i:i+CHUNK] += gx*ct - gy*st # arcsec
        out[1,i:i+CHUNK] += gx*st + gy*ct # arcsec


#> CSE deflection angles of a group, summed into out (numba)
@njit(cache=True, fastmath=True)
def cse_alpha_nb(x, y, x0, y0, q2, ct, st, S, q2S2, iden2, c1, c2x, c2y, out):
    
    #> declarations
    omq2 = 1.0 - q2
    
    #> iterating through points
    for p in range(x.size):
        
        #> group frame
        dx, dy = x[p] - x0, y[p] - y0
        X, Y   = dx*ct + dy*st, -dx*st + dy*ct
        base   = q2*X*X + Y*Y
        XX     = omq2*X*X
        
        #> summing rows
        s0 = 0.0
        sx = 0.0
        sy = 0.0
        for r in range(S.size):
            lowp = np.sqrt(q2S2[r] + base*iden2[r])  # eq 18
            t    = lowp + S[r]
            iu   = 1.0 / (t*t + XX*iden2[r])         # 1/eq 17
            v    = iu / lowp
            s0  += c1[r]*iu
            sx  += c2x[r]*v
            sy  += c2y[r]*v
        
        #> calculating deflection angles!
        gx = X*(s0 + sx)  # eq 19
        gy = Y*(s0 + sy)  # eq 20
        
        #> rotating back
        out[0,p] += gx*ct - gy*st # arcsec
        out[1,p] += gx*st + gy*ct # arcsec


#> CSE deflection angles + jacobian of a group, summed into out (Oguri 2021 eqs 17-23; all rows at once)
def cse_alpha_jac(x, y, x0, y0, q2, ct, st, S, Si2, q2S, q2S2, Aq_S, iden, bn, bnden, out):
    
    #> group frame (each row in units of its r0')
    X, Y   = cse_frame(x, y, x0, y0, ct, st)
    Xr, Yr = X*iden[:,None], Y*iden[:,None]
    X2     = Xr*Xr
    Y2     = Yr*Yr
    XY     = Xr*Yr
    
    #> row constants
    S, Si2, q2S, q2S2, Aq_S = S[:,None], Si2[:,None], q2S[:,None], q2S2[:,None], Aq_S[:,None]
    
    #>>># DEFLECT + JACOBIAN #<<<#
    
    #> separating equations
    lowp  = np.sqrt(q2*(Si2 + X2) + Y2)  # eq 18
    lowps = lowp + S                    # psi + s
    upp   = lowps*lowps + (1 - q2)*X2   # eq 17
    A     = Aq_S / upp                  # Ai q/(s Psi)
    il    = 1/lowp                      # 1/psi
    il2   = il*il                       # 1/psi^2
    
    #> numerators
    ax = Xr*(lowp + q2S)                # X (psi + q^2 s)
    ay = Yr*lowps                       # Y (psi + s)
    
    #> shared jacobian terms
    B = q2S*il2*il                      # q^2 s/psi^3
    C = 2*il2/upp                       # 2/(psi^2 Psi)
    
    #> calculating deflection angles + alpha derivatives! (row weights bnorm r0', bnorm)
    gx  = bnden @ (A*il*ax)                          # eq 19
    gy  = bnden @ (A*il*ay)                          # eq 20
    gxx = bn @ ( A*(1 + B*(q2S2 + Y2) - ax*ax*C))    # eq 21
    gyy = bn @ ( A*(1 + B*(Si2 + X2)  - ay*ay*C))    # eq 22
    gxy = bn @ (-A*(XY*B + ax*ay*C))                 # eq 23
    
    #> rotating back
    c2, s2, cs = ct*ct, st*st, ct*st
    out[0] += gx*ct - gy*st                   # arcsec
    out[1] += gx*st + gy*ct                   # arcsec
    out[2] += gxx*c2 - 2*gxy*cs + gyy*s2
    out[3] += (gxx - gyy)*cs + gxy*(c2 - s2)
    out[4] += gxx*s2 + 2*gxy*cs + gyy*c2


#> CSE deflection angles + jacobian of a group, summed into out (numba)
@njit(cache=True, fastmath=True)
def cse_alpha_jac_nb(x, y, x0, y0, q2, ct, st, S, Si2, q2S, q2S2, Aq_S, iden, bn, bnden, out):
    
    #> declarations
    c2 = ct*ct
    s2 = st*st
    cs = ct*st
    
    #> iterating through points
    for p in range(x.size):
        
        #> group frame
        dx, dy = x[p] - x0, y[p] - y0
        X, Y   = dx*ct + dy*st, -dx*st + dy*ct
        
        #> summing rows
        gx  = 0.0
        gy  = 0.0
        gxx = 0.0
        gyy = 0.0
        gxy = 0.0
        for r in range(S.size):
            
            #> row frame (units of its r0')
            Xr, Yr     = X*iden[r], Y*iden[r]
            X2, Y2, XY = Xr*Xr, Yr*Yr, Xr*Yr
            
            #> separating equations
            lowp  = np.sqrt(q2*(Si2[r] + X2) + Y2)  # eq 18
            lowps = lowp + S[r]                    # psi + s
            upp   = lowps*lowps + (1.0 - q2)*X2    # eq 17
            A     = Aq_S[r] / upp                  # Ai q/(s Psi)
            il    = 1.0 / lowp                     # 1/psi
            il2   = il*il                          # 1/psi^2
            
            #> numerators
            axr = Xr*(lowp + q2S[r])               # X (psi + q^2 s)
            ayr = Yr*lowps                         # Y (psi + s)
            
            #> shared jacobian terms
            B = q2S[r]*il2*il                      # q^2 s/psi^3
            C = 2.0*il2/upp                        # 2/(psi^2 Psi)
            
            #> calculating deflection angles + alpha derivatives!
            gx  += bnden[r]*A*il*axr                                # eq 19
            gy  += bnden[r]*A*il*ayr                                # eq 20
            gxx += bn[r]*A*(1.0 + B*(q2S2[r] + Y2) - axr*axr*C)     # eq 21
            gyy += bn[r]*A*(1.0 + B*(Si2[r] + X2)  - ayr*ayr*C)     # eq 22
            gxy -= bn[r]*A*(XY*B + axr*ayr*C)                       # eq 23
        
        #> rotating back
        out[0,p] += gx*ct - gy*st                   # arcsec
        out[1,p] += gx*st + gy*ct                   # arcsec
        out[2,p] += gxx*c2 - 2.0*gxy*cs + gyy*s2
        out[3,p] += (gxx - gyy)*cs + gxy*(c2 - s2)
        out[4,p] += gxx*s2 + 2.0*gxy*cs + gyy*c2


#> CSE lens potential of a group, summed into out (Oguri 2021; all rows at once)
def cse_lpot(x, y, x0, y0, q2, ct, st, S, q2S2, iden2, clp, lp0, out):
    
    #> group frame
    X, Y = cse_frame(x, y, x0, y0, ct, st)
    
    #> separating equations (each row in units of its r0')
    lowp = np.sqrt(q2S2[:,None] + (q2*X*X + Y*Y)*iden2[:,None])     # eq 18
    upp  = (lowp + S[:,None])**2 + (1 - q2)*X*X*iden2[:,None]       # eq 17
    
    #> calculating lpot! (row weights clp, constant lp0)
    out += 0.5*(clp @ np.log(upp)) - lp0 # rad^2


#> CSE lens potential of a group, summed into out (numba)
@njit(cache=True, fastmath=True)
def cse_lpot_nb(x, y, x0, y0, q2, ct, st, S, q2S2, iden2, clp, lp0, out):
    
    #> declarations
    omq2 = 1.0 - q2
    
    #> iterating through points
    for p in range(x.size):
        
        #> group frame
        dx, dy = x[p] - x0, y[p] - y0
        X, Y   = dx*ct + dy*st, -dx*st + dy*ct
        base   = q2*X*X + Y*Y
        XX     = omq2*X*X
        
        #> summing rows
        s = 0.0
        for r in range(S.size):
            lowp = np.sqrt(q2S2[r] + base*iden2[r])  # eq 18
            t    = lowp + S[r]
            s   += clp[r]*np.log(t*t + XX*iden2[r])  # eq 17
        
        #> calculating lpot!
        out[p] += 0.5*s - lp0 # rad^2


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
    
    #> no einstein radius
    no_ER = df is None or not np.all(np.isfinite(df['ER']))
    if no_ER and prof.get('slope', 2) != 2: 
        error.phrase('oh25 conversion with slope != 2 needs the lookup ER (priors on)')
    
    #> declarations
    th_E  = 1.0 if no_ER else df['ER']                        # arcsec
    q     = host['axisrat'] if host is not None else 1.0
    
    #> converting
    prof |= oh25(prof, 'from', theta_E=th_E, axisrat=q, theta_host=th_st)
    
    return prof


""" #> MULTIPOLES ====================
================================== """

#> MULT: group frame (offsets, r^2, cos + sin of m phi for every m from angle addition) [arcsec]
def mult_frame(x, y, x0, y0, m):
    
    #> shifting points
    X  = x - x0         # arcsec
    Y  = y - y0         # arcsec
    r2 = X*X + Y*Y      # arcsec^2
    
    #> cos phi, sin phi (avoids r=0)
    pos = r2 > 0
    r   = np.sqrt(np.where(pos, r2, 1.0))
    c1  = np.where(pos, X/r, 1.0)
    s1  = np.where(pos, Y/r, 0.0)
    
    #> cos m phi, sin m phi
    cs = {1: (c1, s1)}
    for n in range(2, int(m.max()) + 1):
        cn, sn = cs[n-1]
        cs[n]  = (cn*c1 - sn*s1, sn*c1 + cn*s1)
    
    return X, Y, r2, pos, cs


#> MULT deflection angles (+ jacobian if out has 5 rows) of a group, summed into out
def mult_alpha(x, y, x0, y0, m, gam, k, cth, sth, out):
    
    #> group frame
    X, Y, r2, pos, cs = mult_frame(x, y, x0, y0, m)
    r2s = np.where(pos, r2, 1.0)                                # arcsec^2
    
    #> each multipole
    for mj, gj, kj, cj, sj in zip(m, gam, k, cth, sth):
        if kj == 0: continue
        
        #> angular terms
        cm, sm = cs[mj]
        cm_ = cm*cj + sm*sj                                     # cos m(phi - theta)
        sm_ = sm*cj - cm*sj                                     # sin m(phi - theta)
        R   = np.where(pos, r2s**(0.5*gj - 1), 0.0)             # r^(gam-2)
        
        #>>># DEFLECT #<<<#
        
        #> numerators
        F = gj*X*cm_ + mj*Y*sm_                                 # gam X cos + m Y sin
        G = gj*Y*cm_ - mj*X*sm_                                 # gam Y cos - m X sin
        
        #> calculating deflection angles!
        out[0] += kj*R*F                                        # arcsec
        out[1] += kj*R*G                                        # arcsec
        if len(out) == 2: continue
        
        #>>># JACOBIAN #<<<#
        
        #> calculating derivatives
        R4 = R / r2s                                            # r^(gam-4)
        out[2] += kj*R4*((gj - 2)*X*F + gj*r2*cm_ + gj*mj*X*Y*sm_ - mj*mj*Y*Y*cm_)
        out[3] += kj*R4*((gj - 2)*Y*F + mj*r2*sm_ - gj*mj*X*X*sm_ + mj*mj*X*Y*cm_)
        out[4] += kj*R4*((gj - 2)*Y*G + gj*r2*cm_ - gj*mj*X*Y*sm_ - mj*mj*X*X*cm_)


#> MULT deflection angles (+ jacobian if out has 5 rows) of a group, summed into out (numba)
@njit(cache=True, fastmath=True)
def mult_alpha_nb(x, y, x0, y0, m, gam, k, cth, sth, out):
    
    #> where jac is wanted
    jac = out.shape[0] > 2
    
    #> iterating through points
    for p in range(x.size):
        
        #> group frame (avoids r=0)
        X, Y = x[p] - x0, y[p] - y0
        r2   = X*X + Y*Y
        if r2 == 0.0: continue
        r      = np.sqrt(r2)
        c1, s1 = X/r, Y/r
        
        #> each multipole
        for j in range(m.size):
            if k[j] == 0.0: continue
            
            #> angular terms (angle addition)
            cm = 1.0
            sm = 0.0
            for _ in range(m[j]):
                cm, sm = cm*c1 - sm*s1, sm*c1 + cm*s1
            cm_ = cm*cth[j] + sm*sth[j]                         # cos m(phi - theta)
            sm_ = sm*cth[j] - cm*sth[j]                         # sin m(phi - theta)
            R   = 1.0                                           # r^(gam-2)
            if gam[j] != 2.0: R = r2**(0.5*gam[j] - 1.0)
            
            #> numerators
            F = gam[j]*X*cm_ + m[j]*Y*sm_                       # gam X cos + m Y sin
            G = gam[j]*Y*cm_ - m[j]*X*sm_                       # gam Y cos - m X sin
            
            #> calculating deflection angles!
            out[0,p] += k[j]*R*F                                # arcsec
            out[1,p] += k[j]*R*G                                # arcsec
            if not jac: continue
            
            #> calculating derivatives
            R4, g, mj = R/r2, gam[j], m[j]                      # r^(gam-4)
            out[2,p] += k[j]*R4*((g - 2.0)*X*F + g*r2*cm_ + g*mj*X*Y*sm_ - mj*mj*Y*Y*cm_)
            out[3,p] += k[j]*R4*((g - 2.0)*Y*F + mj*r2*sm_ - g*mj*X*X*sm_ + mj*mj*X*Y*cm_)
            out[4,p] += k[j]*R4*((g - 2.0)*Y*G + g*r2*cm_ - g*mj*X*Y*sm_ - mj*mj*X*X*cm_)


#> MULT lens potential of a group, summed into out
def mult_lpot(x, y, x0, y0, m, gam, k, cth, sth, out):
    
    #> group frame
    X, Y, r2, pos, cs = mult_frame(x, y, x0, y0, m)
    
    #> calculating lpot!
    for mj, gj, kj, cj, sj in zip(m, gam, k, cth, sth):
        cm, sm = cs[mj]
        out   += kj * r2**(0.5*gj) * (cm*cj + sm*sj) / u.arc_rad**2 # rad^2


#> MULT lens potential of a group, summed into out (numba)
@njit(cache=True, fastmath=True)
def mult_lpot_nb(x, y, x0, y0, m, gam, k, cth, sth, out):
    
    #> declarations
    arc2 = ARC_RAD**2
    
    #> iterating through points
    for p in range(x.size):
        
        #> group frame (r=0 adds 0)
        X, Y = x[p] - x0, y[p] - y0
        r2   = X*X + Y*Y
        if r2 == 0.0: continue
        r      = np.sqrt(r2)
        c1, s1 = X/r, Y/r
        
        #> each multipole
        for j in range(m.size):
            
            #> angular terms (angle addition)
            cm = 1.0
            sm = 0.0
            for _ in range(m[j]):
                cm = cm*c1 - sm*s1
                sm = sm*c1 + cm*s1
            
            #> calculating lpot!
            out[p] += k[j] * r2**(0.5*gam[j]) * (cm*cth[j] + sm*sth[j]) / arc2 # rad^2



""" #> EXTERNAL SHEAR ================
================================== """

#> EX deflection angles (+ jacobian if out has 5 rows), summed into out
def shear_alpha(x, y, g, c2, s2, out):
    
    #>>># DEFLECT #<<<#
    
    #> calculating deflection angles!
    out[0] += -g*(x*c2 + y*s2) # arcsec
    out[1] += -g*(x*s2 - y*c2) # arcsec
    if len(out) == 2: return
    
    #>>># JACOBIAN #<<<#
    
    #> calculating alpha derivatives (constant)
    out[2] += -g*c2
    out[3] += -g*s2
    out[4] +=  g*c2


#> EX lens potential, summed into out
def shear_lpot(x, y, g, c2, s2, out):
    out += -g/2 * ((x*x - y*y)*c2 + 2*x*y*s2) / u.arc_rad**2 # rad^2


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
        if ER is None or not np.isfinite(ER): 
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
                   two_halo_contribution=False,                  # no two-halo term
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


#> function F(x) from 2008 Baltz (eq. A.5) (numba, one point)
@njit(cache=True, fastmath=True)
def tnfw_F_nb(x):
    
    #> near x = 1: series (F(1) = 1)
    e = x - 1.0
    if abs(e) < 1e-3: return 1.0 - (2.0/3.0)*e + (7.0/15.0)*e*e
    
    #> both branches
    if x < 1.0: return np.arccosh(1.0/x) / np.sqrt(1.0 - x*x) # x < 1, F(x) > 0
    return np.arccos(1.0/x) / np.sqrt(x*x - 1.0)               # x > 1


#> arccos^2(1/x), continued to arccosh (numba, one point)
@njit(cache=True, fastmath=True)
def tnfw_acos2_nb(x):
    if x < 1.0: return -np.arccosh(1.0/x)**2 # x < 1
    return np.arccos(1.0/x)**2                # x > 1


#> TNFW subhalos in chunks of ~max_elem / (number of points) subhalos (cache-sized arrays)
def tnfw_chunks(nsub, npts, max_elem=20000):
    size = max(1, int(max_elem // npts))  # subhalos per chunk
    for i in range(0, nsub, size): yield slice(i, i + size)


#> TNFW: subhalo frame of a chunk (offsets [arcsec], u = (r/r_s)^2, r/r_s) (subhalos, points)
def tnfw_frame(x, y, x0, y0, its2):
    
    #> shifting points
    dx = x[None] - x0[:,None]                                # arcsec
    dy = y[None] - y0[:,None]                                # arcsec
    
    #> normalizing (arcsec --> r_s)
    u_ = np.maximum((dx*dx + dy*dy)*its2[:,None], 1e-12)     # []
    
    return dx, dy, u_, np.sqrt(u_)


#> TNFW deflection angles (+ jacobian if out has 5 rows), summed into out (08 Baltz; subhalos in chunks)
def tnfw_alpha(x, y, x0, y0, its2, tau, tau2, lntau, ck, out):
    for s in tnfw_chunks(x0.size, x.size):
        
        #> subhalo frame
        dx, dy, u_, ru = tnfw_frame(x, y, x0[s], y0[s], its2[s])
        
        #> subhalo constants
        t, t2, lt, c = tau[s,None], tau2[s,None], lntau[s,None], ck[s,None]
        
        #> declarations
        F  = tnfw_F(ru)
        L  = tnfw_L(ru, t)
        rt = np.sqrt(t2 + u_)
        
        #>>># DEFLECT #<<<#
        
        #> mean convergence inside each point (projected mass, eq A.11)
        kb = c*((t2 + 1 + 2*(u_ - 1))*F + t*np.pi + (t2 - 1)*lt + rt*(-np.pi + (t2 - 1)*L/t)) / u_
        
        #> calculating deflection angles! (summed over subhalos)
        out[0] += (kb*dx).sum(axis=0) # arcsec
        out[1] += (kb*dy).sum(axis=0) # arcsec
        if len(out) == 2: continue
        
        #>>># JACOBIAN #<<<#
        
        #> (1 - F) / (u - 1), with its series near x = 1 (limit 1/3)
        e    = ru - 1
        near = np.abs(e) < 1e-3
        G    = np.where(near, 1/3 - 0.4*e + (13/35)*e**2, (1 - F) / np.where(near, 1.0, u_ - 1))
        
        #> convergence (surface mass density, eq A.8), shear
        ka = 0.5*c*((t2 + 1)*G + 2*F - np.pi/rt + (t2 - 1)*L/(t*rt))
        g2 = 2*(kb - ka) / np.maximum(dx*dx + dy*dy, 1e-30)   # 2 gamma / r^2 [1/arcsec^2]
        
        #> calculating jacobian! (summed over subhalos)
        out[2] += (kb - g2*dx*dx).sum(axis=0)
        out[3] -= (g2*dx*dy).sum(axis=0)
        out[4] += (kb - g2*dy*dy).sum(axis=0)


#> TNFW deflection angles (+ jacobian if out has 5 rows), summed into out (numba)
@njit(cache=True, fastmath=True)
def tnfw_alpha_nb(x, y, x0, y0, its2, tau, tau2, lntau, ck, out):
    jac = out.shape[0] > 2
    for p in range(x.size):
        for j in range(x0.size):
            
            #> subhalo frame
            dx, dy = x[p] - x0[j], y[p] - y0[j]
            r2     = dx*dx + dy*dy                         # arcsec^2
            u_     = max(r2*its2[j], 1e-12)                # (r/r_s)^2
            ru     = np.sqrt(u_)                           # r/r_s
            
            #> declarations
            t, t2 = tau[j], tau2[j]
            rt    = np.sqrt(t2 + u_)
            F     = tnfw_F_nb(ru)
            L     = np.log(ru / (rt + t))
            
            #> mean convergence inside each point (projected mass, eq A.11)
            kb = ck[j]*((t2 + 1.0 + 2.0*(u_ - 1.0))*F + t*np.pi + (t2 - 1.0)*lntau[j] + rt*(-np.pi + (t2 - 1.0)*L/t)) / u_
            
            #> calculating deflection angles!
            out[0,p] += kb*dx                              # arcsec
            out[1,p] += kb*dy                              # arcsec
            if not jac: continue
            
            #> (1 - F) / (u - 1), with its series near x = 1 (limit 1/3)
            e = ru - 1.0
            if abs(e) < 1e-3: G = 1.0/3.0 - 0.4*e + (13.0/35.0)*e*e
            else:             G = (1.0 - F) / (u_ - 1.0)
            
            #> convergence (surface mass density, eq A.8), shear
            ka = 0.5*ck[j]*((t2 + 1.0)*G + 2.0*F - np.pi/rt + (t2 - 1.0)*L/(t*rt))
            g2 = 2.0*(kb - ka) / max(r2, 1e-30)            # 2 gamma / r^2 [1/arcsec^2]
            
            #> calculating jacobian!
            out[2,p] += kb - g2*dx*dx
            out[3,p] -= g2*dx*dy
            out[4,p] += kb - g2*dy*dy


#> TNFW lens potential, summed into out (08 Baltz; subhalos in chunks)
def tnfw_lpot(x, y, x0, y0, its2, tau, tau2, lntau, clp, clp0, out):
    for s in tnfw_chunks(x0.size, x.size):
        
        #> subhalo frame
        dx, dy, u_, ru = tnfw_frame(x, y, x0[s], y0[s], its2[s])
        
        #> subhalo constants
        t, t2, lt = tau[s,None], tau2[s,None], lntau[s,None]
        
        #> declarations
        tm1 = t2 - 1
        rt  = np.sqrt(t2 + u_)
        L   = tnfw_L(ru, t)
        
        #> calculating lpot! (summed over subhalos)
        v  = 2*t2*np.pi*(t - rt + t*np.log(t + rt)) + 2*tm1*t*rt*L + t2*tm1*L**2
        v += 4*t2*(u_ - 1)*tnfw_F(ru) + t2*tm1*tnfw_acos2(ru)
        v += t2*np.log(u_)*(tm1*lt - t2 - 1) - clp0[s,None]
        out += (clp[s,None]*v).sum(axis=0) # rad^2


#> TNFW lens potential, summed into out (numba)
@njit(cache=True, fastmath=True)
def tnfw_lpot_nb(x, y, x0, y0, its2, tau, tau2, lntau, clp, clp0, out):
    for p in range(x.size):
        for j in range(x0.size):
            
            #> subhalo frame
            dx, dy = x[p] - x0[j], y[p] - y0[j]
            u_     = max((dx*dx + dy*dy)*its2[j], 1e-12)   # (r/r_s)^2
            ru     = np.sqrt(u_)                           # r/r_s
            
            #> declarations
            t, t2 = tau[j], tau2[j]
            tm1   = t2 - 1.0
            rt    = np.sqrt(t2 + u_)
            L     = np.log(ru / (rt + t))
            
            #> calculating lpot!
            v  = 2.0*t2*np.pi*(t - rt + t*np.log(t + rt)) + 2.0*tm1*t*rt*L + t2*tm1*L*L
            v += 4.0*t2*(u_ - 1.0)*tnfw_F_nb(ru) + t2*tm1*tnfw_acos2_nb(ru)
            v += t2*np.log(u_)*(tm1*lntau[j] - t2 - 1.0) - clp0[j]
            out[p] += clp[j]*v                             # rad^2



""" #> MASS SHEET ====================
================================== """

#> MS deflection angles (+ jacobian if out has 5 rows), summed into out
def ms_alpha(x, y, x0, y0, k0, out):
    
    #>>># DEFLECT #<<<#
    
    #> calculating deflection angles!
    out[0] += k0*(x - x0) # arcsec
    out[1] += k0*(y - y0) # arcsec
    if len(out) == 2: return
    
    #>>># JACOBIAN #<<<#
    
    #> calculating jacobian (constant)
    out[2] += k0
    out[4] += k0


#> MS lens potential, summed into out
def ms_lpot(x, y, x0, y0, k0, out):
    out += (k0/2) * ((x - x0)**2 + (y - y0)**2) / u.arc_rad**2 # rad^2



""" #> COMPILED GALAXY ===============
================================== """

#> contiguous float64 array (numba kernels)
def contig(v):
    return np.ascontiguousarray(np.atleast_1d(v), dtype=np.float64)


#> per-galaxy constants: cse rows grouped by frame, multipoles grouped by centre, shears, subhalos, mass sheets
def compile_lens(bprof):
    
    #> declarations
    angDist = bprof['angDist']   # kpc
    sigCrit = bprof['sigCrit']   # solMass/kpc^2
    lens    = {'cse': [], 'mult': [], 'ex': [], 'tnfw': [], 'ms': []}
    
    #>>># NFW + HERNQUIST #<<<#
    
    #> rows (Ai, Si, r0', bnorm) of every profile, grouped by frame (x0, y0, q, theta)
    groups = {}
    for key, coeffs, norm_key in CSE_PROFS:
        for prof in bprof.get(key, []):
            q     = prof.get('axisrat', 1.0)                         # []
            r0    = prof.get('radius', 1.0)                          # kpc
            denom = (r0 / np.sqrt(q) / angDist) * u.arc_rad          # r0' [arcsec]
            bnorm = r0*prof.get(norm_key, 0.0) / sigCrit             # b_norm []
            frame = (prof.get('x0', 0.0), prof.get('y0', 0.0), q, prof.get('theta', 0.0))
            rows  = np.column_stack((coeffs, np.full(len(coeffs), denom), np.full(len(coeffs), bnorm)))
            groups.setdefault(frame, []).append(rows)
    
    #> group constants
    for (x0, y0, q, th), rows in groups.items():
        A, S, den, bn = np.ascontiguousarray(np.vstack(rows).T)
        t   = th*np.pi/180                                           # deg --> rad
        clp = bn*(den/u.arc_rad)**2*A*q/S                            # rad^2
        lens['cse'].append({'x0':    float(x0),                      # arcsec
                            'y0':    float(y0),                      # arcsec
                            'q2':    q*q,
                            'ct':    np.cos(t),
                            'st':    np.sin(t),
                            'S':     S,
                            'Si2':   S*S,
                            'q2S':   q*q*S,
                            'q2S2':  q*q*S*S,
                            'Aq_S':  A*q/S,
                            'iden':  1/den,                          # 1/arcsec
                            'iden2': 1/den**2,                       # 1/arcsec^2
                            'c1':    bn*A*q/S,
                            'c2x':   bn*A*q**3,
                            'c2y':   bn*A*q,
                            'bn':    bn,
                            'bnden': bn*den,                         # arcsec
                            'clp':   clp,                            # rad^2
                            'lp0':   float(np.sum(clp*np.log((1 + q)*S)))}) # rad^2
    
    #>>># MULTIPOLES #<<<#
    
    #> terms (m, gamma, k, cos m theta, sin m theta), grouped by centre
    groups = {}
    for prof in bprof.get('mult', []):
        if prof.get('norm', 0.0) == 0: continue
        m   = prof.get('m', 1)                                       # []
        gam = prof.get('slope', 2)                                   # []
        t   = prof.get('theta', 0.0)*np.pi/180                       # deg --> rad
        k   = 0.0
        if gam == m: error.highlight(f'For multipoles, gamma != m: {gam}={m}')
        else:        k = prof['norm'] / (gam**2 - m**2)              # keeton 2003 convention
        groups.setdefault((prof.get('x0', 0.0), prof.get('y0', 0.0)), []).append((m, gam, k, np.cos(m*t), np.sin(m*t)))
    
    #> group constants
    for (x0, y0), terms in groups.items():
        m, gam, k, cth, sth = np.ascontiguousarray(np.array(terms, dtype=float).T)
        lens['mult'].append({'x0':  float(x0),                       # arcsec
                             'y0':  float(y0),                       # arcsec
                             'm':   m.astype(np.int64),
                             'gam': gam,
                             'k':   k,
                             'cth': cth,
                             'sth': sth})
    
    #>>># EX #<<<#
    
    #> strength, cos 2 theta, sin 2 theta
    for prof in bprof.get('ex', []):
        if prof.get('norm', 0.0) == 0: continue
        t = prof.get('theta', 0.0)*np.pi/180                         # deg --> rad
        lens['ex'].append((prof['norm'], np.cos(2*t), np.sin(2*t)))
    
    #>>># TNFW #<<<#
    
    #> subhalo constants (arrays over subhalos)
    for prof in bprof.get('tnfw', []):
        rs  = contig(prof['rs'])                                     # kpc
        tau = contig(prof['rt']) / rs                                # []
        M0  = contig(prof['m0'])                                     # solMass
        t2  = tau*tau
        if not rs.size: continue
        lens['tnfw'].append({'x0':    contig(prof['x0']),            # arcsec
                             'y0':    contig(prof['y0']),            # arcsec
                             'its2':  (angDist / (rs*u.arc_rad))**2, # 1/arcsec^2
                             'tau':   tau,
                             'tau2':  t2,
                             'lntau': np.log(tau),
                             'ck':    M0*t2 / ((t2 + 1)**2 * np.pi * sigCrit * rs**2),
                             'clp':   M0 / ((t2 + 1)**2 * 2*np.pi * sigCrit * angDist**2),
                             'clp0':  t2*((t2 - 1)*np.log(tau)*np.log(4*tau) + 2*np.log(tau/2) - 2*tau*(tau - np.pi)*np.log(2*tau))})
    
    #>>># MS #<<<#
    
    #> centre, convergence
    for prof in bprof.get('ms', []):
        if prof.get('k0', 0.0) == 0: continue
        lens['ms'].append((prof.get('x0', 0.0), prof.get('y0', 0.0), prof['k0']))
    
    return lens



""" #> GALAXY PROFILES ===============
================================== """

#> numba kernel of a numpy function (the numpy function itself without numba)
def kernel(f):
    if not NUMBA: return f
    return globals()[f.__name__ + '_nb']


#> flattened, contiguous points [arcsec] + zeroed outputs (rows, points)
def flat_points(x, y, rows):
    x = np.ascontiguousarray(np.ravel(x), dtype=np.float64)
    y = np.ascontiguousarray(np.ravel(y), dtype=np.float64)
    return x, y, np.zeros((rows, x.size))


#> deflection angles (2 rows) + jacobian (5 rows) of a compiled galaxy, summed into out
def alpha_sum(x, y, lens, out):
    
    #> cse kernel + constants (deflections, or + jacobian)
    f, keys = cse_alpha, CSE_ALPHA
    if len(out) > 2: f, keys = cse_alpha_jac, CSE_JAC
    
    #>>># NFW + HERNQUIST #<<<#
    for g in lens['cse']: kernel(f)(x, y, *[g[k] for k in keys], out)
    
    #>>># MULTIPOLES #<<<#
    for g in lens['mult']: kernel(mult_alpha)(x, y, *[g[k] for k in MULT_KEYS], out)
    
    #>>># EX #<<<#
    for g in lens['ex']: shear_alpha(x, y, *g, out)
    
    #>>># TNFW #<<<#
    for g in lens['tnfw']: kernel(tnfw_alpha)(x, y, *[g[k] for k in TNFW_KEYS], out)
    
    #>>># MS #<<<#
    for g in lens['ms']: ms_alpha(x, y, *g, out)
    
    return out


#> deflection angles [arcsec]
def alpha_points(x, y, bprof, lens=None):
    
    #> compiled galaxy (if not supplied)
    if lens is None: lens = compile_lens(bprof)
    
    #> summing every profile
    shp         = np.shape(x)
    xf, yf, out = flat_points(x, y, 2)
    ax, ay      = [o.reshape(shp) for o in alpha_sum(xf, yf, lens, out)]
    
    return [ax, ay] # arcsec, arcsec


#> deflection angles + jacobian [arcsec, []]
def alpha_jac_points(x, y, bprof, lens=None):
    
    #> compiled galaxy (if not supplied)
    if lens is None: lens = compile_lens(bprof)
    
    #> summing every profile
    shp                   = np.shape(x)
    xf, yf, out           = flat_points(x, y, 5)
    ax, ay, axx, axy, ayy = [o.reshape(shp) for o in alpha_sum(xf, yf, lens, out)]
    
    return [ax, ay, axx, axy, axy, ayy] # arcsec, arcsec, [], [], [], []


#> lens potential [rad^2]
def lpot_points(x, y, bprof, lens=None):
    
    #> compiled galaxy (if not supplied)
    if lens is None: lens = compile_lens(bprof)
    
    #> declarations
    shp         = np.shape(x)
    xf, yf, out = flat_points(x, y, 1)
    lpot        = out[0]
    
    #>>># NFW + HERNQUIST #<<<#
    for g in lens['cse']: kernel(cse_lpot)(xf, yf, *[g[k] for k in CSE_LPOT], lpot)
    
    #>>># MULTIPOLES #<<<#
    for g in lens['mult']: kernel(mult_lpot)(xf, yf, *[g[k] for k in MULT_KEYS], lpot)
    
    #>>># EX #<<<#
    for g in lens['ex']: shear_lpot(xf, yf, *g, lpot)
    
    #>>># TNFW #<<<#
    for g in lens['tnfw']: kernel(tnfw_lpot)(xf, yf, *[g[k] for k in TNFW_LPOT], lpot)
    
    #>>># MS #<<<#
    for g in lens['ms']: ms_lpot(xf, yf, *g, lpot)
    
    return lpot.reshape(shp) # rad^2


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    import os
    print('> '+os.path.basename(__file__))    
    
    

    # end
# thank
