#> name: model.py
#> author: John Miller Jr
#> descrp: reads the lens-model csv (opus profiles + params: init, min, max, fit, dist, std, unit, add),
#>         the fitted parameter vector, its priors, and the galaxies of K parameter vectors at once

""" #> IMPORTS =======================
================================== """

#> standard imports
import os
import sys
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

#> adding dir to sys paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'opus'))

#> opus
import profiles
import modules.error as error
from modules.units import u; u = u()

#> declarations
COLUMNS = ['prof', 'name', 'm', 'host', 'param', 'init', 'min', 'max', 'fit', 'dist', 'std', 'unit', 'add']
KEYS    = ['nfw', 'hern', 'mult', 'ex']
NUIS    = ['logimf']                # params outside the lens: imf offset of the stellar masses [dex]
RELS    = ['cmr', 'shmr', 'msr']   # concentration | halo mass, stellar mass | halo mass, eff radius | stellar mass


""" #> READ ==========================
================================== """

#> lens model
def read_model(modelFile, dat):
    
    #> csv, rows in use
    df = pd.read_csv(modelFile, dtype={'name': str, 'host': str, 'init': str})
    df = df[df['add'].astype(bool)].reset_index(drop=True)
    df['fit'] = df['fit'].astype(bool)
    miss = [c for c in COLUMNS if c not in df.columns]
    if miss: error.phrase(f'model csv is missing the columns {miss}')
    
    #> profile of each row
    m         = df['m'].fillna(0).astype(int).astype(str)
    df['pid'] = df['prof'] + ':' + df['name'].fillna('m' + m)
    df.loc[df['prof'] == 'ex', 'pid'] = 'ex'
    df['j']   = df.groupby('prof', sort=False)['pid'].transform(lambda p: pd.factorize(p)[0])
    
    #> kpc --> arcsec
    df['scale'] = 1.0
    df.loc[df['unit'] == 'kpc', 'scale'] = u.arc_rad / dat['dist']['angDist']
    
    #> inits: numbers, the observed galaxy, or links to a profile
    gal       = df['init'] == 'gal'
    df['val'] = pd.to_numeric(df['init'], errors='coerce') * df['scale']
    df.loc[gal, 'val'] = np.where(df.loc[gal, 'param'] == 'x0', dat['gal'][0], dat['gal'][1])
    df['src'] = [link(df, r) for r in df.itertuples()]
    
    #> fitted params
    fit     = df.index[df['fit']]
    df['k'] = -1
    df.loc[fit, 'k'] = np.arange(len(fit))
    
    #> linked starts
    for _ in range(len(df)):
        has = df['src'] >= 0
        df.loc[has, 'val'] = df.loc[df.loc[has, 'src'], 'val'].to_numpy()
    
    #> physical params
    spec = {'rows':   df,
            'pnames': (df.loc[fit, 'pid'] + ':' + df.loc[fit, 'param']).tolist(),
            'pstart': (df.loc[fit, 'val'] / df.loc[fit, 'scale']).to_numpy(),
            'plo':    df.loc[fit, 'min'].to_numpy(float),
            'phi':    df.loc[fit, 'max'].to_numpy(float),
            'dist':   df.loc[fit, 'dist'].fillna('uni').to_numpy(),
            'std':    df.loc[fit, 'std'].to_numpy(float),
            'fast':   fast_maps(df)}
    
    #> priors on other params
    spec['cond'] = cond_priors(df, spec, dat)
    spec['oh25'] = oh25_priors(df, spec)
    
    #> amplitude + angle pairs sampled as components
    spec['pairs'] = find_pairs(spec['pnames'], spec['plo'])
    spec['names'] = list(spec['pnames'])
    spec['lo']    = spec['plo'].copy()
    spec['hi']    = spec['phi'].copy()
    for ka, kt, n, kind, signed in spec['pairs']:
        amax = np.abs([spec['plo'][ka], spec['phi'][ka]]).max()
        if kind == 'ell': amax = (1 - spec['plo'][ka])/(1 + spec['plo'][ka])
        spec['lo'][[ka, kt]] = -amax
        spec['hi'][[ka, kt]] = amax
        spec['names'][ka]    = spec['pnames'][ka].rsplit(':', 1)[0] + ':c'
        spec['names'][kt]    = spec['pnames'][kt].rsplit(':', 1)[0] + ':s'
    spec['start'] = to_samp(spec['pstart'], spec)
    
    return spec


#> fitted amplitude + angle of the same profile: (k amplitude, k angle, harmonic, kind, signed)
def find_pairs(pnames, plo):
    
    #> declarations
    k     = {name: i for i, name in enumerate(pnames)}
    pairs = []
    
    #> ellipticities, multipoles, shear
    for name in pnames:
        pid, param = name.rsplit(':', 1)
        if param != 'theta': continue
        prof = pid.split(':')[0]
        amp  = 'axisrat' if prof in ('nfw', 'hern') else 'norm'
        if f'{pid}:{amp}' not in k: continue
        n = 2
        if prof == 'mult': n = int(pid.split(':m')[1])
        kind = 'amp'
        if amp == 'axisrat': kind = 'ell'
        signed = kind == 'amp' and plo[k[f'{pid}:{amp}']] < 0
        pairs.append((k[f'{pid}:{amp}'], k[name], n, kind, signed))
    
    return pairs


#> sampled --> physical params + ln of the change-of-variables term
def to_phys(pars, spec):
    
    #> declarations
    pars = np.atleast_2d(pars)
    phys = pars.copy()
    lnj  = np.zeros(len(pars))
    
    #> components --> amplitude + angle
    with np.errstate(divide='ignore', invalid='ignore'):
        for ka, kt, n, kind, signed in spec['pairs']:
            c, s = pars[:,ka], pars[:,kt]
            r    = np.hypot(c, s)
            ang  = np.degrees(np.arctan2(s, c))/n                          # deg
            if signed:
                ang = np.degrees(np.arctan(s/c))/n                         # deg
                r   = np.where(c < 0, -r, r)
            amp = r
            if kind == 'ell': amp = (1 - r)/(1 + r)
            phys[:,ka], phys[:,kt] = amp, ang
            lnj -= np.log(np.abs(r))
            if kind == 'ell': lnj += 2*np.log(1 + amp)
    
    return phys, lnj


#> physical --> sampled params
def to_samp(phys, spec):
    
    #> declarations
    pars = np.atleast_2d(np.array(phys, dtype=float))
    
    #> amplitude + angle --> components
    for ka, kt, n, kind, signed in spec['pairs']:
        r   = pars[:,ka]
        if kind == 'ell': r = (1 - r)/(1 + r)
        ang = np.radians(n*pars[:,kt])
        pars[:,ka], pars[:,kt] = r*np.cos(ang), r*np.sin(ang)
    
    return pars.reshape(np.shape(phys))


#> row of the param a row is linked to, -1 if none
def link(df, r):
    
    #> not a link
    if not str(r.init).startswith('p'): return -1
    
    #> linked profile's param
    src = df.index[(df['name'] == r.init) & (df['param'] == r.param)]
    if len(src) == 0: error.phrase(f'{r.pid} {r.param} links to {r.init}, which has no {r.param}')
    
    return src[0]


#> plain lists of the rows for to_bprofs
def fast_maps(df):
    
    #> base profiles
    base = {key: [] for key in KEYS}
    for (key, j), g in df.groupby(['prof', 'j'], sort=False):
        prof = {}
        if key in ('nfw', 'hern'): prof['name'] = g['name'].iloc[0]
        if key == 'mult': prof |= {'m': int(g['m'].iloc[0]), 'host': g['host'].fillna('').iloc[0]}
        base[key].append(prof)
    
    return {'base':  base,
            'rows':  list(zip(df['prof'], df['j'], df['param'])),
            'vals':  df['val'].tolist(),
            'fit':   [(i, k, s) for i, k, s in zip(df.index, df['k'], df['scale']) if k >= 0],
            'links': [(i, s) for i, s, k in zip(df.index, df['src'], df['k']) if s >= 0 and k < 0]}


""" #> PRIORS ========================
================================== """

#> priors of fitted params on other params: soft links + opus relations
def cond_priors(df, spec, dat):
    
    #> declarations
    fit  = df.index[df['fit']]
    cond = []
    
    for k, i in enumerate(fit):
        
        #> parent: the linked param, or the log mass of the relation
        r, dist = df.loc[i], spec['dist'][k]
        pid     = r['pid']
        if dist == 'shmr': pid = f'nfw:{r["host"]}'
        par = df.index[(df['pid'] == pid) & (df['param'] == 'logmass')]
        if dist in ('tnorm', 'norm') and r['src'] >= 0: dist, par = 'link', [r['src']]
        if dist not in ['link'] + RELS: continue
        if len(par) == 0: error.phrase(f'{pid} has no logmass for the {dist} prior of {r["pid"]} {r["param"]}')
        p = par[0]
        
        #> imf offset of the stellar masses
        imf      = df.index[(df['pid'] == r['pid']) & (df['param'] == 'logimf')]
        gk, gval = -1, 0.0
        if len(imf): gk, gval = df.loc[imf[0], 'k'], df.loc[imf[0], 'val']
        
        #> mean + scatter over the parent's range
        grid   = np.array([df.loc[p, 'min'], df.loc[p, 'max']], dtype=float)
        mu, sd = grid, np.full(2, r['std'])
        if dist in RELS:
            grid   = np.linspace(grid[0] - 1, grid[1], 401)
            mu, sd = relation(dist, grid, dat)
            if np.isfinite(r['std']): sd = np.full(len(grid), r['std'])
        
        #> bounds, log10 for concentrations + radii
        lg     = dist in ('cmr', 'msr')
        lo, hi = spec['plo'][k], spec['phi'][k]
        if lg: lo, hi = np.log10(lo), np.log10(hi)
        
        spec['dist'][k] = dist
        cond.append({'k':    k,
                     'dist': dist,
                     'p':    df.loc[p, 'k'],
                     'pval': df.loc[p, 'val'] / df.loc[p, 'scale'],
                     'g':    gk,
                     'gval': gval,
                     'grid': grid,
                     'mu':   mu,
                     'sd':   sd,
                     'lo':   lo,
                     'hi':   hi,
                     'lg':   lg,
                     'wrap': r['param'] == 'theta'})
    
    #> parents before their children
    kids  = {c['k']: c for c in cond}
    depth = lambda c: 1 + depth(kids[c['p']]) if c['p'] in kids else 0
    
    return sorted(cond, key=depth)


#> mean + scatter [dex] of an opus relation over log masses at the lens redshift
def relation(dist, logm, dat):
    
    #> declarations
    import priors
    m   = 10**logm                                                         # solMass
    z   = np.full(len(logm), dat['zl'])
    one = np.ones(len(logm))
    
    #> concentration | halo mass
    if dist == 'cmr':
        mu = np.log10(priors.mass_c_rel(m, z, mdef=dat['mdef'], c_nsig=0*one))
        return mu, np.log10(priors.mass_c_rel(m, z, mdef=dat['mdef'], c_nsig=one)) - mu
    
    #> stellar mass | halo mass, effective radius | stellar mass
    nsig   = {'shmr': priors.shmr_nsig, 'msr': priors.msr_nsig}[dist]
    n0, n1 = nsig(one, m, z), nsig(10*one, m, z)
    sd     = 1/(n1 - n0)                                                   # dex
    
    return -n0*sd, sd


#> mean + scatter of a conditional prior given its parent
def cond_ms(c, phys):
    
    #> parent + imf offset values
    p = values(phys, c['p'], c['pval'])
    g = values(phys, c['g'], c['gval'])
    
    #> sps stellar masses of the relations
    if c['dist'] == 'msr': p = p - g
    m = np.interp(p, c['grid'], c['mu'])
    if c['dist'] == 'shmr': m = m + g
    
    return m, np.interp(p, c['grid'], c['sd'])


#> a param's values: its fitted column, or its fixed value
def values(phys, k, val):
    
    #> fixed
    if k < 0: return np.full(len(phys), val)
    
    return phys[:,k]


#> oh 2025 multipole priors: amplitude | host's axis ratio, m=4 angle | amplitude
def oh25_priors(df, spec):
    
    #> declarations
    import priors
    mults = []
    
    for k, i in enumerate(df.index[df['fit']]):
        
        #> multipole amplitudes w/ the prior
        r = df.loc[i]
        if r['param'] != 'norm' or spec['dist'][k] != 'oh25': continue
        
        #> host's axis ratio, through its links
        q = df.index[(df['name'] == r['host']) & (df['param'] == 'axisrat')]
        if len(q) == 0: error.phrase(f'{r["pid"]} needs a host w/ an axisrat for its oh25 prior')
        q = q[0]
        while df.loc[q, 'k'] < 0 and df.loc[q, 'src'] >= 0: q = df.loc[q, 'src']
        
        #> m=4 angle w/ the prior
        t  = df.loc[(df['pid'] == r['pid']) & (df['param'] == 'theta'), 'k']
        on = int(r['m']) == 4 and len(t) > 0 and t.iloc[0] >= 0 and spec['dist'][t.iloc[0]] == 'oh25'
        kt = -1
        if on: kt = t.iloc[0]
        
        mults.append({'k':    k,
                      'm':    int(r['m']),
                      'q':    df.loc[q, 'k'],
                      'qval': df.loc[q, 'val'],
                      'kt':   kt})
    
    #> fits
    fits = None
    if mults: fits = priors.oh25_json(os.path.join(os.path.dirname(priors.__file__), priors.oh25_loc))['params']
    
    return {'mults': mults, 'fit': fits}


#> oh 2025 amplitude distribution of a multipole | its host's axis ratio
def oh25_amp(o, fits, q):
    
    #> declarations
    from scipy.stats import norm, skewnorm
    spl = lambda key: np.interp(q, fits[f'{key}_x_ctrl_{o["m"]}'], fits[f'{key}_y_ctrl_{o["m"]}'])
    
    #> m=3: gaussian, m=4: skew normal
    if o['m'] == 3: return norm, (0, spl('sigma_z'))
    
    return skewnorm, (spl('alpha_z'), spl('xi_z'), spl('omega_z'))


#> oh 2025 m=4 angle distribution [rad] | amplitude
def oh25_ang(fits, a):
    
    #> declarations
    from scipy.stats import gennorm
    spl = lambda key: np.interp(a, fits[f'{key}_x_ctrl_4'], fits[f'{key}_y_ctrl_4'])
    
    return gennorm, (spl('beta'), 0, spl('alpha'))


#> ln of the oh 2025 truncation normalizations
def oh25_lnz(phys, spec):
    
    #> declarations
    fits = spec['oh25']['fit']
    lnz  = np.zeros(len(phys))
    
    for o in spec['oh25']['mults']:
        k, kt   = o['k'], o['kt']
        d, args = oh25_amp(o, fits, values(phys, o['q'], o['qval']))
        lnz    += np.log(d.cdf(spec['phi'][k], *args) - d.cdf(spec['plo'][k], *args))
        if kt < 0: continue
        d, args = oh25_ang(fits, phys[:,k])
        lo, hi  = np.radians(spec['plo'][kt]), np.radians(spec['phi'][kt])
        lnz    += np.log(d.cdf(hi, *args) - d.cdf(lo, *args))
    
    return lnz


#> log prior of K parameter vectors
def log_prior(pars, spec, jac=True, lnz=True):
    
    #> declarations
    pars      = np.atleast_2d(pars)
    phys, lnj = to_phys(pars, spec)
    mu        = spec['pstart']
    sd        = spec['std']
    lp        = np.zeros(len(pars))
    if jac: lp = lnj.copy()
    
    #> outside bounds
    out = ((pars < spec['lo']) | (pars > spec['hi'])).any(axis=1)
    out = out | ((phys < spec['plo']) | (phys > spec['phi'])).any(axis=1)
    pars = phys
    
    #> normal + log-normal terms
    with np.errstate(divide='ignore', invalid='ignore'):
        for k, dist in enumerate(spec['dist']):
            if dist in ('tnorm', 'norm'):
                lp -= 0.5*((pars[:,k] - mu[k])/sd[k])**2
            if dist in ('tlognorm', 'lognorm'):
                lp -= 0.5*((np.log10(pars[:,k]) - np.log10(mu[k]))/sd[k])**2 + np.log(pars[:,k])
        
        #> conditional terms
        for c in spec['cond']:
            m, s = cond_ms(c, pars)
            x    = pars[:,c['k']]
            if c['lg']: x = np.log10(x)
            d    = x - m
            z    = ndtr((c['hi'] - m)/s) - ndtr((c['lo'] - m)/s)
            if c['wrap']: d, z = (d + 90) % 180 - 90, 1.0
            lp  -= 0.5*(d/s)**2 + np.log(s*z)
            if c['lg']: lp -= np.log(pars[:,c['k']])
        
        #> oh 2025 multipole terms
        for o in spec['oh25']['mults']:
            k, kt   = o['k'], o['kt']
            d, args = oh25_amp(o, spec['oh25']['fit'], values(pars, o['q'], o['qval']))
            lp     += d.logpdf(pars[:,k], *args)
            if kt < 0: continue
            d, args = oh25_ang(spec['oh25']['fit'], pars[:,k])
            lp     += d.logpdf(np.radians(pars[:,kt]), *args)
        if lnz: lp -= oh25_lnz(pars, spec)
    
    return np.where(out | ~np.isfinite(lp), -np.inf, lp)


#> unit cube --> physical params, the csv priors
def prior_cube(u_, spec):
    
    #> declarations
    from scipy.stats import truncnorm
    u_   = np.atleast_2d(u_)
    lo   = spec['plo']
    hi   = spec['phi']
    mu   = spec['pstart']
    sd   = spec['std']
    phys = lo + u_*(hi - lo)
    
    #> truncated normal + log-normal params
    for k, dist in enumerate(spec['dist']):
        if dist in ('tnorm', 'norm'):
            phys[:,k] = truncnorm.ppf(u_[:,k], (lo[k] - mu[k])/sd[k], (hi[k] - mu[k])/sd[k], mu[k], sd[k])
        if dist in ('tlognorm', 'lognorm'):
            l, h, m   = np.log10(lo[k]), np.log10(hi[k]), np.log10(mu[k])
            phys[:,k] = 10**truncnorm.ppf(u_[:,k], (l - m)/sd[k], (h - m)/sd[k], m, sd[k])
    
    #> conditional params, parents first
    for c in spec['cond']:
        k    = c['k']
        m, s = cond_ms(c, phys)
        x    = truncnorm.ppf(u_[:,k], (c['lo'] - m)/s, (c['hi'] - m)/s, m, s)
        if c['wrap']: x = (m + s*ndtri(u_[:,k]) + 90) % 180 - 90
        if c['lg']: x = 10**x
        phys[:,k] = x
    
    #> oh 2025 multipoles, after their hosts' axis ratios
    for o in spec['oh25']['mults']:
        k, kt      = o['k'], o['kt']
        d, args    = oh25_amp(o, spec['oh25']['fit'], values(phys, o['q'], o['qval']))
        lo, hi     = d.cdf(spec['plo'][k], *args), d.cdf(spec['phi'][k], *args)
        phys[:,k]  = d.ppf(lo + u_[:,k]*(hi - lo), *args)
        if kt < 0: continue
        d, args    = oh25_ang(spec['oh25']['fit'], phys[:,k])
        lo, hi     = d.cdf(np.radians(spec['plo'][kt]), *args), d.cdf(np.radians(spec['phi'][kt]), *args)
        phys[:,kt] = np.degrees(d.ppf(lo + u_[:,kt]*(hi - lo), *args))
    
    return phys


#> starting walkers
def init_ball(spec, n, center, **kwargs):
    
    #> kwargs
    scale = kwargs.get('scale', 1e-3)                    # ball size, fraction of the range
    rng   = kwargs.get('rng', np.random.default_rng(0))  # random generator
    
    #> ball reflected into the bounds
    lo, hi = spec['lo'], spec['hi']
    pos    = center + scale*(hi - lo)*rng.standard_normal((n, len(center)))
    pos    = lo + np.abs(pos - lo)
    pos    = hi - np.abs(hi - pos)
    
    return pos


""" #> GALAXIES ======================
================================== """

#> galaxies of K parameter vectors: one bprof of (K,) arrays
def to_bprofs(pars, spec, dat):
    
    #> declarations
    fm      = spec['fast']
    pars, _ = to_phys(pars, spec)
    vals = list(fm['vals'])
    
    #> fitted values
    for i, k, s in fm['fit']:
        vals[i] = pars[:,k] * s
    
    #> linked values
    for _ in range(len(fm['links'])):
        for i, src in fm['links']:
            vals[i] = vals[src]
    
    #> galaxies
    bprofs = {'angDist': dat['dist']['angDist'],                          # kpc
              'sigCrit': dat['dist']['sigCrit']}                          # solMass/kpc^2
    for key in KEYS:
        bprofs[key] = [dict(prof) for prof in fm['base'][key]]
    for (key, j, param), v in zip(fm['rows'], vals):
        if param in NUIS: continue
        bprofs[key][j][param] = v
    
    #> multipoles on their hosts
    hosts = {prof['name']: prof for prof in bprofs['nfw'] + bprofs['hern']}
    for prof in bprofs['mult']:
        host = hosts.get(prof['host'])
        if host is None: continue
        prof |= {'x0':    host.get('x0', 0.0),
                 'y0':    host.get('y0', 0.0),
                 'theta': host.get('theta', 0.0) + prof.get('theta', 0.0)}
    
    #> nfw + hernquist params
    for prof in bprofs['nfw']:
        profiles.nfw_params(prof, dat['dist']['rhoc'], dat['dist']['delta'])
    for prof in bprofs['hern']:
        profiles.hern_params(prof)
    
    return bprofs
