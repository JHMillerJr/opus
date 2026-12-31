#> name: shapes.py
#> author: John Miller Jr
#> descrp: oh 2025 axis ratios, shear + multipoles

""" #> IMPORTS =======================
================================== """

#> standard imports
import json
import numpy as np
from functools import lru_cache
from scipy.stats import gennorm, skewnorm

#> declarations
oh25_loc = '../multipoleprior/multipoleprior/params_for_prior.json' # 2025 oh multipole prior fits
#> oh 2025 bounds
OH25_LIMITS = {'z_min':   0.40,
               'z_max':   0.99,
               'x3_min': -0.05,
               'x3_max':  0.05,
               'x4_min': -0.05,
               'x4_max':  0.05}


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


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    import os
    print('> '+os.path.basename(__file__))
    

    # end
# thank