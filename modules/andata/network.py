#> name: network.py
#> author: John Miller Jr
#> descrp: andata, a neural network for the einstein radius and quad area of a galaxy
#>         its inputs from the galaxy dicts, the network (pytorch, for training), and its numpy evaluation

""" #> IMPORTS =======================
================================== """

#> standard imports
import os
import sys
import numpy as np
from functools import lru_cache
from scipy.special import expit

#> adding dir to sys paths
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

#> opus
from modules.units import u; u = u()


""" #> DECLARATIONS ==================
================================== """

#> network inputs
FEATURES = ['log10_n_nfw',  # log10 nfw norm
            'log10_r_nfw',  # log10 nfw radius [arcsec]
            'log10_n_hern', # log10 hernquist norm
            'log10_r_hern', # log10 hernquist radius [arcsec]
            'q_nfw',        # nfw axis ratio
            'q_hern',       # hernquist axis ratio
            'c_nfw',        # nfw angle from the light
            's_nfw',
            'c_ex',         # shear in the light frame
            's_ex',
            'dx_nfw',       # nfw offset from the light, light frame [arcsec]
            'dy_nfw',
            'c_m1',         # multipoles in the light frame
            's_m1',
            'c_m3',
            's_m3',
            'c_m4',
            's_m4']

#> declarations
EPS    = 1e-4                             # floor of A_q/ER^2
ER_MIN = 0.03                             # smallest training ER [arcsec]
loc    = './modules/andata/andata_6x256_prior.npz'        # trained weights


""" #> INPUTS ========================
================================== """

#> network inputs of one galaxy, or of galaxy arrays (params.galaxy_arrays)
def inputs(b):
    
    #> profiles
    nfw  = b['nfw'][0]
    hern = b['hern'][0]
    ex   = (b.get('ex') or [{'norm': 0.0, 'theta': 0.0}])[0]
    mult = {p['m']: p for p in b.get('mult', [])}
    mp   = lambda m: mult.get(m, {'norm': 0.0, 'theta': 0.0})
    
    #> declarations
    k   = u.arc_rad / b['angDist']                                  # kpc --> arcsec
    ang = lambda p, m: np.radians(m*(p['theta'] - hern['theta']))   # deg --> rad
    
    #> nfw offset in the light frame
    th = np.radians(hern['theta'])      # deg --> rad
    dx = nfw['x0'] - hern['x0']         # arcsec
    dy = nfw['y0'] - hern['y0']         # arcsec
    
    #> inputs
    return [np.log10(nfw['radius']*nfw['rho0']/b['sigCrit']),    # log10_n_nfw  | log10(r_s*rho0/Sigma_cr), rho0 = 4 rho_s
            np.log10(nfw['radius']*k),                           # log10_r_nfw  | log10(r_s/D_l)
            np.log10(hern['radius']*hern['norm']/b['sigCrit']),  # log10_n_hern | log10(r_b*rho0/Sigma_cr), rho0 = M*/(2 pi r_b^3)
            np.log10(hern['radius']*k),                          # log10_r_hern | log10(r_b/D_l)
            nfw['axisrat'],                                      # q_nfw        | b/a
            hern['axisrat'],                                     # q_hern       | b/a
            np.cos(ang(nfw, 2)),                                 # c_nfw        | cos[ 2(t_nfw - t_hern) ]
            np.sin(ang(nfw, 2)),                                 # s_nfw        | sin[ 2(t_nfw - t_hern) ]
            ex['norm']*np.cos(ang(ex, 2)),                       # c_ex         | ex_gamma cos[ 2(t_ex - t_hern) ]
            ex['norm']*np.sin(ang(ex, 2)),                       # s_ex         | ex_gamma sin[ 2(t_ex - t_hern) ]
            dx*np.cos(th) + dy*np.sin(th),                       # dx_nfw       | dx cos(t_hern) + dy sin(t_hern), dx = x0_nfw - x0_hern
            dy*np.cos(th) - dx*np.sin(th),                       # dy_nfw       | dy cos(t_hern) - dx sin(t_hern), dy = y0_nfw - y0_hern
            mp(1)['norm']*np.cos(ang(mp(1), 1)),                 # c_m1         | a_1 cos(t_m1 - t_hern)
            mp(1)['norm']*np.sin(ang(mp(1), 1)),                 # s_m1         | a_1 sin(t_m1 - t_hern)
            mp(3)['norm']*np.cos(ang(mp(3), 3)),                 # c_m3         | a_3 cos[ 3(t_m3 - t_hern) ]
            mp(3)['norm']*np.sin(ang(mp(3), 3)),                 # s_m3         | a_3 sin[ 3(t_m3 - t_hern) ]
            mp(4)['norm']*np.cos(ang(mp(4), 4)),                 # c_m4         | a_4 cos[ 4(t_m4 - t_hern) ]
            mp(4)['norm']*np.sin(ang(mp(4), 4))]                 # s_m4         | a_4 sin[ 4(t_m4 - t_hern) ]



#> network inputs of each galaxy (params.bprofiles), or of galaxy arrays (params.galaxy_arrays)
def features(bprofs):
    
    #> galaxy arrays
    if isinstance(bprofs, dict): return np.column_stack(np.broadcast_arrays(*inputs(bprofs)))
    
    #> each galaxy
    X = np.zeros((len(bprofs), len(FEATURES)))
    for i, b in enumerate(bprofs): X[i] = inputs(b)
    
    return X


""" #> NETWORK =======================
================================== """

#> pytorch network: silu (or relu) hidden layers --> (log10 ER, log10(A_q/ER^2 + EPS))
def build(n_in=len(FEATURES), hidden=(256, 256, 256, 256, 256, 256), act='silu'):
    
    #> imports
    import torch.nn as nn
    
    #> layers
    sizes  = [n_in, *hidden]
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.SiLU() if act == 'silu' else nn.ReLU()]
    
    return nn.Sequential(*layers, nn.Linear(sizes[-1], 2))


#> saving scalings to numpy weights file
def save(model, scale, loc=loc):
    
    #> weights of each linear layer
    w = dict(scale)
    for i, l in enumerate([l for l in model if hasattr(l, 'weight')]):
        w[f'W{i}'] = l.weight.detach().cpu().numpy().T
        w[f'b{i}'] = l.bias.detach().cpu().numpy()
    
    #> saving
    np.savez(loc, **w)
    load.cache_clear()
    load32.cache_clear()
    
    return loc


""" #> EVALUATION ====================
================================== """

#> trained weights
@lru_cache(maxsize=None)
def load(loc=loc):
    with np.load(loc) as f: return dict(f)


#> trained layers in float32
@lru_cache(maxsize=None)
def load32(loc=loc):
    return {k: v.astype(np.float32) for k, v in load(loc).items() if k[0] in 'Wb'}


#> circular mean convergence of the nfw + hernquist at th [arcsec], from the network inputs
def kbar(X, th):
    
    #> projected profile function
    F = lambda x: np.where(x < 1, np.arccosh(1/np.minimum(x, 1))/np.sqrt(np.abs(1 - x**2) + 1e-300),
                                  np.arccos(1/np.maximum(x, 1))/np.sqrt(np.abs(x**2 - 1) + 1e-300))
    
    #> nfw + hernquist
    xn = th/10**X[:,1]
    xh = th/10**X[:,3]
    kn = 10**X[:,0]*(np.log(xn/2) + F(xn))/xn**2
    kh = 2*10**X[:,2]*(1 - F(xh))/(xh**2 - 1)
    
    return kn + kh


#> einstein radius [arcsec] + quad area [arcsec^2] from the network inputs
def predict(X, loc=loc):
    
    #> weights
    w = load(loc)
    W = load32(loc)
    n = len([k for k in w if k.startswith('W')])
    
    #> activation: silu, relu for older weights
    act = lambda h: np.maximum(h, 0)
    if str(w.get('act', 'relu')) == 'silu': act = lambda h: h*expit(h)
    
    #> hidden layers in float32
    h = ((X - w['xm'])/w['xs']).astype(np.float32)
    for i in range(n - 1):
        h = act(h @ W[f'W{i}'] + W[f'b{i}'])
    
    #> outputs
    y  = (h @ W[f'W{n-1}'] + W[f'b{n-1}']).astype(float)*w['ys'] + w['ym']
    
    #> below the training range (circular ER < ER_MIN): not lenses
    y[kbar(X, ER_MIN) < 1] = -np.inf
    
    ER = 10**y[:,0]                                             # arcsec
    
    return ER, np.clip(10**y[:,1] - EPS, 0, None)*ER**2         # arcsec, arcsec^2


#> einstein radii [arcsec] + quad areas [arcsec^2] of galaxies, exact outside the training ranges
def lens_values(bprofs, loc=loc):
    
    #> modules
    import newtlens
    import modules.error as error
    
    #> network
    X       = features(bprofs)
    ER, A_q = predict(X, loc)
    
    #> galaxies outside the training ranges
    out = out_of_range(X, loc)
    if len(out): error.highlight(f'{len(out)} galaxies outside the andata training ranges: exact ray caustics used')
    
    #> exact ray caustics
    for i in out:
        c      = newtlens.ray_caustics(bprofs[i])
        ER[i]  = 0.0
        A_q[i] = 0.0
        if c['tcaus'] is None: continue
        ER[i] = np.sqrt(newtlens.poly_area(c['tcrit'])/np.pi) # arcsec
        if c['rcaus'] is not None: A_q[i] = newtlens.q_area(c) # arcsec^2
    
    return ER, A_q


#> largest quad areas of the training galaxies in (zl, zs) bins, for each einstein-radius cut
@lru_cache(maxsize=None)
def aref_table(loc=loc):
    import pandas as pd
    return pd.read_csv(loc.replace('.npz', '_aref.csv'))


#> table rows of the smallest tabulated cut >= ER_max
def aref_rows(ER_max=np.inf, loc=loc):
    d = aref_table(loc)
    return d[d['ER_max'] == d['ER_max'][d['ER_max'] >= ER_max].min()]


#> quad-area normalization at each galaxy's (zl, zs) [arcsec^2]
def aref(zl, zs, loc=loc, ER_max=np.inf):
    
    #> table bins
    d   = aref_rows(ER_max, loc)
    zle = np.unique(d['zl_lo'])
    zse = np.unique(d['zs_lo'])
    A   = d['A_q_max'].to_numpy().reshape(len(zle), len(zse)) # arcsec^2
    
    #> bin of each galaxy (edge bins outside the table)
    i = np.clip(np.searchsorted(zle, zl, side='right') - 1, 0, len(zle) - 1)
    j = np.clip(np.searchsorted(zse, zs, side='right') - 1, 0, len(zse) - 1)
    
    return A[i, j]


#> quad-area envelope beside the weights: (zl, zs, log10 M_vir) bins of the smallest tabulated cut >= ER_max (None w/o a table)
@lru_cache(maxsize=None)
def envelope(loc=loc, ER_max=np.inf):
    
    #> table
    f = loc.replace('.npz', '_env.npz')
    if not os.path.exists(f): return None
    t = np.load(f)
    E = t['E'][np.argmax(t['ER_cuts'] >= ER_max)] # arcsec^2
    
    return {'edges': (t['zl_edges'], t['zs_edges'], t['logM_edges']),
            'E':     E,
            'E_max': E.max()}


#> (zl, zs, log10 M_vir) bin of each galaxy (edge bins outside the table)
def env_bins(zl, zs, logM, edges):
    return tuple(np.clip(np.searchsorted(e, x, side='right') - 1, 0, len(e) - 2) for e, x in zip(edges, (zl, zs, logM)))


#> quad-area envelope at each galaxy's (zl, zs, log10 M_vir) [arcsec^2]
def envelope_at(zl, zs, logM, env):
    return env['E'][env_bins(zl, zs, logM, env['edges'])]


#> galaxies outside the training ranges (padded by 0.1% of each range)
def out_of_range(X, loc=loc):
    w   = load(loc)
    pad = 1e-3*(w['xmax'] - w['xmin'])
    return np.flatnonzero(np.any((X < w['xmin'] - pad) | (X > w['xmax'] + pad), axis=1))


#> fraction of galaxies outside the training ranges
def outside(X, loc=loc):
    w = load(loc)
    return float(np.mean(np.any((X < w['xmin']) | (X > w['xmax']), axis=1)))


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':

    #> name
    print('> '+os.path.basename(__file__),'\n')
    
    

    # end
# thank
