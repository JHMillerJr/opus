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

#> adding dir to sys paths
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

#> opus
from modules.units import u; u = u()


""" #> DECLARATIONS ==================
================================== """

#> network inputs
FEATURES = ['lk_nfw',   # log10 nfw strength
            'lt_nfw',   # log10 nfw scale radius [arcsec]
            'lk_hern',  # log10 hernquist strength
            'lt_hern',  # log10 hernquist scale radius [arcsec]
            'q_nfw',    # nfw axis ratio
            'q_hern',   # hernquist axis ratio
            'c2_nfw',   # nfw angle from the light
            's2_nfw',
            'g1',       # shear in the light frame
            'g2',
            'dx_nfw',   # nfw offset from the light, light frame [arcsec]
            'dy_nfw',
            'm1c',      # multipoles in the light frame
            'm1s',
            'm3c',
            'm3s',
            'm4c',
            'm4s']

#> declarations
EPS = 1e-4                                # floor of A_q/ER^2
loc = './modules/andata/andata.npz'       # trained weights


""" #> INPUTS ========================
================================== """

#> network inputs of each galaxy (params.bprofiles)
def features(bprofs):
    
    #> declarations
    X = np.zeros((len(bprofs), len(FEATURES)))
    
    #> each galaxy
    for i, b in enumerate(bprofs):
        
        #> profiles
        nfw, hern = b['nfw'][0], b['hern'][0]
        ex   = (b.get('ex') or [{'norm': 0.0, 'theta': 0.0}])[0]
        mult = {p['m']: p for p in b.get('mult', [])}
        mp   = lambda m: mult.get(m, {'norm': 0.0, 'theta': 0.0})
        
        #> declarations
        k   = u.arc_rad/b['angDist']                                    # kpc --> arcsec
        ang = lambda p, m: np.radians(m*(p['theta'] - hern['theta']))   # deg --> rad
        
        #> nfw offset in the light frame
        th     = np.radians(hern['theta'])                              # deg --> rad
        dx, dy = nfw['x0'] - hern['x0'], nfw['y0'] - hern['y0']         # arcsec
        
        #> inputs
        X[i] = [np.log10(nfw['radius']*nfw['rho0']/b['sigCrit']),
                np.log10(nfw['radius']*k),
                np.log10(hern['radius']*hern['norm']/b['sigCrit']),
                np.log10(hern['radius']*k),
                nfw['axisrat'],
                hern['axisrat'],
                np.cos(ang(nfw, 2)),
                np.sin(ang(nfw, 2)),
                ex['norm']*np.cos(ang(ex, 2)),
                ex['norm']*np.sin(ang(ex, 2)),
                dx*np.cos(th) + dy*np.sin(th),
                dy*np.cos(th) - dx*np.sin(th),
                *[mp(m)['norm']*f(ang(mp(m), m)) for m in (1, 3, 4) for f in (np.cos, np.sin)]]
    
    return X


""" #> NETWORK =======================
================================== """

#> pytorch network: relu hidden layers --> (log10 ER, log10(A_q/ER^2 + EPS))
def build(n_in=len(FEATURES), hidden=(128, 128, 128)):
    
    #> imports (training only)
    import torch.nn as nn
    
    #> layers
    sizes  = [n_in, *hidden]
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    
    return nn.Sequential(*layers, nn.Linear(sizes[-1], 2))


#> trained network + scalings --> numpy weights file
def save(model, scale, loc=loc):
    
    #> weights of each linear layer
    w = dict(scale)
    for i, l in enumerate([l for l in model if hasattr(l, 'weight')]):
        w[f'W{i}'] = l.weight.detach().cpu().numpy().T
        w[f'b{i}'] = l.bias.detach().cpu().numpy()
    
    #> saving
    np.savez(loc, **w)
    load.cache_clear()
    
    return loc


""" #> EVALUATION ====================
================================== """

#> trained weights
@lru_cache(maxsize=None)
def load(loc=loc):
    with np.load(loc) as f: return dict(f)


#> einstein radius [arcsec] + quad area [arcsec^2] from the network inputs
def predict(X, loc=loc):
    
    #> weights
    w = load(loc)
    n = len([k for k in w if k.startswith('W')])
    
    #> hidden layers
    h = (X - w['xm'])/w['xs']
    for i in range(n - 1):
        h = np.maximum(h @ w[f'W{i}'] + w[f'b{i}'], 0)
    
    #> outputs
    y  = (h @ w[f'W{n-1}'] + w[f'b{n-1}'])*w['ys'] + w['ym']
    ER = 10**y[:,0]                                              # arcsec
    
    return ER, np.clip(10**y[:,1] - EPS, 0, None)*ER**2         # arcsec, arcsec^2


#> fraction of galaxies outside the training ranges
def outside(X, loc=loc):
    w = load(loc)
    return float(np.mean(np.any((X < w['xmin']) | (X > w['xmax']), axis=1)))
