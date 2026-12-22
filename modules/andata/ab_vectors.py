#> name: ab_vectors.py
#> author: John Miller Jr
#> descrp: a/b test of the andata inputs: ellipticity vectors vs the current inputs (baseline weights)

""" #> IMPORTS =======================
================================== """

#> standard imports
import os
import sys
import argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

#> adding dir to sys paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

#> opus
import network
import train
import evaluate


""" #> DECLARATIONS ==================
================================== """

#> A_q/ER^2 group edges
BINS = [0.003, 0.013, 0.031, 0.064]


""" #> INPUTS ========================
================================== """

#> ellipticity vectors: q_nfw, q_hern, c_nfw, s_nfw --> e_hern, e_nfw cos, e_nfw sin
def vec(X):
    e = lambda q: (1 - q)/(1 + q)
    return np.column_stack((X[:,:4], e(X[:,5]), e(X[:,4])*X[:,6], e(X[:,4])*X[:,7], X[:,8:]))


""" #> COMPARISON ====================
================================== """

#> A_q errors of each network on the test galaxies
def compare(res, nets):
    
    #> exact lenses w/ a quad area
    L  = (res['lens'] & ~res['multi'] & (res['ER'] > 0.03) & (res['A_q'] > 0)).to_numpy()
    Aq = res['A_q'].to_numpy()[L]                                    # arcsec^2
    g  = np.digitize(Aq/res['ER'].to_numpy()[L]**2, BINS)
    
    #> each network
    for name, (X, loc) in nets.items():
        _, A = network.predict(X, loc)
        e    = A[L]/Aq - 1
        hw   = [0.5*np.diff(np.percentile(e[g == i], [16, 84]))[0] for i in range(len(BINS) + 1)]
        print(f'\n> {name}: A_q 16-84% {np.percentile(e, 16):+.4f} to {np.percentile(e, 84):+.4f}, 95% of |err| below {np.percentile(abs(e), 95):.4f}')
        print(f'>   A_q weighted: mean {np.average(e, weights=Aq):+.4f}, rms {np.sqrt(np.average(e**2, weights=Aq)):.4f}')
        print('>   68% half-width by A_q/ER^2 (<0.003, 0.003-0.013, 0.013-0.031, 0.031-0.064, >0.064): ' + ', '.join(f'{h:.4f}' for h in hw))


""" #> FUNCTION ======================
================================== """

#> trains on ellipticity vectors, compares to the baseline
def function(**kwargs):
    
    #> kwargs
    hidden  = kwargs.get('hidden', (256, 256, 256))  # hidden layer sizes
    base    = kwargs.get('base', 'andata_256')       # baseline weights
    weights = kwargs.get('weights', 'andata_vec')    # new weights
    alpha   = kwargs.get('alpha', 0.0)               # A_q weight exponent of the loss
    
    #> weights files, never overwriting
    folder = os.path.dirname(network.loc)
    loc_b  = os.path.join(folder, base + '.npz')
    loc_v  = os.path.join(folder, weights + '.npz')
    if os.path.exists(loc_v): raise FileExistsError(f'{loc_v} exists: give the new weights another name (--weights)')
    
    #> training on ellipticity vectors
    d, X, Y = train.load_set()
    model, scale = train.fit(vec(X), Y, hidden=hidden, alpha=alpha)
    print(f'> saved {network.save(model, scale, loc_v)}')
    
    #> test galaxies from the opus priors
    with ProcessPoolExecutor() as pool: out = list(pool.map(evaluate.pop_chunk, range(600, 602)))
    Xt  = np.vstack([o[0] for o in out])
    res = pd.concat([o[2] for o in out], ignore_index=True)
    
    #> both networks, the baseline on its own inputs
    Xb = Xt
    if network.load(loc_b)['W0'].shape[0] < Xt.shape[1]: Xb = vec(Xt)
    compare(res, {base: (Xb, loc_b), weights: (vec(Xt), loc_v)})


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    print('> '+os.path.basename(__file__),'\n')
    
    #> arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--hidden',  type=str, default='256,256,256')
    parser.add_argument('--base',    type=str, default='andata_256')   # baseline weights name
    parser.add_argument('--weights', type=str, default='andata_vec')   # new weights name
    parser.add_argument('--alpha',   type=float, default=0.0)          # A_q weight exponent of the loss
    args = parser.parse_args()
    
    #> running
    function(hidden=tuple(int(h) for h in args.hidden.split(',')), base=args.base, weights=args.weights, alpha=args.alpha)
    
    # end
# thank
