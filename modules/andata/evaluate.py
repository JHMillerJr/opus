#> name: evaluate.py
#> author: John Miller Jr
#> descrp: tests andata: accuracy on new galaxies from the broadened priors, the selected population (network vs
#>         exact ray areas) for galaxies from the opus priors, and the evaluation speed

""" #> IMPORTS =======================
================================== """

#> standard imports
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

#> adding dir to sys paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

#> opus
import params
import network
import train
from modules.units import u; u = u()


""" #> DECLARATIONS ==================
================================== """

#> opus paramRanges w/ the drawn priors
RANGES = params.paramRanges()
RANGES['nfw'][0]['x0']['fit']     = True
RANGES['nfw'][0]['y0']['fit']     = True
RANGES['nfw'][0]['theta']['fit']  = True
RANGES['mult'][0]['norm']['fit']  = True
RANGES['mult'][0]['theta']['fit'] = True
RANGES['ex'][0]['norm']['init']   = 10**-1.3
RANGES['ex'][0]['norm']['fit']    = True
RANGES['ex'][0]['theta']['fit']   = True

#> opus priors of the population test (no selection)
PRIORS = {'priorDict':     params.getPriorDict(nfw=True, hern=True, red=True, oh25=True),
          'selDict':       params.getSelDict(res=False, qcs=False),
          'oh25_angles':   True,
          'c_scatter_dex': 0.15,
          'msr_method':    '18mowla'}

#> physical parameters compared in the population test
PHYS = ['zl', 'zs', 'logmvir', 'c', 'logmstar', 're', 'q_nfw', 'q_hern', 't_nfw', 'ex', 't_ex', 'a1', 'a3', 'a4', 'offset']

#> declarations
eval_dir = './modules/andata/eval_set/'   # accuracy-test chunks (broadened priors)
ER_res   = 0.15                           # resolution cut [arcsec]
ER_max   = 2.5                            # galaxy-scale cut [arcsec]


""" #> ACCURACY ======================
================================== """

#> errors of the network on new galaxies from the broadened priors (ER >= ER_res, A_q/ER^2 >= 0.01)
def accuracy(nchunk=2, nper=10_000, workers=None, loc=network.loc, prior=True):
    
    #> held-out opus-prior chunks (train.py --prior)
    if prior: d, X, _ = train.load_set(train.prior_dir, pattern='test_*.parquet')
    
    #> new galaxies from the broadened priors (seeds after the training set)
    else:
        with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
            list(pool.map(train.run_chunk, range(9000, 9000 + nchunk), [nper]*nchunk, [eval_dir]*nchunk))
        d, X, _ = train.load_set(eval_dir)
    
    #> predictions
    ER, A_q = network.predict(X, loc)
    m  = ((d['ER'] >= ER_res) & (d['A_q']/d['ER']**2 >= 0.01)).to_numpy()
    eE = ER[m]/d['ER'].to_numpy()[m] - 1
    eA = A_q[m]/d['A_q'].to_numpy()[m] - 1
    
    #> errors
    print(f'\n> accuracy on {m.sum()} new galaxies (ER >= {ER_res} arcsec)')
    for name, e in [('ER', eE), ('A_q', eA)]:
        p = np.percentile(e, [16, 50, 84])
        print(f'>   {name:3s}: median {p[1]:+.4f}, 16-84% {p[0]:+.4f} to {p[2]:+.4f}, 95% of |err| below {np.percentile(abs(e), 95):.4f}')
    w = d['A_q'].to_numpy()[m]
    print(f'>   A_q weighted by A_q: mean {np.average(eA, weights=w):+.4f}, rms {np.sqrt(np.average(eA**2, weights=w)):.4f}')
    
    return eE, eA


""" #> POPULATION ====================
================================== """

#> physical parameters of each galaxy (galaxy dicts from params.bprofiles)
def physical(bprofs):
    
    #> each galaxy
    P = []
    for b in bprofs:
        nfw, hern, ex = b['nfw'][0], b['hern'][0], b['ex'][0]
        mult = {p['m']: p['norm'] for p in b['mult']}
        P.append([b['zl'], b['zs'], nfw['logmass'], nfw['concentration'], hern['logmass'], hern['effrad'],
                  nfw['axisrat'], hern['axisrat'], nfw['theta'] - hern['theta'], ex['norm'],
                  abs((ex['theta'] - hern['theta'] + 90) % 180 - 90), mult[1], mult[3], mult[4],
                  np.hypot(nfw['x0'] - hern['x0'], nfw['y0'] - hern['y0'])*b['angDist']/u.arc_rad])
    
    return np.array(P)


#> one chunk of galaxies from the opus priors --> inputs, physical parameters, exact ray measures
def pop_chunk(seed, n=5000):
    bp = params.bprofiles(n, RANGES, seed=seed, **PRIORS)
    return network.features(bp), physical(bp), pd.DataFrame([train.measures(b) for b in bp])


#> selected population (weight A_q, ER_res <= ER < ER_max): network vs exact ray areas
def population(npop=50_000, workers=None, loc=network.loc):
    
    #> galaxies from the opus priors
    nch = max(1, npop//5000)
    with ProcessPoolExecutor(workers or os.cpu_count()) as pool: out = list(pool.map(pop_chunk, range(500, 500 + nch)))
    X   = np.vstack([o[0] for o in out])
    P   = np.vstack([o[1] for o in out])
    res = pd.concat([o[2] for o in out], ignore_index=True)
    
    #> selection weights
    ER, A_q = network.predict(X, loc)
    we = np.where(res['lens'] & (res['ER'] >= ER_res) & (res['ER'] < ER_max), res['A_q'], 0.0)
    wn = np.where((ER >= ER_res) & (ER < ER_max), A_q, 0.0)
    
    #> summary
    neff = we.sum()**2/np.sum(we**2)
    print(f'\n> population of {len(X)} galaxies from the opus priors ({network.outside(X, loc):.4f} outside the training ranges)')
    print(f'>   total weight network/exact {wn.sum()/we.sum():.4f}; kept by the ER cut: exact {np.mean(we > 0):.4f}, network {np.mean(wn > 0):.4f}')
    print(f'>   effective number selected {neff:.0f}')
    
    #> each parameter: selected means + largest difference of the selected CDFs
    for j, name in enumerate(PHYS):
        x  = P[:,j]
        o  = np.argsort(x)
        me = np.average(x, weights=we)
        sd = np.sqrt(np.average((x - me)**2, weights=we))
        dc = np.max(abs(np.cumsum(we[o])/we.sum() - np.cumsum(wn[o])/wn.sum()))
        print(f'>   {name:8s} mean exact {me:+.4f}, network {np.average(x, weights=wn):+.4f} ({(np.average(x, weights=wn) - me)/sd:+.3f} sd), max CDF diff {dc:.4f}')
    
    #> einstein radius of selectable galaxies
    sel = we > 0
    e   = ER[sel]/res['ER'].to_numpy()[sel] - 1
    print(f'>   ER: median {np.median(e):+.4f}, 95% of |err| below {np.percentile(abs(e), 95):.4f}')
    
    return X, P, res


""" #> TIMING ========================
================================== """

#> evaluation time per galaxy for several batch sizes
def timing(X, loc=network.loc):
    
    #> each batch size
    print('\n> evaluation time')
    for n in [1, 100, 10_000, 1_000_000]:
        Xn   = np.resize(X, (n, X.shape[1]))
        reps = max(1, 200_000//n)
        srt  = time.perf_counter()
        for _ in range(reps):
            network.predict(Xn, loc)
        dt = (time.perf_counter() - srt)/reps
        print(f'>   batch {n:>9,}: {1e3*dt:8.3f} ms per call, {1e6*dt/n:6.2f} us per galaxy')
    
    return


""" #> FUNCTION ======================
================================== """

#> runs the tests
def function(**kwargs):
    
    #> kwargs
    nacc    = kwargs.get('nacc', 2)            # chunks of new galaxies (accuracy)
    npop    = kwargs.get('npop', 50_000)       # galaxies from the opus priors (population)
    workers = kwargs.get('workers', None)      # number of processes
    loc     = kwargs.get('loc', network.loc)   # weights file
    prior   = kwargs.get('prior', True)        # accuracy on the held-out opus-prior chunks
    
    #> tests
    accuracy(nacc, workers=workers, loc=loc, prior=prior)
    X, _, _ = population(npop, workers, loc)
    timing(X, loc)
    
    return


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':

    #> name
    print('> '+os.path.basename(__file__),'\n')

    #> arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--nacc', type=int, default=2)
    parser.add_argument('--npop', type=int, default=50_000)
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--weights', type=str, default='andata_6x256_prior')   # weights file name
    parser.add_argument('--broad', action='store_true')                         # accuracy on new broadened-prior galaxies
    args = parser.parse_args()

    #> running
    function(nacc=args.nacc, npop=args.npop, workers=args.workers,
             loc=os.path.join(os.path.dirname(network.loc), args.weights + '.npz'), prior=not args.broad)

    # end
# thank
