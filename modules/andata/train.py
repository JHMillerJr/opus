#> name: train.py
#> author: John Miller Jr
#> descrp: trains andata: a training set of galaxies from broadened priors (or the opus priors), their einstein radii
#>         + caustic areas along rays, then the network (pytorch), continued from its saved weights unless new,
#>         and the quad-area normalization + envelope tables of the selection

""" #> IMPORTS =======================
================================== """

#> standard imports
import os
import sys
import glob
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
import profiles
import newtlens
import modules.priors as priors
import cosmology
import network
from modules.units import u; u = u()


""" #> DECLARATIONS ==================
================================== """

#> broadened priors of the training set, uniform unless noted
RANGES = {'zl':      (0.01, 2.0),     # lens redshift
          'zs':      (0.2,  6.0),     # source redshift
          'logmvir': (11.5, 14.5),    # log10 halo mass [solMass]
          'nsig':    (-4, 4),         # concentration, stellar mass + size offsets [sigma]
          'q':       (0.35, 1.0),     # nfw + hernquist axis ratios
          'theta':   (0, 90),         # nfw position angle [deg]
          'ex':      (0, 0.2),        # ex amplitude
          'offset':  (-1.0, 1.0),     # nfw offset [kpc]
          'a1':      (0, 0.1),        # m=1 amplitude
          'a3':      (-0.1, 0.1),     # m=3 amplitude
          'a4':      (-0.1, 0.1)}     # m=4 amplitude

#> declarations
set_dir   = './modules/andata/train_set/'           # training set chunks (broadened priors)
prior_dir = './modules/andata/prior_set/'           # training set chunks (opus priors)
INPUTS    = ['in_' + f for f in network.FEATURES]   # input columns of the chunks
ER_CUTS   = [2.5, np.inf]                           # einstein-radius cuts of the normalization table [arcsec]


""" #> DRAWS PRIORS ==================
================================== """

#> drawing galaxy parameters from the broadened priors
def draw(n, seed):
    
    #> declarations
    rng = np.random.default_rng(seed)
    R   = RANGES
    uni = lambda key, size=n: rng.uniform(*R[key], size)
    
    #> redshifts + masses
    d = {'zl': uni('zl')}
    d['zs']       = rng.uniform(d['zl'] + R['zs'][0], R['zs'][1])
    d['logmvir']  = uni('logmvir')
    d['c']        = priors.mass_c_rel(10**d['logmvir'], d['zl'], mdef='vir', c_nsig=uni('nsig'))
    d['logmstar'] = np.log10(priors.stellar_mass_fast(10**d['logmvir'], d['zl'], uni('nsig')))
    d['re']       = priors.eff_radius_fast(10**d['logmstar'], d['zl'], uni('nsig'))   # kpc
    
    #> shapes, shear, offset, multipoles
    d |= {'q_nfw':  uni('q'),
          'q_hern': uni('q'),
          't_nfw':  uni('theta'),
          'ex':     uni('ex'),
          't_ex':   rng.uniform(-90, 90, n),
          'dx_nfw': uni('offset'),
          'dy_nfw': uni('offset'),
          'a1':     uni('a1'),
          't_m1':   rng.uniform(-180, 180, n),
          'a3':     uni('a3'),
          't_m3':   rng.uniform(-60, 60, n),
          'a4':     uni('a4'),
          't_m4':   rng.uniform(-45, 45, n)}
    
    return pd.DataFrame(d)


#> galaxy dicts (params.bprofiles), light at the origin
def galaxies(d):
    
    #> template galaxy
    temp  = params.bprofiles(1, seed=0)[0]
    zl    = d['zl'].to_numpy()
    
    #> cosmology
    rhoc  = cosmology.critDensity(zl, cosmo=u.cosmo)                         # solMass/kpc^3
    sigC  = cosmology.sigmaCrit_fast(zl, d['zs'].to_numpy(), cosmo=u.cosmo)  # solMass/kpc^2
    DA    = cosmology.angDist_fast(0*zl, zl, cosmo=u.cosmo)*1e3              # kpc
    delta = cosmology.densityContrast(zl, cosmo=u.cosmo)
    
    #> each galaxy
    out = []
    for i, p in enumerate(d.itertuples()):
        
        #> copy of the template
        b = dict(temp)
        for key, val in temp.items():
            if isinstance(val, list): 
                b[key] = [dict(prof) for prof in val]
        b |= {'zl':      p.zl,
              'zs':      p.zs,
              'rhoc':    rhoc[i],
              'sigCrit': sigC[i],
              'angDist': DA[i]}
        
        #> hernquist
        hern  = b['hern'][0]
        hern |= {'logmass': p.logmstar,
                 'effrad':  p.re,
                 'axisrat': p.q_hern,
                 'theta':   0.0,
                 'x0':      0.0,
                 'y0':      0.0}
        profiles.hern_params(hern)
        
        #> nfw
        nfw  = b['nfw'][0]
        nfw |= {'logmass':       p.logmvir,
                'concentration': p.c,
                'axisrat':       p.q_nfw,
                'theta':         p.t_nfw,
                'x0':            p.dx_nfw*u.arc_rad / DA[i], # kpc --> arcsec
                'y0':            p.dy_nfw*u.arc_rad / DA[i]} # kpc --> arcsec
        profiles.nfw_params(nfw, rhoc[i], delta[i])
        
        #> multipoles
        amps = {1: (p.a1, p.t_m1),
                3: (p.a3, p.t_m3),
                4: (p.a4, p.t_m4)}
        for prof in b['mult']:
            prof |= {'norm':  amps[prof['m']][0],
                     'theta': amps[prof['m']][1]}
            profiles.mult_params(prof, None, hern)
        
        #> shear
        b['ex'] = [{'norm':  p.ex,
                    'theta': p.t_ex,
                    'add':   True}]
        out.append(b)
    
    return out


""" #> CREATING DATA =================
================================== """

#> einstein radius [arcsec] + tangential, quad caustic areas [arcsec^2] along rays
def measures(b, **kwargs):
    
    #> critical curves + caustics
    caus = newtlens.ray_caustics(b, **kwargs)
    out  = {'lens':   False,
            'multi':  caus['multi'], # if ray finds more than one point in cc
            'radial': False,
            'ER':     0.0,
            'A_t':    0.0,
            'A_q':    0.0}
    
    #> no tangential curve --> not a quad
    if caus['tcaus'] is None: return out
    
    #> no radial curve --> no quads
    A_q = 0.0
    if caus['rcaus'] is not None: A_q = newtlens.q_area(caus)
    
    #> areas
    return out | {'lens':   True,
                  'radial': caus['rcaus'] is not None,
                  'ER':     np.sqrt(newtlens.poly_area(caus['tcrit'])/np.pi),  # arcsec
                  'A_t':    newtlens.t_area(caus),                             # arcsec^2
                  'A_q':    A_q}                                               # arcsec^2


#> one chunk of the training set --> parquet
def run_chunk(k, n=10_000, out=set_dir):
    
    #> skipping finished chunks
    os.makedirs(out, exist_ok=True)
    f = os.path.join(out, f'chunk_{k:04d}.parquet')
    if os.path.exists(f): return k, 0.0
    
    #> galaxies, inputs, measures
    srt = time.time()
    d   = draw(n, 1000 + k)                                  # samples priors
    bp  = galaxies(d)                                        # creates bprofiles
    X   = pd.DataFrame(network.features(bp), columns=INPUTS) # input
    Y   = pd.DataFrame([measures(b) for b in bp])            # output
    
    #> saving
    pd.concat([d, X, Y], axis=1).to_parquet(f + '.tmp')
    os.replace(f + '.tmp', f)
    
    return k, time.time() - srt


#> one chunk of galaxies from the opus priors (odd chunks: qso source redshifts) --> parquet
def run_prior_chunk(k, n=10_000, out=prior_dir, test=False):
    
    #> modules
    import evaluate
    
    #> skipping finished chunks (test chunks: other seeds)
    os.makedirs(out, exist_ok=True)
    f = os.path.join(out, f'{"test" if test else "chunk"}_{k:04d}.parquet')
    if os.path.exists(f): return k, 0.0
    
    #> galaxies, inputs, measures
    srt = time.time()
    red = {'red_func': 'qso'} if k % 2 else {}
    bp  = params.bprofiles(n, evaluate.RANGES, seed=(30_000 if test else 20_000) + k, **(evaluate.PRIORS | red))
    d   = pd.DataFrame({'zl':      [b['zl'] for b in bp],
                        'zs':      [b['zs'] for b in bp],
                        'logmvir': [b['nfw'][0]['logmass'] for b in bp]})
    X   = pd.DataFrame(network.features(bp), columns=INPUTS)
    Y   = pd.DataFrame([measures(b) for b in bp])
    
    #> saving
    pd.concat([d, X, Y], axis=1).to_parquet(f + '.tmp')
    os.replace(f + '.tmp', f)
    
    return k, time.time() - srt


#> training set, chunks of n galaxies on a process pool
def make_set(nchunk, n=10_000, workers=None, out=set_dir, prior=False, test=False):
    
    #> declarations
    if workers is None: workers = os.cpu_count() - 2
    print(f'> training set: {nchunk} chunks x {n} galaxies, {workers} workers --> {out}', flush=True)
    
    #> running
    srt  = time.time()
    run  = run_prior_chunk if prior else run_chunk
    args = [range(nchunk), [n]*nchunk, [out]*nchunk] + ([[test]*nchunk] if prior else [])
    with ProcessPoolExecutor(workers) as pool:
        for k, dt in pool.map(run, *args):
            print(f'>   chunk {k} ({dt:.0f} s), {(time.time() - srt)/60:.1f} min', flush=True)
    
    return out


""" #> TRAINING ======================
================================== """

#> training set: strong lenses w/ one tangential crossing per ray, inputs + targets
def load_set(out=set_dir, er_min=0.03, pattern='chunk_*.parquet'):
    
    #> chunks
    files = sorted(glob.glob(os.path.join(out, pattern)))
    d     = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    d.loc[~d['radial'], 'A_q'] = 0.0
    mask  = d['lens'] & ~d['multi'] & (d['ER'] > er_min) & np.isfinite(d['A_q'])
    d     = d[mask].reset_index(drop=True)
    
    #> targets
    X = d[INPUTS].to_numpy()
    Y = np.column_stack((np.log10(d['ER']), np.log10(d['A_q']/d['ER']**2 + network.EPS)))
    
    return d, X, Y


#> pytorch training: adam, mse on scaled targets, 
#  cosine learning-rate decay, best validation weights kept
def fit(X, Y, **kwargs):
    
    #> imports
    import torch
    
    #> kwargs
    hidden   = kwargs.get('hidden', (256,)*6)         # hidden layer sizes
    act      = kwargs.get('act', 'silu')              # hidden activation
    epochs   = kwargs.get('epochs', 50)               # epochs of the learning-rate decay
    batch    = kwargs.get('batch', 1024)              # batch size
    lr       = kwargs.get('lr', 1e-3)                 # starting learning rate
    frac_val = kwargs.get('frac_val', 0.05)           # validation fraction
    seed     = kwargs.get('seed', 0)                  # random seed
    init     = kwargs.get('init', None)               # weights file to continue from
    
    #> device
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'>   device: {dev}', flush=True)
    
    #> validation split + scalings
    torch.manual_seed(seed)
    t     = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    val   = np.random.default_rng(seed).random(len(X)) < frac_val
    scale = {'xm':       X[~val].mean(0),
             'xs':       X[~val].std(0),
             'ym':       Y[~val].mean(0),
             'ys':       Y[~val].std(0),
             'xmin':     X.min(0),
             'xmax':     X.max(0),
             'features': np.array(network.FEATURES),
             'act':      np.array(act)}
    
    #> new network
    model = network.build(X.shape[1], hidden, act)
    
    #> continued network: saved architecture, weights + scalings, training ranges widened
    if init is not None:
        w = network.load(init)
        if list(w['features']) != network.FEATURES: raise ValueError(f'{init} has other input features')
        hidden = [w[k].size for k in sorted(w) if k[0] == 'b'][:-1]
        act    = str(w.get('act', 'relu'))
        model  = network.build(X.shape[1], hidden, act)
        for i, l in enumerate([l for l in model if hasattr(l, 'weight')]):
            l.weight.data = t(w[f'W{i}'].T)
            l.bias.data   = t(w[f'b{i}'])
        scale |= {'xm':   w['xm'],
                  'xs':   w['xs'],
                  'ym':   w['ym'],
                  'ys':   w['ys'],
                  'xmin': np.minimum(scale['xmin'], w['xmin']),
                  'xmax': np.maximum(scale['xmax'], w['xmax']),
                  'act':  np.array(act)}
    
    #> network on the device
    model = model.to(dev)
    
    #> scaled sets
    Xt = t((X[~val] - scale['xm'])/scale['xs']) # training
    Yt = t((Y[~val] - scale['ym'])/scale['ys'])
    Xv = t((X[ val] - scale['xm'])/scale['xs']) # validation
    Yv = t((Y[ val] - scale['ym'])/scale['ys'])
    
    #> optimizer
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    loss  = torch.nn.MSELoss()
    
    #> starting point
    model.eval()
    with torch.no_grad(): best = loss(model(Xv), Yv).item()
    state = {k: v.clone() for k, v in model.state_dict().items()} # copy of weights
    srt   = time.time()
    print(f'>   start: val loss {best:.5f}', flush=True)
    
    #> epochs
    for ep in range(epochs):
        
        #> one pass over shuffled batches
        model.train()
        for idx in torch.randperm(len(Xt), device=dev).split(batch):
            opt.zero_grad()
            l = loss(model(Xt[idx]), Yt[idx])
            l.backward()
            opt.step()
        
        #> validation
        model.eval()
        with torch.no_grad(): lv = loss(model(Xv), Yv).item()
        sched.step()
        
        #> best weights
        if lv < best:
            best  = lv
            state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0: print(f'>   epoch {ep}: val loss {lv:.5f}, lr {opt.param_groups[0]["lr"]:.1e}, {(time.time() - srt)/60:.1f} min', flush=True)
    
    #> best network
    model.load_state_dict(state)
    print(f'> trained in {(time.time() - srt)/60:.1f} min, {ep + 1} epochs, best val loss {best:.5f}', flush=True)
    
    return model, scale


""" #> NORMALIZATION =================
================================== """

#> largest quad areas in (zl, zs) bins for each einstein-radius cut (exact + network values), bins raised to their
#  neighbours, empty bins = largest of the cut --> csv beside the weights
def aref_table(out=prior_dir, loc=network.loc, dzl=0.05, dzs=0.1):
    
    #> modules
    from scipy.ndimage import maximum_filter
    
    #> chunks (training + test)
    files = sorted(glob.glob(os.path.join(out, 'chunk_*.parquet')) + glob.glob(os.path.join(out, 'test_*.parquet')))
    cols  = ['zl', 'zs', 'lens', 'radial', 'ER', 'A_q'] + INPUTS
    
    #> bins
    zle = np.arange(0, 2.5 + dzl, dzl)
    zse = np.arange(0, 7.0 + dzs, dzs)
    A   = np.zeros((len(ER_CUTS), len(zle), len(zse)))
    N   = np.zeros((len(zle), len(zse)))
    
    #> each chunk
    for f in files:
        d     = pd.read_parquet(f, columns=cols)
        ER, Q = network.predict(d[INPUTS].to_numpy(), loc)
        Q_ex  = np.where(d['lens'] & d['radial'] & np.isfinite(d['A_q']), d['A_q'], 0.0)
        i     = np.clip(np.searchsorted(zle, d['zl'], side='right') - 1, 0, len(zle) - 1)
        j     = np.clip(np.searchsorted(zse, d['zs'], side='right') - 1, 0, len(zse) - 1)
        np.add.at(N, (i, j), 1)
        for c, cut in enumerate(ER_CUTS):
            v = np.maximum(np.where(ER < cut, Q, 0.0), np.where(d['ER'] < cut, Q_ex, 0.0))
            np.maximum.at(A[c], (i, j), v)
    
    #> neighbours + empty bins
    rows = []
    for c, cut in enumerate(ER_CUTS):
        Ac = np.where(N > 0, maximum_filter(A[c], size=3, mode='nearest'), A[c].max())
        rows.append(pd.DataFrame({'ER_max':  cut,
                                  'zl_lo':   np.repeat(zle, len(zse)),
                                  'zs_lo':   np.tile(zse, len(zle)),
                                  'A_q_max': Ac.ravel()}))
    
    #> saving
    f = loc.replace('.npz', '_aref.csv')
    pd.concat(rows, ignore_index=True).to_csv(f, index=False)
    network.aref_table.cache_clear()
    print(f'> quad-area normalization: largest {[round(A[c].max(), 3) for c in range(len(ER_CUTS))]} arcsec^2 for ER < {ER_CUTS} --> {f}', flush=True)
    
    return f


#> largest quad areas in (zl, zs, log10 M_vir) bins for each einstein-radius cut (exact + network values), raised to their
#  neighbours, non-decreasing in zs + log10 M_vir, x safety; sparse bins raised to bins twice as wide, sparse wide bins to
#  the largest --> npz beside the weights; test chunks: quad areas above it
def env_table(out=prior_dir, loc=network.loc, dzl=0.1, dzs=0.2, dlm=0.25, safety=1.3, nmin=100):
    
    #> modules
    from scipy.ndimage import maximum_filter
    
    #> chunks (training), bins (fine + twice as wide)
    files  = sorted(glob.glob(os.path.join(out, 'chunk_*.parquet')))
    cols   = ['zl', 'zs', 'logmvir', 'lens', 'radial', 'ER', 'A_q'] + INPUTS
    fine   = (np.arange(0, 3.0 + dzl/2, dzl), np.arange(0, 5.0 + dzs/2, dzs), np.arange(11.5, 14.5 + dlm/2, dlm))
    levels = [fine, tuple(e[::2] for e in fine)]
    shapes = [tuple(len(e) - 1 for e in edges) for edges in levels]
    A      = [np.zeros((len(ER_CUTS),) + s) for s in shapes]
    N      = [np.zeros(s) for s in shapes]
    
    #> largest quad areas + galaxies in each bin
    for f in files:
        d     = pd.read_parquet(f, columns=cols)
        ER, Q = network.predict(d[INPUTS].to_numpy(), loc)
        Q_ex  = np.where(d['lens'] & d['radial'] & np.isfinite(d['A_q']), d['A_q'], 0.0)
        for i, edges in enumerate(levels):
            b = network.env_bins(d['zl'].to_numpy(), d['zs'].to_numpy(), d['logmvir'].to_numpy(), edges)
            np.add.at(N[i], b, 1)
            for c, cut in enumerate(ER_CUTS):
                v = np.maximum(np.where(ER < cut, Q, 0.0), np.where(d['ER'] < cut, Q_ex, 0.0))
                np.maximum.at(A[i][c], b, v)
    
    #> neighbours, non-decreasing in zs + log10 M_vir, safety factor, empty bins = largest
    for i in range(len(levels)):
        for c in range(len(ER_CUTS)):
            E       = maximum_filter(A[i][c], size=3, mode='nearest')
            E       = safety*np.maximum.accumulate(np.maximum.accumulate(E, axis=2), axis=1)
            A[i][c] = np.where(N[i] > 0, E, E.max())
    
    #> sparse bins: fine bins raised to their wide bin, sparse wide bins to the largest
    up = np.ix_(*[np.minimum(np.arange(n)//2, m - 1) for n, m in zip(shapes[0], shapes[1])])
    E  = np.zeros_like(A[0])
    for c in range(len(ER_CUTS)):
        wide = np.where(N[1] < nmin, A[1][c].max(), A[1][c])
        E[c] = np.where(N[0] < nmin, np.maximum(A[0][c], wide[up]), A[0][c])
    
    #> saving
    f = loc.replace('.npz', '_env.npz')
    np.savez(f, zl_edges=fine[0], zs_edges=fine[1], logM_edges=fine[2], ER_cuts=np.array(ER_CUTS), E=E)
    network.envelope.cache_clear()
    print(f'> quad-area envelope: largest {[round(E[c].max(), 3) for c in range(len(ER_CUTS))]} arcsec^2 for ER < {ER_CUTS} --> {f}', flush=True)
    
    #> test chunks: network quad areas (0.15 <= ER < cut) above the envelope
    for c, cut in enumerate(ER_CUTS):
        v, Et = [], []
        for t in sorted(glob.glob(os.path.join(out, 'test_*.parquet'))):
            d     = pd.read_parquet(t, columns=cols)
            ER, Q = network.predict(d[INPUTS].to_numpy(), loc)
            v.append(np.where((ER >= 0.15) & (ER < cut), Q, 0.0))
            Et.append(network.envelope_at(d['zl'].to_numpy(), d['zs'].to_numpy(), d['logmvir'].to_numpy(), network.envelope(loc, cut)))
        v, Et = np.concatenate(v), np.concatenate(Et)
        print(f'>   test chunks, ER < {cut}: {np.sum(v > Et)} of {np.sum(v > 0)} lenses above it, weight lost {np.sum(np.maximum(v - Et, 0))/np.sum(v):.1e}', flush=True)
    
    return f


""" #> FUNCTION ======================
================================== """

#> builds the training set and trains the network
def function(**kwargs):
    
    #> kwargs
    nchunk  = kwargs.get('nchunk', 100)              # chunks of the training set
    nper    = kwargs.get('nper', 10_000)            # galaxies per chunk
    workers = kwargs.get('workers', None)           # number of processes
    prior   = kwargs.get('prior', False)            # training set from the opus priors
    ntest   = kwargs.get('ntest', 2)                # held-out test chunks (opus priors)
    out     = kwargs.get('out', prior_dir if prior else set_dir) # training set folder
    loc     = kwargs.get('loc', network.loc)        # weights file
    new     = kwargs.get('new', False)              # new weights instead of continuing
    
    #> new weights never overwrite a weights file
    if new and os.path.exists(loc): raise FileExistsError(f'{loc} exists: give the new weights another name (--weights)')
    
    #> normalization + envelope tables only
    if kwargs.get('aref_only', False): return aref_table(out, loc), env_table(out, loc)
    
    #> training set (+ test chunks)
    if not kwargs.get('fit_only', False):
        make_set(nchunk, nper, workers, out, prior)
        if prior and ntest: make_set(ntest, nper, workers, out, prior, test=True)
    if kwargs.get('set_only', False): return None
    
    #> training: continued from the weights file if it exists, unless new
    d, X, Y = load_set(out)
    init    = None if new or not os.path.exists(loc) else loc
    print(f'> {len(d)} galaxies in the training set, ' + (f'continuing from {init}' if init else 'new weights'), flush=True)
    model, scale = fit(X, Y, **kwargs | {'init': init})
    
    #> saving
    print(f'> saved {network.save(model, scale, loc)}')
    
    #> normalization + envelope tables
    if prior: aref_table(out, loc)
    if prior: env_table(out, loc)
    
    return model


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':

    #> usage, from the opus folder
    #>   conda activate andata
    #>   python modules/andata/train.py --nchunk 1      # 10,000 galaxies, new andata.npz
    #>   python modules/andata/evaluate.py
    #>   python modules/andata/train.py --nchunk 10     # adds chunks 1-9, continues andata.npz
    #>   python modules/andata/train.py --prior --nchunk 500 --workers 8 --weights andata_6x256_prior # opus priors

    #> name
    print('> '+os.path.basename(__file__),'\n')

    #> arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--nchunk',  type=int, default=100)
    parser.add_argument('--nper',    type=int, default=10_000)
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--hidden',  type=str, default='256,256,256,256,256,256')
    parser.add_argument('--epochs',  type=int, default=50)
    parser.add_argument('--act',     type=str, default='silu')              # hidden activation: silu or relu
    parser.add_argument('--set-only', action='store_true')                  # training set only
    parser.add_argument('--fit-only', action='store_true')                  # trains on the existing set
    parser.add_argument('--weights', type=str, default='andata')            # weights file name
    parser.add_argument('--new', action='store_true')                       # new weights (under a new --weights name)
    parser.add_argument('--prior', action='store_true')                     # training set from the opus priors
    parser.add_argument('--ntest', type=int, default=2)                     # held-out test chunks (opus priors)
    parser.add_argument('--aref-only', action='store_true')                 # normalization + envelope tables only
    args = parser.parse_args()

    #> running
    function(nchunk=args.nchunk, nper=args.nper, workers=args.workers, epochs=args.epochs, set_only=args.set_only,
             fit_only=args.fit_only, hidden=tuple(int(h) for h in args.hidden.split(',')),
             loc=os.path.join(os.path.dirname(network.loc), args.weights + '.npz'), new=args.new, act=args.act,
             prior=args.prior, ntest=args.ntest, aref_only=args.aref_only)

    # end
# thank
