#> name: train.py
#> author: John Miller Jr
#> descrp: trains andata: a training set of galaxies from broadened priors, their einstein radii + caustic areas
#>         along rays, then the network (pytorch), continued from its saved weights unless new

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
import priors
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
set_dir = './modules/andata/train_set/'           # training set chunks
INPUTS  = ['in_' + f for f in network.FEATURES]   # input columns of the chunks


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


#> training set, chunks of n galaxies on a process pool
def make_set(nchunk, n=10_000, workers=None, out=set_dir):
    
    #> declarations
    if workers is None: workers = os.cpu_count() - 2
    print(f'> training set: {nchunk} chunks x {n} galaxies, {workers} workers --> {out}', flush=True)
    
    #> running
    srt = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for k, dt in pool.map(run_chunk, range(nchunk), [n]*nchunk, [out]*nchunk):
            print(f'>   chunk {k} ({dt:.0f} s), {(time.time() - srt)/60:.1f} min', flush=True)
    
    return out


""" #> TRAINING ======================
================================== """

#> training set: strong lenses w/ one tangential crossing per ray, inputs + targets
def load_set(out=set_dir, er_min=0.03):
    
    #> chunks
    files = sorted(glob.glob(os.path.join(out, 'chunk_*.parquet')))
    d     = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    d.loc[~d['radial'], 'A_q'] = 0.0
    mask  = d['lens'] & ~d['multi'] & (d['ER'] > er_min) & np.isfinite(d['A_q'])
    d     = d[mask].reset_index(drop=True)
    
    #> targets
    X = d[INPUTS].to_numpy()
    Y = np.column_stack((np.log10(d['ER']), np.log10(d['A_q']/d['ER']**2 + network.EPS)))
    
    return d, X, Y


#> pytorch training: adam, mse on scaled targets, 
#  learning rate cut on plateaus, best validation weights kept
def fit(X, Y, **kwargs):
    
    #> imports
    import torch
    
    #> kwargs
    hidden   = kwargs.get('hidden', (128, 128, 128))  # hidden layer sizes
    epochs   = kwargs.get('epochs', 200)              # max epochs
    batch    = kwargs.get('batch', 1024)              # batch size
    lr       = kwargs.get('lr', 1e-3)                 # starting learning rate
    patience = kwargs.get('patience', 12)             # epochs w/o improvement before stopping
    frac_val = kwargs.get('frac_val', 0.05)           # validation fraction
    seed     = kwargs.get('seed', 0)                  # random seed
    init     = kwargs.get('init', None)               # weights file to continue from
    alpha    = kwargs.get('alpha', 0.0)               # A_q weight exponent of the loss
    
    #> validation split + scalings
    torch.manual_seed(seed)
    t     = lambda a: torch.tensor(a, dtype=torch.float32)
    val   = np.random.default_rng(seed).random(len(X)) < frac_val
    scale = {'xm':       X[~val].mean(0),
             'xs':       X[~val].std(0),
             'ym':       Y[~val].mean(0),
             'ys':       Y[~val].std(0),
             'xmin':     X.min(0),
             'xmax':     X.max(0),
             'features': np.array(network.FEATURES)}
    
    #> new network
    model = network.build(X.shape[1], hidden)
    
    #> continued network: saved architecture, weights + scalings, training ranges widened
    if init is not None:
        w = network.load(init)
        if list(w['features']) != network.FEATURES: raise ValueError(f'{init} has other input features')
        hidden = [w[k].size for k in sorted(w) if k[0] == 'b'][:-1]
        model  = network.build(X.shape[1], hidden)
        for i, l in enumerate([l for l in model if hasattr(l, 'weight')]):
            l.weight.data = t(w[f'W{i}'].T)
            l.bias.data   = t(w[f'b{i}'])
        scale |= {'xm':   w['xm'],
                  'xs':   w['xs'],
                  'ym':   w['ym'],
                  'ys':   w['ys'],
                  'xmin': np.minimum(scale['xmin'], w['xmin']),
                  'xmax': np.maximum(scale['xmax'], w['xmax'])}
    
    #> scaled sets
    Xt = t((X[~val] - scale['xm'])/scale['xs']) # training
    Yt = t((Y[~val] - scale['ym'])/scale['ys'])
    Xv = t((X[ val] - scale['xm'])/scale['xs']) # validation
    Yv = t((Y[ val] - scale['ym'])/scale['ys'])
    
    #> loss weights of the A_q term: A_q^alpha, floored
    A_q = np.clip(10**Y[:,1] - network.EPS, 0, None)*10**(2*Y[:,0])  # arcsec^2
    w   = np.maximum(A_q**alpha/np.mean(A_q**alpha), 1e-3)
    Wt  = t(w[~val])
    Wv  = t(w[ val])
    
    #> optimizer
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.3, patience=4)
    loss  = lambda p, y, w: 0.5*(((p[:,0] - y[:,0])**2).mean() + (w*(p[:,1] - y[:,1])**2).sum()/w.sum())
    
    #> starting point
    model.eval()
    with torch.no_grad(): best = loss(model(Xv), Yv, Wv).item()
    state = {k: v.clone() for k, v in model.state_dict().items()} # copy of weights
    wait  = 0
    srt   = time.time()
    print(f'>   start: val loss {best:.5f}', flush=True)
    
    #> epochs
    for ep in range(epochs):
        
        #> one pass over shuffled batches
        model.train()
        for idx in torch.randperm(len(Xt)).split(batch):
            opt.zero_grad()
            l = loss(model(Xt[idx]), Yt[idx], Wt[idx])
            l.backward()
            opt.step()
        
        #> validation
        model.eval()
        with torch.no_grad(): lv = loss(model(Xv), Yv, Wv).item()
        sched.step(lv)
        
        #> best weights + early stopping
        if lv < best:
            best  = lv
            wait  = 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else: wait += 1
        if ep % 5 == 0: print(f'>   epoch {ep}: val loss {lv:.5f}, lr {opt.param_groups[0]["lr"]:.1e}, {(time.time() - srt)/60:.1f} min', flush=True)
        if wait >= patience: break
    
    #> best network
    model.load_state_dict(state)
    print(f'> trained in {(time.time() - srt)/60:.1f} min, {ep + 1} epochs, best val loss {best:.5f}', flush=True)
    
    return model, scale


""" #> FUNCTION ======================
================================== """

#> builds the training set and trains the network
def function(**kwargs):
    
    #> kwargs
    nchunk  = kwargs.get('nchunk', 100)              # chunks of the training set
    nper    = kwargs.get('nper', 10_000)            # galaxies per chunk
    workers = kwargs.get('workers', None)           # number of processes
    out     = kwargs.get('out', set_dir)            # training set folder
    loc     = kwargs.get('loc', network.loc)        # weights file
    new     = kwargs.get('new', False)              # new weights instead of continuing
    
    #> new weights never overwrite a weights file
    if new and os.path.exists(loc): raise FileExistsError(f'{loc} exists: give the new weights another name (--weights)')
    
    #> training set
    if not kwargs.get('fit_only', False): make_set(nchunk, nper, workers, out)
    if kwargs.get('set_only', False): return None
    
    #> training: continued from the weights file if it exists, unless new
    d, X, Y = load_set(out)
    init    = None if new or not os.path.exists(loc) else loc
    print(f'> {len(d)} galaxies in the training set, ' + (f'continuing from {init}' if init else 'new weights'), flush=True)
    model, scale = fit(X, Y, **kwargs | {'init': init})
    
    #> saving
    print(f'> saved {network.save(model, scale, loc)}')
    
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

    #> name
    print('> '+os.path.basename(__file__),'\n')

    #> arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--nchunk',  type=int, default=100)
    parser.add_argument('--nper',    type=int, default=10_000)
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--hidden',  type=str, default='128,128,128')
    parser.add_argument('--epochs',  type=int, default=200)
    parser.add_argument('--set-only', action='store_true')                  # training set only
    parser.add_argument('--fit-only', action='store_true')                  # trains on the existing set
    parser.add_argument('--weights', type=str, default='andata')            # weights file name
    parser.add_argument('--new', action='store_true')                       # new weights (under a new --weights name)
    parser.add_argument('--alpha', type=float, default=0.0)                 # A_q weight exponent of the loss
    args = parser.parse_args()

    #> running
    function(nchunk=args.nchunk, nper=args.nper, workers=args.workers, epochs=args.epochs, set_only=args.set_only,
             fit_only=args.fit_only, hidden=tuple(int(h) for h in args.hidden.split(',')),
             loc=os.path.join(os.path.dirname(network.loc), args.weights + '.npz'), new=args.new, alpha=args.alpha)

    # end
# thank
