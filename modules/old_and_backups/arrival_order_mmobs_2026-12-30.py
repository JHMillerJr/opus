#> name: mmobs.py
#> author: John Miller Jr
#> descrp: lens observables for mismatch quads

""" #> IMPORTS =======================
================================== """

#> standard imports
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#> adding opus path
sys.path.insert(0, '../arrival_order/')

#> modules
import plot
import load
import analyze
from modules.units import u; u=u()

#> keys
global keys
LABELS = {'t12':     r'$\mathbf{\theta_{12}}$', 
          't23':     r'$\mathbf{\theta_{23}}$', 
          't34':     r'$\mathbf{\theta_{34}}$',
          'd2/d1':   r'$\mathbf{d_2/d_1}$', 
          'd3/d1':   r'$\mathbf{d_3/d_1}$', 
          'd4/d1':   r'$\mathbf{d_4/d_1}$',
          'dt23':    r'$\Delta\theta_{23}$', 
          'dt1':     r'$\mathbf{\Delta\theta_{1}=\theta_{12}-\theta_{34}}$', 
          'dt2_t12': r'$\mathbf{\Delta\theta_{2}^{12}=\theta_{12}-2\theta_{23}}$',
          'dt2_t34': r'$\mathbf{\Delta\theta_{2}^{34}=\theta_{34}-2\theta_{23}}$'}


""" #> LOADING DATA ==================
================================== """

#> loads data
def load_data(dirPath, **kwargs):
    
    #> imports
    import glob
    import order
    import modules.parse as parse
    import modules.error as error
    import modules.geometry as geometry
    
    #> unpacking kwargs
    observables = kwargs.get('observables', ['t12', 't23', 't34', 'd2/d1', 'd3/d1', 'd4/d1', 'dt23'])
    keys        = kwargs.get('keys', [])
    verbose     = kwargs.get('verbose', False)
    
    #> bin folder --> data folder
    if len(glob.glob(os.path.join(dirPath, '*.npy'))) == 0:
        subDirs = sorted(d for d in glob.glob(os.path.join(dirPath, '*')) if os.path.isdir(d))
        if len(subDirs) != 1: error.phrase(f'{dirPath} should hold one data folder, found {len(subDirs)}')
        dirPath = subDirs[0]
    
    #> loading data
    data = parse.load(dirPath, verbose=verbose)
    
    #> keeping quads
    quad = (np.asarray(data['nims']) == 5)
    ims  = data['images'][quad][:,:5]
    srcs = data['srcs'][quad]
    
    #> morphological order
    mims = order.morph_order(ims)
    
    #> observables
    obs = geometry.quad_obs(mims, observables)
    df  = pd.DataFrame(obs, columns=observables)
    
    #> sources
    df['xs'] = srcs[:,0]
    df['ys'] = srcs[:,1]
    
    #> additional keys
    for key in keys: 
        df[key] = data[key][quad]
    
    #> checking for nans
    if df.isna().any().any(): error.phrase(f'NAN found while trying to load {dirPath}!')
    
    return df, data


""" #> LENS OBS MASKS ================
================================== """

#> applying criteria
def getCriteria(df):
    
    #> cross / cusp
    df['dt1'] = (df['t12'] - df['t34'])
    
    #> fold / cusp
    df['dt2_t12'] = (df['t12'] - 2 * df['t23'])
    df['dt2_t34'] = (df['t34'] - 2 * df['t23'])
    df['dt2_max'] = np.maximum(df['dt2_t12'], df['dt2_t34'])
    
    return df

#> applys masks 
def applyMasks(df):
    
    #> gets criteria
    df = getCriteria(df)
    
    # cross_mask = ( (df['dt1'].abs() <= 20.0) & (df['dt2_t12'].abs() <= 20.0) )
    # fold_mask  = ( (df['dt1'].abs() <= 1000.0) & (df['dt2_t12'].abs() >= 30.0) )
    # major_cusp_mask = ( (df['t12'] < 120.0))
    # minor_cusp_mask = ( (df['t34'] < 120.0))

    #> gets masks
    lim_dt1 = 40.0
    lim_dt2_t1 = 30.0
    lim_dt2_t2 = 50.0
    masks = {'F':  (df['t23'] < 50.0) & (df['dt2_t12'].abs() > lim_dt2_t1) & (df['dt2_t34'].abs() > lim_dt2_t1),
             'EC': (df['t23'] > 65.0),
             #'A' : (df['t23'] > 65.0) & (df['t23'] < 70.0),
             'CM': (df['dt1'].abs() >= lim_dt1) & (df['dt2_t12'].abs() <= lim_dt2_t1) & (df['dt2_t34'].abs() >= lim_dt2_t2),
             'Cm': (df['dt1'].abs() >= lim_dt1) & (df['dt2_t34'].abs() <= lim_dt2_t1) & (df['dt2_t12'].abs() >= lim_dt2_t2),}
    
    #> initializes list of configs
    df['algo_list'] = [[] for _ in range(len(df))]

    #> applys masks
    for label, mask in masks.items():
        df.loc[mask, 'algo_list'] = df.loc[mask, 'algo_list'].apply(lambda x: x + [label])

    #> combine list to single type string
    df['algo'] = df['algo_list'].apply(lambda x: '/'.join(x) if len(x) > 0 else 'A')

    return df

""" #> ANALYZING  ====================
================================== """

#> returns the lensing observables of mock mismatches
def measure_mock_mmObs(mockFile, **kwargs):
    
    #> loading data
    df, data = load_data(mockFile, keys=['order_match'])
    
    #> getting & applying critera
    df = applyMasks(df)
    
    #> unpacking kwargs
    keys = kwargs.get('keys', list(LABELS.keys()))
    
    #> mismatch rate
    plot_mm_rate(df, keys, bins=20, outFile='./figures/mm_rate.png')
    
    #> declarations
    mm_mask = df['order_match'] == 0.0
    
    #> getting stats of matches and mismatches
    dfm  = df.loc[~mm_mask, keys].describe().T
    dfmm = df.loc[mm_mask, keys].describe().T
    
    print(dfm)
    
    print(dfmm)
    
    return dfm, dfmm


""" #> MISMATCH RATE =================
================================== """

#> mismatch fraction in bins of one key
def mm_rate(df, key, **kwargs):
    
    #> unpacking kwargs
    bins = kwargs.get('bins', 10)   # number of bins
    
    #> declarations
    mm_mask = (df['order_match'] == 0.0)
    
    #> equal-count bins
    edges = np.quantile(df[key], np.linspace(0, 1, bins+1))
    edges = np.unique(edges)
    idx   = pd.cut(df[key], edges, include_lowest=True)
    
    #> counts per bin
    num    = mm_mask.groupby(idx, observed=False).size()
    num_mm = mm_mask.groupby(idx, observed=False).sum()
    
    #> mismatch fraction
    frac = num_mm / num
    err  = np.sqrt(frac*(1 - frac) / num) # binomial error
    
    #> bin centers
    center = df[key].groupby(idx, observed=False).median()
    
    #> collecting
    rate = pd.DataFrame({'center': center.to_numpy(),
                         'num':    num.to_numpy(),
                         'num_mm': num_mm.to_numpy(),
                         'frac':   frac.to_numpy(),
                         'err':    err.to_numpy()})
    
    return rate

#> mismatch fraction vs each key
def plot_mm_rate(df, keys, **kwargs):
    
    #> unpacking kwargs
    bins    = kwargs.get('bins', 10)        # number of bins
    ncols   = kwargs.get('ncols', 3)        # panels per row
    outFile = kwargs.get('outFile', None)   # saved figure name
    
    #> declarations
    f_all = (df['order_match'] == 0.0).mean()
    nrows = int(np.ceil(len(keys) / ncols))
    
    #> initializing plot
    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4*nrows), squeeze=False)
    
    #> plotting
    for i, ax in enumerate(axes.flat):
        
        #> empty panels
        if i >= len(keys): ax.axis('off'); continue
        
        #> mismatch fraction
        rate = mm_rate(df, keys[i], bins=bins)
        
        #> plotting
        ax.errorbar(rate['center'], 100*rate['frac'], yerr=100*rate['err'], fmt='o-', c='k', capsize=3)
        ax.axhline(100*f_all, c='r', ls=':')
        
        #> labels
        ax.set_xlabel(LABELS[keys[i]])
        if i % ncols == 0: ax.set_ylabel(r'$f_{\rm mm}$ [%]')
        ax.grid(ls=':', alpha=0.5)
    
    #> saving
    plt.tight_layout()
    if outFile is not None: plt.savefig(outFile, bbox_inches='tight', dpi=200)
    plt.show()
    plt.close()
    
    return


""" #> PLOT ==========================
================================== """

#> plots the mismatches
def plot_mm(mockFile, key1, key2, **kwargs):
    
    #> loading data
    df, data = load_data(mockFile, keys=['order_match'])
    
    #> getting & applying critera
    df = applyMasks(df)
    
    #> declarations
    mm_mask = df['order_match'] == 0.0

    #> initializing plot
    fig, ax = plt.subplots(1,1, figsize=(6,6))
    plot.styleAx(ax, xlabel=LABELS[key1], ylabel=LABELS[key2])
    
    ax.scatter(df[~mm_mask][key1], df[~mm_mask][key2], c='k', s=10, marker='.', alpha=0.01)
    ax.scatter(df[mm_mask][key1], df[mm_mask][key2], c='r', s=10, alpha=1.0)
    
    # ax.set_ylim(-5, 3)
    
    print(mockFile)
    # plot.finish(fig, outFile=f'mmobs_mockFile', loc='../arrival_order/figures/')
    
    return

#> plot mm for all
def plot_mm_all(dataDir, key1, key2, **kwargs):
    
    #> loading run info
    run = load.load_run(dataDir)
    
    


""" #> MAIN FUNCTION =================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    print('> '+os.path.basename(__file__))
    
    #> files
    dataDir = '../arrival_order/data/increment_q0.7/'
    name    = 'nfw_x0/26112916513704_bin18_0.08105'
    name    = 'nfw_y0/26112916542709_bin18_0.08105'
    mockFile = dataDir + name
    
    #> measuring lens obs of mock mm
    measure_mock_mmObs(mockFile)
    
    #> plotting
    key1 = 'dt2_t12'
    key2 = 'dt2_t34'
    plot_mm(mockFile, key1, key2)
    
    plot_mm_all(dataDir, key1, key2)
    
    # end
# thank
