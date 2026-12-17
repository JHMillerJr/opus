#> name: lookup.py
#> author: John Miller Jr
#> descrp: scrapes the newt look-up tables (priors/genlookup_newt.py) for quick prior draws: einstein radius, pixel scale,
#>         and quad probability, w/ the axis-ratio corrections of priors/calib_qfactor.py (old versions: pastlens/oldlookup.py)

""" #> IMPORTS =======================
================================== """

#> standard imports
import os
import sys
import json
import numpy as np
import pandas as pd

#> caching
from functools import lru_cache

#> numba (optional)
try:    from numba import njit
except ImportError: njit = lambda **kwargs: (lambda f: f)
from itertools import product

#> adding dir to sys paths
sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.dirname(os.path.dirname(__file__)))


""" #> DECLARATIONS ==================
================================== """

#> look-up tables for each halo mass definition (priors/genlookup_newt.py)
lookup_locs_newt = {'vir':  './priors/newt_tables_cvir/',              # nfw w/ delta_vir, c_vir
                    '200c': './priors/newt_tables_c200/'}              # nfw w/ delta = 200, c_200
gridFile         = 'lookup_grid_newt.json'                             # grid metadata

#> axis-ratio corrections (priors/calib_qfactor.py); the tables are made at q_ref = 0.85
qfactor_loc = './priors/qfactor.json'

#> grid axes (table rows: izs, then logmvir, mstar_nsig, re_nsig)
gridKeys = ['zl', 'zs', 'logmvir', 'mstar_nsig', 're_nsig']

#> galaxy columns used for the look-up (same order as gridKeys)
galCols = ['zl', 'zs', 'log10_M_vir', 'mstar_nsig', 're_nsig']

#> interpolated table values
valCols = ['ER', 'q_area', 'q_area_max', 'r_area', 't_area']


""" #> TABLE LOCATION ================
================================== """

#> true if a newt table folder is finished (metadata + every zl table)
def complete_newt(loc):

    #> metadata
    meta = os.path.join(loc, gridFile)
    if not os.path.isfile(meta): return False
    with open(meta) as f: zls = json.load(f)['zl_grid']

    #> every zl table
    return all(os.path.isfile(table_file(loc, zl)) for zl in zls)


#> look-up directory for a halo mass definition
@lru_cache(maxsize=None)
def lookup_dir_newt(mdef='vir'):

    #> imports
    import modules.error as error

    #> checking mdef
    if mdef not in lookup_locs_newt:
        error.phrase(f"mdef={mdef} not understood. Please use 'vir' or '200c'")

    #> checking tables
    if not complete_newt(lookup_locs_newt[mdef]):
        error.phrase(f'newt look-up tables for mdef={mdef} not finished in {lookup_locs_newt[mdef]}. Run priors/genlookup_newt.py --mdef {mdef}')

    return lookup_locs_newt[mdef]


#> file of one zl table
def table_file(loc, zl):
    return os.path.join(loc, f'model_zl_{zl:.2f}.parquet')


""" #> LOADING =======================
================================== """

#> loads newt look-up bins
@lru_cache(maxsize=None)
def load_lookup_grid_newt(loc=lookup_locs_newt['vir']):

    #> loading metadata
    with open(os.path.join(loc, gridFile)) as f: meta = json.load(f)

    return {key: np.asarray(meta[f'{key}_grid']) for key in gridKeys}


#> largest quad area w/ ER <= max_er @ each zs [arcsec^2]
def quad_area_max(df, max_er=2.4):

    #> declarations
    q_area_max = pd.Series(np.nan, index=df.index)

    #> each zs
    for izs in df['izs'].unique():
        mask = (df['izs'] == int(izs) ) & (df['ER'] <= max_er) # mask @ zs
        q_area_max[df['izs'] == izs] = df.loc[mask,'q_area'].max()

    return q_area_max


#> loads one zl look-up table (ER, q_area, q_area_max, r_area, t_area)
@lru_cache(maxsize=None)
def load_model_table_newt(izl, loc=lookup_locs_newt['vir'], max_er=2.4):

    #> lens redshift
    zl = load_lookup_grid_newt(loc)['zl'][izl]

    #> loading needed columns
    df = pd.read_parquet(table_file(loc, zl), columns=['izs','ER','q_area','r_area','t_area'])

    #> normalization
    df['q_area_max'] = quad_area_max(df, max_er)

    return df[valCols].to_numpy()


""" #> AXIS-RATIO CORRECTIONS ========
================================== """

#> axes padded into one array + their sizes (for interp_grid)
def pack_axes(axes):
    sizes = np.array([len(a) for a in axes])
    nodes = np.zeros((len(axes), sizes.max()))
    for k, a in enumerate(axes): nodes[k,:len(a)] = a
    return nodes, sizes


#> multilinear interpolation of vals (nodes in c order, one column per quantity) at pts, clipped to the grid
@njit(cache=True)
def interp_grid(nodes, sizes, vals, pts):
    
    #> declarations
    n, d = pts.shape
    out  = np.zeros((n, vals.shape[1]))
    lo   = np.zeros(d, np.int64)
    t    = np.zeros(d)
    
    #> strides of the flattened grid
    stride = np.ones(d, np.int64)
    for k in range(d - 2, -1, -1): stride[k] = stride[k+1]*sizes[k+1]
    
    #> each point
    for i in range(n):
        
        #> lower node + fraction on each axis
        for k in range(d):
            x     = min(max(pts[i,k], nodes[k,0]), nodes[k,sizes[k]-1])
            lo[k] = min(np.searchsorted(nodes[k,:sizes[k]], x, side='right') - 1, sizes[k] - 2)
            t[k]  = (x - nodes[k,lo[k]]) / (nodes[k,lo[k]+1] - nodes[k,lo[k]])
        
        #> weighted sum over the 2^d corners
        for c in range(2**d):
            w, idx = 1.0, 0
            for k in range(d):
                b    = (c >> k) & 1
                w   *= t[k] if b else 1.0 - t[k]
                idx += (lo[k] + b)*stride[k]
            if w == 0: continue
            for m in range(vals.shape[1]): out[i,m] += w*vals[idx,m]
    
    return out


#> shear angle from the light major axis, folded to [0, 90] deg
def fold_angle(tg): return np.abs((np.asarray(tg, dtype=float) + 90) % 180 - 90)


#> loads the f(q_n, q_h, g, tg, log10 rho) fits
@lru_cache(maxsize=None)
def load_qfactor(loc=qfactor_loc):

    #> fits
    with open(loc) as f: fit = json.load(f)
    axes = [np.asarray(fit[k], dtype=float) for k in ['q', 'q', 'g', 'tg', 'lrho']]
    f_q  = np.asarray(fit['f_q_area'])

    return {'q':        axes[0],
            'g':        axes[2],
            'tg':       axes[3],
            'lrho':     axes[4],
            'f_q_grid': f_q,                                                   # f_q_area at the nodes
            'grid':     pack_axes(axes),                                       # padded axes + sizes
            'vals':     np.column_stack((np.ravel(fit['f_ER']), f_q.ravel()))} # f_ER, f_q_area at the nodes


#> f_ER, f_q_area at axis ratios q_n (nfw), q_h (hernquist), shear g at angle tg [deg] from the light major axis and rho = r_area/t_area (at q_ref)
def q_factors(q_n, q_h, rho, g=0.0, tg=0.0, loc=qfactor_loc):

    #> fits
    qf = load_qfactor(loc)

    #> points (clipped to the calibrated range in interp_grid)
    pts = np.column_stack(np.broadcast_arrays(q_n, q_h, g, fold_angle(tg), np.log10(rho))).astype(float)
    f   = interp_grid(*qf['grid'], qf['vals'], pts)

    return f[:,0], f[:,1]


#> largest f_q_area at axis ratios >= q (every shear and rho), so p_quad <= 1 for every galaxy
def q_factor_max(q, loc=qfactor_loc):

    #> fits
    qf = load_qfactor(loc)
    i  = max(np.searchsorted(qf['q'], q, side='right') - 1, 0)

    #> largest node (the interpolation never exceeds its nodes)
    f_q = qf['f_q_grid'][i:, i:]

    return float(np.nanmax(f_q))


#> corrected ER [arcsec], q_area + q_area_max [arcsec^2] for the galaxies' axis ratios + shear
def q_correct(vals, q_n, q_h, q_min=None, g=0.0, tg=0.0):

    #> unpacking
    ER, q_area, q_area_max, r_area, t_area = vals.T

    #> rho = r_area/t_area (at q_ref)
    rho = np.divide(r_area, t_area, out=np.ones_like(t_area), where=t_area > 0)

    #> corrections (nan rho = failed table point w/ nan ER --> stays nan, rejected by selection)
    ok        = np.isfinite(rho)
    f_ER, f_q = np.full_like(rho, np.nan), np.full_like(rho, np.nan)
    g, tg     = np.broadcast_to(g, rho.shape), np.broadcast_to(tg, rho.shape)
    if ok.any(): f_ER[ok], f_q[ok] = q_factors(q_n[ok], q_h[ok], rho[ok], g[ok], tg[ok])
    q_low     = load_qfactor()['q'][0] if q_min is None else q_min

    return ER*f_ER, q_area*f_q, q_area_max*q_factor_max(q_low)


""" #> INTERPOLATION =================
================================== """

#> grid indices and weights
def _grid_newt(x, grid, interp=True):

    #> below grid
    if x <= grid[0]:
        return ((0,1.0),)

    #> above grid
    if x >= grid[-1]:
        return ((len(grid)-1,1.0),)

    #> surrounding bins
    i1 = np.searchsorted(grid,x)
    i0 = i1-1

    #> nearest
    if not interp:

        if x-grid[i0] <= grid[i1]-x:
            return ((i0,1.0),)

        return ((i1,1.0),)

    #> interpolation
    w = (x-grid[i0])/(grid[i1]-grid[i0])

    return ((i0,1-w),(i1,w))


#> interpolation flags per axis (zl, zs nearest; masses + sizes interpolated)
def interp_flags(**kwargs):
    return {'zl':         kwargs.get('interp_zl',    False),
            'zs':         kwargs.get('interp_zs',    False),
            'logmvir':    kwargs.get('interp_mvir',  True),
            'mstar_nsig': kwargs.get('interp_mstar', True),
            're_nsig':    kwargs.get('interp_re',    True)}


#> interpolated table values of one galaxy
def interp_galaxy(galaxy, bins, flags, loc, max_er=2.4):

    #> dimensions
    nmvir  = len(bins['logmvir'])
    nmstar = len(bins['mstar_nsig'])
    nre    = len(bins['re_nsig'])

    #> indices and weights per axis
    inds = [_grid_newt(x, bins[key], flags[key]) for x, key in zip(galaxy, gridKeys)]

    #> surrounding points
    val = np.zeros(len(valCols))
    for (izl,wz),(izs,ws),(ih,wh),(im,wm),(ir,wr) in product(*inds):

        #> total weight
        w = wz*ws*wh*wm*wr

        #> flattened row
        ind = (((izs*nmvir + ih)*nmstar + im)*nre + ir)

        #> adding point
        val += w*load_model_table_newt(izl,loc,max_er)[ind]

    return val


#> interpolated table values of every galaxy (rows: galaxies, columns: valCols)
def interp_galaxies(df, loc, **kwargs):

    #> kwargs
    max_er = kwargs.get('max_er', 2.4)      # max ER for area normalization [arcsec]

    #> grids + flags
    bins  = load_lookup_grid_newt(loc)
    flags = interp_flags(**kwargs)

    #> galaxies
    galaxies = df[galCols].to_numpy()

    return np.array([interp_galaxy(g, bins, flags, loc, max_er) for g in galaxies]).reshape(-1, len(valCols))


""" #> SELECTION =====================
================================== """

#> quad probability (q_area / q_area_max, clipped to [0, 1])
def quad_probability(q_area, q_area_max):

    p_quad = np.divide(q_area, q_area_max,
                       out=np.zeros_like(q_area),
                       where=q_area_max > 0)

    return np.clip(p_quad,0,1)


#> pixel scale [pix/arcsec] that puts the ER at r_pix_percentage of nph
def pixel_scale(ER, nph=50, r_pix_percentage=0.5):
    return np.divide(nph*r_pix_percentage, ER,
                     out=np.full_like(ER,np.nan),
                     where=ER > 0)


#> selection (selDict from params.getSelDict, otherwise the older sel_res / sel_slcs kwargs)
def selection(ERs, p_quad, **kwargs):

    #> kwargs
    ER_resolution = kwargs.get('ER_resolution', 0.15)
    selDict = kwargs.get('selDict', None) or {'res':  {'on': kwargs.get('sel_res', True), 'ER_resolution': ER_resolution},
                                              'slcs': {'on': kwargs.get('sel_slcs', True)}}
    sel_res = selDict['res']['on']
    sel_slcs = selDict['slcs']['on']
    ER_resolution = selDict['res'].get('ER_resolution', ER_resolution)

    #> no selection
    if not sel_res and not sel_slcs:
        return np.ones(len(ERs), dtype=bool)

    #> selection effects
    if sel_res and sel_slcs:
        return ((ERs >= ER_resolution) & np.isfinite(ERs) &
                (np.random.random(len(ERs)) < p_quad))

    if sel_res and not sel_slcs:
        return ((ERs >= ER_resolution) & np.isfinite(ERs))

    return (np.random.random(len(ERs)) < p_quad)


""" #> FIRST LOOK ====================
================================== """

#> applies newt first-look selection
def firstLook_selFunc_newt(df, **kwargs):

    #> kwargs
    nph = kwargs.get('nph', 50)
    r_pix_percentage = kwargs.get('r_pix_percentage', 0.5)
    q_min = kwargs.get('q_min', None)       # lower edge of the axis-ratio prior (p_quad normalization), None = calibrated min
    loc = kwargs['lookup_loc'] if 'lookup_loc' in kwargs else lookup_dir_newt(kwargs.get('mdef', 'vir'))

    #> look-up
    vals = interp_galaxies(df, loc, **kwargs)
    ER, q_area, q_area_max = vals[:,0], vals[:,1], vals[:,2]

    #> axis-ratio + shear corrections (galaxies w/ a drawn axis ratio)
    if 'axisrat' in df: 
        q_n = df['axisrat'].to_numpy(dtype=float)
        q_h = df['axisrat_h'].to_numpy(dtype=float) if 'axisrat_h' in df else q_n
        g  = df['g'].to_numpy(dtype=float) if 'g' in df else 0.0
        tg = df['tg'].to_numpy(dtype=float) - kwargs.get('theta_h', 0.0) if 'tg' in df else 0.0
        ER, q_area, q_area_max = q_correct(vals, q_n, q_h, q_min, g, tg)

    #> quad probability + pixel scale
    p_quad  = quad_probability(q_area, q_area_max)
    pix_arc = pixel_scale(ER, nph, r_pix_percentage)

    #> saving
    df['ER'] = ER
    df['q_area'] = q_area
    df['q_area_max'] = q_area_max
    df['p_quad'] = p_quad
    df['pix_arc'] = pix_arc
    df['sel'] = selection(ER, p_quad, **kwargs)

    return df


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':

    #> name
    print('> '+os.path.basename(__file__))

    #> finished tables
    for mdef, loc in lookup_locs_newt.items():
        print(f'>   mdef={mdef}: {loc} finished = {complete_newt(loc)}')

    # end
# thank
