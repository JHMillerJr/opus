#> name: sampling.py
#> author: John Miller Jr
#> descrp: draws galaxies from the priors: plain + fast samplers, look-up autoscaling

""" #> IMPORTS =======================
================================== """

#> standard imports
import numpy as np
import pandas as pd
from functools import lru_cache

#> modules
import cosmology
import newtlens
import modules.look_up_tables.lookup as lookup
from modules.units import u; u=u()
import modules.error as error

#> priors
from .stellar import draw_hern, eff_radius_fast, mass_r_relation_14wel, mass_r_relation_25cook, msr_nsig, shmr_nsig, stellar_mass_fast
from .halo import draw_nfw, halo_cdf_table, hmf_cdf_at, hmf_invert, mass_c_rel
from .redshifts import draw_redshifts
from .shapes import oh25_axisrat, oh25_fit, oh25_mult

#> declarations
maxTries = 100
NMASS    = 60   # halo-mass cells w/o look-up tables


""" #> DRAWING SAMPLES ===============
================================== """

#> sampling from the priors (redshifts --> nfw --> hern --> autoscaling + selection)
def sample_priors(numGals, **kwargs):
    
    #> kwargs
    priorDict = kwargs.get('priorDict')         # which priors are on (nfw, hern, red)
    redshifts = kwargs.get('redshifts', None)   # (numGals, 2) redshifts, None = drawn
    seed      = kwargs.get('seed', None)        # random seed
    df_in     = kwargs.get('df_in', None)       # galaxy values for priors that are off (log10_M_vir, c_vir, log10_M_star, R_eff)
    redraw    = kwargs.get('redraw', None)      # redraw(inds) --> new df_in rows for rejected galaxies (varied params)
    selDict   = kwargs.get('selDict', None) or {'res': {'on': False}, 'qcs': {'on': False}} # selection effects
    use_lut   = selDict['res']['on'] or selDict['qcs']['on']                               # look-up tables
    
    #> fast sampler (every mass prior on, nothing else redrawn)
    if kwargs.get('fast', True) and priorDict['nfw'] and priorDict['hern'] and redraw is None:
        return sample_priors_fast(numGals, **kwargs)
    if priorDict.get('oh25'): error.phrase('oh25 priors need the fast sampler (nfw + hern priors on, nothing redrawn)')
    
    #> checking the galaxy values
    need = {'nfw': ['log10_M_vir', 'c_vir'], 'hern': ['log10_M_star', 'R_eff']}
    for group in need:
        if priorDict[group]: continue
        if df_in is None or any(col not in df_in for col in need[group]):
            error.phrase(f'{group} priors are off, but {need[group]} were not supplied (df_in)')
    
    #> setting random seed
    np.random.seed(seed)
    
    #> redshifts (rows w/ both redshifts drawn can be redrawn)
    if redshifts is None: z_drawn = np.ones(numGals, dtype=bool)
    else: z_drawn = np.broadcast_to(np.all(np.array(redshifts, dtype=object).reshape(-1,2) == None, axis=1), numGals)
    df = pd.DataFrame(draw_redshifts(numGals, **kwargs), columns=['zl', 'zs'])
    
    #> main sample function
    def sample(df, df_in=None):
        
        #> nfw priors (halo mass function + mass-concentration relation)
        if priorDict['nfw']: 
            nfw = draw_nfw(df['zl'], **kwargs)
            df, M_halos = df.join(nfw), nfw.attrs['M_halo']                     # solMass (exact)
        else: 
            df[need['nfw']] = df_in[need['nfw']].to_numpy(dtype=float)
            M_halos = 10**df['log10_M_vir'].to_numpy(dtype=float)               # solMass
        
        #> hernquist priors (stellar-to-halo mass relation + stellar mass-size relation)
        if priorDict['hern']: df = df.join(draw_hern(M_halos, df['zl'], **kwargs))
        else:
            df[need['hern']] = df_in[need['hern']].to_numpy(dtype=float)
            df['mstar_nsig'], df['re_nsig'] = lookup_nsig(df) # sigma offsets (look-up coordinates)
        
        #> axis ratios + shear (look-up corrections)
        for c in ['axisrat', 'axisrat_h', 'g', 'tg']:
            if df_in is not None and c in df_in: df[c] = df_in[c].to_numpy(dtype=float)
        
        return df
    
    #> initial sample
    df = sample(df, df_in)
    if use_lut: df = autoscale(df, **kwargs)
    else:       df = df.assign(ER=np.nan, pix_arc=np.nan, sel=True)
    
    #> rejected galaxies w/ fixed masses can only be selected by redrawing their redshifts
    fixed_mass = (not priorDict['nfw']) and (not priorDict['hern']) and (redraw is None or not kwargs.get('redraw_mass', True))
    nz = 0 # number of redshift redraws
    
    #> redraw rejected galaxies
    factor = 100
    tries = maxTries * factor
    while any(~df['sel']) and tries > 0:
        
        #> rejected galaxies
        mask = ~df['sel']
        
        #> redrawing varied params of the rejected galaxies (priors that are off)
        df_in_resample = None
        if df_in is not None:
            if redraw is not None: 
                df_in.loc[mask, :] = redraw(np.flatnonzero(mask))[df_in.columns].to_numpy()
            df_in_resample = df_in.loc[mask].reset_index(drop=True)
        
        #> redrawing redshifts of rejected galaxies w/ fixed masses
        zmask = mask & z_drawn
        if fixed_mass and zmask.any():
            df.loc[zmask, ['zl','zs']] = draw_redshifts(int(zmask.sum()), **(kwargs | {'redshifts': None})) # (only these galaxies)
            nz += int(zmask.sum())
        
        #> resampling at fixed redshifts
        df_resample = df.loc[mask,['zl','zs']].copy().reset_index(drop=True)
        df_resample = sample(df_resample, df_in_resample)
        df_resample = autoscale(df_resample, **kwargs)
        
        #> replacing
        cols = df_resample.columns
        df.loc[mask,cols] = df_resample.to_numpy()
        
        #> reducing tries
        tries -= 1
    
    #> checking if all lenses were accepted
    print(f'> Sampling priors took {maxTries*factor - tries} tries!')
    if nz > 0:
        error.highlight(f'Masses are fixed: redrew the redshifts of rejected galaxies {nz} time(s)')
    if any(~df['sel']):
        error.highlight(f'Could not find accepted samples for {sum(~df["sel"])} galaxies')
    
    return df


""" #> AUTOSCALING ===================
================================== """

#> look-up einstein radius --> pix_arc [pix/arcsec] and selection (selDict) for galaxies in df
#> df: zl, zs, log10_M_vir, log10_M_star, R_eff (+ mstar_nsig, re_nsig, otherwise calculated)
def autoscale(df, **kwargs):
    
    #> sigma offsets (look-up coordinates) if not given
    if 'mstar_nsig' not in df or 're_nsig' not in df:
        df = df.copy()
        df['mstar_nsig'], df['re_nsig'] = lookup_nsig(df)
    
    return lookup.firstLook_selFunc_newt(df, **kwargs)


#> sigma offsets of M_star & R_eff from the shmr & 18mowla msr (the v3 look-up coordinates)
def lookup_nsig(df):
    
    #> declarations
    zls     = df['zl'].to_numpy(dtype=float)
    M_halos = 10**df['log10_M_vir'].to_numpy(dtype=float)  # solMass
    M_stars = 10**df['log10_M_star'].to_numpy(dtype=float) # solMass
    R_effs  = df['R_eff'].to_numpy(dtype=float)            # kpc
    
    return shmr_nsig(M_stars, M_halos, zls), msr_nsig(R_effs, M_stars, zls)


""" #> FAST SAMPLING =================
================================== """

#> look-up tables stacked by lens redshift + envelope nodes
@lru_cache(maxsize=None)
def fast_lookup_tables(loc, max_er=2.4):
    
    #> grids
    bins = lookup.load_lookup_grid_newt(loc)
    nzl, nzs = len(bins['zl']), len(bins['zs'])
    nh, nm, nr = len(bins['logmvir']), len(bins['mstar_nsig']), len(bins['re_nsig'])
    
    #> tables (zl, zs, logmvir, mstar_nsig, re_nsig, values)
    T = np.stack([lookup.load_model_table_newt(izl, loc, max_er) for izl in range(nzl)])
    T = np.ascontiguousarray(T.reshape(nzl, nzs, nh, nm, nr, len(lookup.valCols)))
    lookup.load_model_table_newt.cache_clear()
    
    #> largest quad ratio + einstein radius over the scatter axes
    import warnings
    with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ratio = np.where(T[:,:,:,:,:,2] > 0, T[:,:,:,:,:,1] / T[:,:,:,:,:,2], 0.0)
        R     = np.nan_to_num(np.nanmax(ratio, axis=(3, 4)), nan=0.0)
        E     = np.nan_to_num(np.nanmax(T[:,:,:,:,:,0], axis=(3, 4)), nan=-np.inf)
    
    return bins, T, R, E


#> nearest grid index
def nearest_index(x, grid):
    i1 = np.clip(np.searchsorted(grid, x), 1, len(grid) - 1)
    i0 = i1 - 1
    i  = np.where(x - grid[i0] <= grid[i1] - x, i0, i1)
    i  = np.where(x <= grid[0], 0, i)
    return np.where(x >= grid[-1], len(grid) - 1, i)


#> look-up values of candidates (ER, q_area, q_area_max, r_area, t_area)
def fast_lookup(izl, izs, logmvir, mstar_nsig, re_nsig, bins, T):
    
    #> grid (redshift cells by index) + points
    axes = [np.arange(T.shape[0]), np.arange(T.shape[1]), bins['logmvir'], bins['mstar_nsig'], bins['re_nsig']]
    pts  = np.column_stack((izl, izs, logmvir, mstar_nsig, re_nsig)).astype(float)
    
    return lookup.interp_grid(*lookup.pack_axes(axes), T.reshape(-1, T.shape[-1]), pts)


#> envelope cells in log10 M_vir: edges + the look-up nodes of each cell
def envelope_cells(nodes, lo, hi):
    
    #> edges
    edges = np.unique(np.concatenate(([lo, hi], nodes[(nodes > lo) & (nodes < hi)])))
    mid   = 0.5*(edges[:-1] + edges[1:])
    
    #> nodes covering each cell
    j  = np.clip(np.searchsorted(nodes, mid) - 1, 0, len(nodes) - 2)
    n0 = np.where(mid <= nodes[0], 0, np.where(mid >= nodes[-1], len(nodes) - 1, j))
    n1 = np.where(mid <= nodes[0], 0, np.where(mid >= nodes[-1], len(nodes) - 1, j + 1))
    
    return edges, n0, n1


#> largest q corrections of each galaxy (over rho): f_q_area / normalization, f_ER
def q_bounds(q_n, q_h, q_min, g=0.0, tg=0.0):
    
    #> fits
    qf   = lookup.load_qfactor()
    rho  = 10**qf['lrho']
    q_lo = qf['q'][0] if q_min is None else q_min
    
    #> every rho node
    n         = len(q_n)
    q_n, q_h, g, tg = [np.repeat(np.broadcast_to(v, n), len(rho)) for v in (q_n, q_h, g, tg)]
    f_ER, f_q = lookup.q_factors(q_n, q_h, np.tile(rho, n), g, tg)
    f_ER, f_q = f_ER.reshape(n, -1), f_q.reshape(n, -1)
    
    return f_q.max(axis=1) / lookup.q_factor_max(q_lo), f_ER.max(axis=1)


#> vectorized rejection sampling of the priors w/ an envelope on the halo mass
def sample_priors_fast(numGals, **kwargs):
    
    #> kwargs
    seed      = kwargs.get('seed', None)             # random seed
    redshifts = kwargs.get('redshifts', None)        # (numGals, 2) redshifts, None = drawn
    df_in     = kwargs.get('df_in', None)            # axis ratios
    nph       = kwargs.get('nph', 50)                # half grid width
    rpix      = kwargs.get('r_pix_percentage', 0.5)  # ER fraction of the grid
    q_min     = kwargs.get('q_min', None)            # axis-ratio prior lower edge
    max_er    = kwargs.get('max_er', 2.4)            # max ER for area normalization
    max_tries = kwargs.get('max_tries', 100_000)     # tries before a galaxy is replaced
    max_cands = kwargs.get('max_cands', 200_000)     # candidates per round
    cosmo     = kwargs.get('cosmo', u.cosmo)         # cosmology
    log10Mmin = kwargs.get('hmf_log10Mmin', 11.5)    # min log10(M/solM)
    log10Mmax = kwargs.get('hmf_log10Mmax', 14.5)    # max log10(M/solM)
    mdef      = kwargs.get('mdef', 'vir')            # halo mass definition
    ngrid     = kwargs.get('hmf_ngrid', 4096)        # hmf grid
    msr       = kwargs.get('msr_method', '18mowla')  # stellar mass-size relation
    verbose   = kwargs.get('verbose', False)         # prints
    envelope  = kwargs.get('envelope', True)         # envelope on the halo mass (False = plain rejection)
    oh25      = (kwargs.get('priorDict') or {}).get('oh25', False) # oh 2025 axis ratios + multipoles
    q_nfw     = kwargs.get('oh25_nfw', None)         # nfw axis-ratio std, min, max
    shear     = kwargs.get('shear', None)            # ex shear settings (drawn w/ the oh 2025 axis ratios)
    theta_h   = kwargs.get('theta_h', 0.0)           # light position angle [deg]
    logM_in   = kwargs.get('log10_M_vir', None)      # supplied halo masses, None = drawn
    
    #> selection
    selDict = kwargs.get('selDict', None) or {'res':  {'on': kwargs.get('sel_res', False)},
                                              'qcs':  {'on': kwargs.get('sel_qcs', False)}}
    res_on  = selDict['res']['on']
    qcs_on  = selDict['qcs']['on']
    use_lut = res_on or qcs_on
    ER_res  = selDict['res'].get('ER_resolution', kwargs.get('ER_resolution', 0.15))
    ER_max  = selDict['res'].get('ER_max', kwargs.get('ER_max', 2.5))
    
    #> random seed
    np.random.seed(seed)
    
    #> redshifts (only drawn ones can be replaced)
    if redshifts is None: z_drawn = np.ones(numGals, dtype=bool)
    else: z_drawn = np.broadcast_to(np.all(np.array(redshifts, dtype=object).reshape(-1,2) == None, axis=1), numGals).copy()
    z = draw_redshifts(numGals, **kwargs)
    
    #> halo mass function table
    ccosmo = cosmology.colossus_cosmology(cosmo)
    h      = ccosmo.H0 / 100
    table  = halo_cdf_table(h, ccosmo.Om0, log10Mmin, log10Mmax, mdef, ngrid)
    nodes  = np.linspace(log10Mmin, log10Mmax, NMASS)
    
    #> look-up tables
    if use_lut:
        loc = kwargs['lookup_loc'] if 'lookup_loc' in kwargs else lookup.lookup_dir_newt(mdef)
        bins, T, Rnode, Enode = fast_lookup_tables(loc, max_er)
        nodes = bins['logmvir']
    
    #> halo-mass cells
    edges, n0, n1 = envelope_cells(nodes, log10Mmin, log10Mmax)
    
    #> axis ratios (nfw, hernquist)
    q  = None if oh25 or df_in is None or 'axisrat' not in df_in else df_in['axisrat'].to_numpy(dtype=float)
    qh = None if q is None else df_in.get('axisrat_h', df_in['axisrat']).to_numpy(dtype=float)
    if oh25: q_min = min(oh25_fit(**kwargs)[1]['z_min'], q_nfw['min'])
    
    #> shear (fixed per galaxy, or drawn w/ the oh 2025 axis ratios)
    gs  = df_in['g'].to_numpy(dtype=float)  if df_in is not None and 'g'  in df_in else np.zeros(numGals)
    tgs = df_in['tg'].to_numpy(dtype=float) if df_in is not None and 'tg' in df_in else np.zeros(numGals)
    
    #> q-correction bounds
    w, bbar, cap = None, 1.0, 1.0
    if q is not None and use_lut: B_all, FER_all = q_bounds(q, qh, q_min, gs, tgs - theta_h)
    elif oh25 and use_lut:
        qf     = lookup.load_qfactor()
        axes   = (qf['q'], qf['q'], qf['g'], qf['tg'])
        nodes  = [a.ravel() for a in np.meshgrid(*axes, indexing='ij')]
        B, FER = q_bounds(nodes[0], nodes[1], q_min, nodes[2], nodes[3])
        B_all, FER_all = np.ones(numGals), np.full(numGals, FER.max())
        
        #> oh 2025 axis ratios + shear drawn w/ weight w(q_n, q_h, g, tg)
        if envelope and qcs_on:
            grid = lookup.pack_axes(axes)
            def w(q_n, q_h, g, tg):
                pts = np.column_stack((q_n, q_h, g, lookup.fold_angle(tg - theta_h)))
                return lookup.interp_grid(*grid, B[:,None], pts)[:,0]
            bbar = w(*oh25_axisrat(100_000, q_nfw, **kwargs)).mean()
            cap  = np.inf
    else:             B_all, FER_all = np.ones(numGals), np.ones(numGals)
    
    #> outputs
    cols = ['log10_M_vir', 'mstar_nsig', 're_nsig', 'ER', 'q_area', 'q_area_max', 'p_quad', 'axisrat', 'axisrat_h', 'g', 'theta_g']
    out  = {c: np.full(numGals, np.nan) for c in cols}
    sel  = np.zeros(numGals, dtype=bool)
    
    #> rejection rounds
    tries   = np.zeros(numGals)
    pending = np.arange(numGals)
    K, rounds, ncand, nrep, nviol = 8, 0, 0, 0, 0
    while len(pending) and rounds < 100_000:
        rounds += 1
        g = pending
        
        #>>># ENVELOPE OF EACH GALAXY #<<<#
        
        #> look-up redshift cells
        if use_lut:
            izl = nearest_index(z[g,0], bins['zl'])
            izs = nearest_index(z[g,1], bins['zs'])
        
        #> hmf mass + bound in each cell
        Fe, iz, wz = hmf_cdf_at(z[g,0], edges, table, h)
        Pk = np.clip(np.diff(Fe, axis=1), 0, None)
        Ek = np.ones_like(Pk)
        if qcs_on and envelope: Ek = np.minimum(cap, B_all[g,None]*np.maximum(Rnode[izl,izs][:,n0], Rnode[izl,izs][:,n1]))
        if res_on and envelope: Ek = np.where(FER_all[g,None]*np.maximum(Enode[izl,izs][:,n0], Enode[izl,izs][:,n1]) >= ER_res, Ek, 0.0)
        W = Ek*Pk
        Z = W.sum(axis=1)
        
        #>>># CANDIDATES #<<<#
        
        #> galaxies that can be accepted, K candidates each
        live = np.flatnonzero(Z > 0)
        K    = int(min(K, max(1, max_cands // max(len(live), 1))))
        gi   = np.repeat(live, K)
        ncand += len(gi)
        
        #> cell, then mass inside the cell
        cw  = np.cumsum(W[live], axis=1)
        uc  = np.random.random(len(gi)) * Z[gi]
        k   = np.minimum((np.repeat(cw, K, axis=0) <= uc[:,None]).sum(axis=1), Pk.shape[1] - 1)
        uu  = Fe[gi, k] + np.random.random(len(gi))*Pk[gi, k]
        lnM = hmf_invert(uu, iz[gi], wz[gi], table)
        logM = lnM/np.log(10) - np.log10(h)
        if logM_in is not None: logM = np.asarray(logM_in, dtype=float)[g[gi]]
        
        #> scatter offsets + look-up
        nsm  = np.random.normal(size=len(gi))
        nsr  = np.random.normal(size=len(gi))
        vals = np.full((len(gi), 3), np.nan)
        if use_lut: vals = fast_lookup(izl[gi], izs[gi], logM, nsm, nsr, bins, T)
        
        #> axis ratios + shear
        qn_c = q[g[gi]]  if q is not None else np.full(len(gi), np.nan)
        qh_c = qh[g[gi]] if q is not None else np.full(len(gi), np.nan)
        g_c, tg_c = gs[g[gi]], tgs[g[gi]]
        if oh25: qn_c, qh_c, g_c, tg_c = oh25_axisrat(len(gi), q_nfw, w, **kwargs)
        wq = w(qn_c, qh_c, g_c, tg_c) if w is not None else 1.0
        
        #> q corrections
        q_corr = use_lut and (q is not None or oh25)
        if q_corr: ER, qa, qam = lookup.q_correct(vals, qn_c, qh_c, q_min, g_c, tg_c - theta_h)
        else:      ER, qa, qam = vals[:,0], vals[:,1], vals[:,2]
        p_quad = np.full(len(gi), np.nan)
        if use_lut: p_quad = lookup.quad_probability(qa, qam)
        
        #> selection (accept w/ p_quad / bound)
        acc = np.ones(len(gi), dtype=bool)
        if res_on:  acc &= (ER >= ER_res) & (ER < ER_max) & np.isfinite(ER)
        if qcs_on:
            bound  = Ek[gi, k]*wq
            nviol += int(np.sum(acc & (p_quad > bound + 1e-12)))
            acc   &= np.random.random(len(gi))*bound < p_quad
        
        #>>># FIRST ACCEPTED CANDIDATE OF EACH GALAXY #<<<#
        
        A     = acc.reshape(len(live), K)
        has   = A.any(axis=1)
        first = np.arange(len(live))*K + A.argmax(axis=1)
        take  = first[has]
        gal   = g[live[has]]
        for c, v in zip(cols, [logM, nsm, nsr, ER, qa, qam, p_quad, qn_c, qh_c, g_c, tg_c]): out[c][gal] = v[take]
        sel[gal] = True
        
        #> last candidate of the others (kept if they are never accepted)
        last = first[~has]
        for c, v in zip(cols, [logM, nsm, nsr, ER, qa, qam, p_quad, qn_c, qh_c, g_c, tg_c]): out[c][g[live[~has]]] = v[last]
        
        #>>># GALAXIES THAT CANNOT BE ACCEPTED #<<<#
        
        #> equivalent tries of the plain sampler
        tries[g[live]] += K / (Z[live]*bbar)
        stuck = np.zeros(len(g), dtype=bool)
        stuck[live[~has]] = tries[g[live[~has]]] >= max_tries
        stuck[Z <= 0] = True
        
        #> replacing (new redshifts) if drawn, otherwise left unaccepted
        new = g[stuck & z_drawn[g]]
        if len(new):
            z[new] = draw_redshifts(len(new), **(kwargs | {'redshifts': None}))
            tries[new] = 0
            nrep += len(new)
        
        #> still pending
        keep    = np.ones(len(g), dtype=bool)
        keep[live[has]] = False
        keep[stuck & ~z_drawn[g]] = False
        pending = g[keep]
        K = min(2*K, 4096)
    
    #>>># ACCEPTED GALAXY PROPERTIES #<<<#
    
    #> halo
    M_vir = 10**out['log10_M_vir']                          # solMass
    c_vir = mass_c_rel(M_vir, z[:,0], **kwargs)             # []
    
    #> stars
    M_star = stellar_mass_fast(M_vir, z[:,0], out['mstar_nsig'], kwargs.get('sigma_logM', None))
    if msr == '18mowla': R_eff = eff_radius_fast(M_star, z[:,0], out['re_nsig'])
    else: R_eff = {'14wel': mass_r_relation_14wel, '25cook': mass_r_relation_25cook}[msr](M_star, z[:,0], nsig=out['re_nsig'])
    
    #> dataframe (same columns as sample_priors)
    df = pd.DataFrame({'zl':           z[:,0],
                       'zs':           z[:,1],
                       'log10_M_vir':  out['log10_M_vir'],
                       'c_vir':        c_vir,
                       'log10_M_star': np.log10(M_star),
                       'R_eff':        R_eff,
                       'mstar_nsig':   out['mstar_nsig'],
                       're_nsig':      out['re_nsig']})
    if q is not None or oh25: df['axisrat'], df['axisrat_h'] = out['axisrat'], out['axisrat_h']
    if shear is not None:     df['g'], df['theta_g'] = out['g'], out['theta_g']
    df['ER']         = out['ER']
    df['q_area']     = out['q_area']
    df['q_area_max'] = out['q_area_max']
    df['p_quad']     = out['p_quad']
    df['pix_arc']    = newtlens.pixel_scale(out['ER'], nph, rpix)
    df['sel']        = sel
    
    #> oh 2025 multipoles
    if oh25:
        q_h = np.nan_to_num(out['axisrat_h'], nan=1.0)
        df['a3'], df['theta3'], df['a4'], df['theta4'] = oh25_mult(q_h, **kwargs)
    
    #> prints
    df.attrs['fast'] = {'rounds': rounds, 'candidates': ncand, 'replaced': nrep, 'violations': nviol}
    if verbose: print(f'> Fast priors: {rounds} rounds, {ncand} candidates, {nrep} replaced, {nviol} bound violations')
    if any(~sel): error.highlight(f'Could not find accepted samples for {sum(~sel)} galaxies')
    
    return df


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    import os
    print('> '+os.path.basename(__file__))
    
    #> imports
    import params
    
    #> declarations
    numgals = 1000
    np.random.seed(13)
    
    #> each step on its own
    # redshifts = draw_redshifts(numgals)                                  # (zl, zs)
    redshifts = np.tile([0.5, 2], numgals).reshape(numgals, 2)
    nfw       = draw_nfw(redshifts[:,0], mdef='vir')                     # log10_M_vir, c_vir
    hern      = draw_hern(10**nfw['log10_M_vir'], redshifts[:,0])        # log10_M_star, R_eff, nsigs
    df        = pd.DataFrame(redshifts, columns=['zl', 'zs']).join(nfw).join(hern)
    df        = autoscale(df, nph=50, selDict=params.getSelDict())       # ER, pix_arc, sel
    print(df[ abs(df['ER'] - 1) < 0.05].to_string())

    # end
# thank