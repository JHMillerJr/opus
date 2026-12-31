#> name: generate.py
#> author: John Miller Jr
#> descrp: main .py file to generate lenses

""" #> IMPORTS =======================
================================== """

#> standard imports
import os
import sys
import time
import numpy as np
from datetime import datetime

#> declarations
dataDir = './data/'
figDir = './figures/'
sys.path.append(os.path.dirname(__file__)) 

#> modules
from modules.units import u; u=u()
import modules.astrometry.geometry as geometry
import modules.error as error
import modules.parse as parse


""" #> DEFAULTS ======================
================================== """

global maxTries
maxTries = 100

#> returns the save dictionary
def getSaveDict(save_all=None, **kwargs):
    
    #> default save options
    defaults = {'images':      True,     # image positions in arcsec
                'im_obs':      True,     # quad lensing observables
                'im_mags':     False,    # image signed magnifications
                'delays':      False,    # image time delays (lpot)
                'sources':     True,     # source positions in arcsec
                'bprofiles':   True,     # galaxy param info
                'csv':         True,     # csv file of bprofiles
                'paramRanges': True,     # galaxy param info
                'nims':        True,     # number of images per source
                'flag':        True,     # true if nims > jmax
                'gal':         True,     # galaxy index (into bprofiles) of each source
                'scprox':      False,    # source-caustic proximity
                'order_comp':  False,    # morph vs fermat arrival numbers (lpot)
                'order_match': False,    # morph vs fermat match (lpot)
                'ER':          False,    # einstein radius: image mean radius, sqrt(area/pi)
                'tau':         False,    # fermat potential of each image [arcsec^2] (lpot)
                'kappa':       False,    # convergence at each image
                'gamma':       False,    # shear at each image
                'ER_slope':    False,    # log slope of the convergence at the einstein radius
                'caus_area':   False,    # caustic areas: tangential, radial, naked cusp, quad [arcsec^2]
                'tcaus':       False,    # tangential caustic polygon per galaxy [arcsec]
                'config':      False,    # quad configuration: EC, F, CM, Cm (overlaps, e.g. F/CM), A = ambiguous, '' = not a quad
                'redraws':     False,    # non-quad draws by number of images per galaxy
                'm_src':       True,     # unlensed qso i-band magnitude
                'detected':    True}     # third-brightest image above m_lim
    
    #> every option on (True) or off (False), otherwise the defaults above
    if save_all is not None: defaults = dict.fromkeys(defaults, bool(save_all))
    
    #> individual options (e.g., getSaveDict(False, images=True))
    return {key: kwargs.get(key, val) for key, val in defaults.items()}

#> default lensing observables
def getObservables(add=None):
    
    #> base observables
    obs = ['t12', 't23', 't34', 'd2/d1', 'd3/d1', 'd4/d1', 'dt23', 'd01']
    
    #> available options
    available = ['x1', 'x2', 'x3', 'x4', 'x5',        # raw x positions
                 'y1', 'y2', 'y3', 'y4', 'y5',        # raw y positions 
                 'd01', 'd02', 'd03', 'd04',          # distance between orign & images
                 'd13', 'd14', 'd23', 'd24',          # distance between images
                 'd2/d1', 'd3/d1', 'd4/d1', 'd3/d2',  # distance ratios
                 't12', 't23', 't34', 'dt23']         # polar angles
    
    #> adding 
    if add is not None:
        
        #> ensuring correct format
        try: add = np.array(add)
        except: error.phrase(f'add is not an array: add={add}')
        
        #> checking to see if requested are available
        mask = np.array([a in available for a in add])
        
        #> adding
        obs = np.hstack([obs, add[np.nonzero(mask)]])
        
        #> printing not added
        if any(~mask):
            error.phrase(f'The following observables are not available: {add[np.nonzero(~mask)]}')
        
    return obs


""" #> GALPROFILES ===================
================================== """

#> default galProfiles
def galProfiles(nfw=True, hern=True, mult=[1,3,4], ex=True, subh=False):
    
    #> copying (so the caller's list is not edited)
    mult = list(mult)
    
    #> '2' in mults not allowed --> remove, turn on EX (m=2)
    if 2 in mult: 
        mult.remove(2)  # remove m=2
        ex = True       # turns on EX
        error.highlight('m=2 is just ex, removing m=2 and setting ex=True')
    
    #> default 'on' mass profiles
    galProfiles = {'nfw': nfw, 'hern': hern,  # should always be true
                   'mult': mult, 'ex': ex,    # toggled
                   'subh': subh}              # toggled
    
    return galProfiles


""" #> SAVING ========================
================================== """

#> saves the output of gen() (stacked or split by galaxy)
#> data/<folder>/<fileName>/<fileName>_<key>.npy, fileName = yymmddHHMM + ms + suffix
def save(out, **kwargs):
    
    #> globals
    global maxTries
    tries = maxTries
    
    #> imports
    from pathlib import Path
    
    #> kwargs
    saveDict    = kwargs.get('saveDict', getSaveDict())   # what to save
    folder      = kwargs.get('folder', '+unsorted')       # data output folder (inside dataDir)
    suffix      = kwargs.get('suffix', '')                # suffix to file name
    parent_dir  = kwargs.get('parent_dir', '')            # parent dir where the data folder is
    paramRanges = kwargs.get('paramRanges', None)         # galaxy params (not part of gen() output)
    
    #> directory path
    if folder != '' and folder[-1] != '/': folder += '/'
    if parent_dir != '' and parent_dir[-1] != '/': parent_dir += '/'
    dirPath = parent_dir + dataDir + folder
    
    #> file name from the time (+ millisecond info), new time if it already exists
    fileName = ''
    while (fileName == '' or os.path.isdir(dirPath + fileName)) and tries > 0:
        dt = str(int( (datetime.now().second*1e3 + datetime.now().microsecond/1e4) / 10 )).zfill(4) # second + millisecond info
        fileName = time.strftime('%y%m%d%H%M', time.localtime()) + dt + suffix + '/'
        tries -= 1
    
    #> making directory
    parent_dir = dirPath + fileName
    Path(parent_dir).mkdir(parents=True, exist_ok=True)
    
    
    #>>># STACKING GALAXIES (if needed) #<<<#
    
    #> one row per source
    data = out if 'images' in out else parse.stack(out, paramRanges=paramRanges)
    if paramRanges is not None: data = data | {'paramRanges': paramRanges}
    
    
    #>>># SAVING #<<<#
    
    #> saveDict key: data key (file = <fileName>_<data key>)
    ends = {'images':           'images', # 
            'im_obs':              'obs', # 
            'im_mags':            'mags', # 
            'delays':           'delays', # 
            'sources':            'srcs', # 
            'nims':               'nims', # 
            'flag':               'flag', # 
            'gal':                 'gal', # 
            'bprofiles':     'bprofiles', # 
            'paramRanges': 'paramRanges', # 
            'scprox':           'scprox', # 
            'order_comp':   'order_comp', # 
            'order_match': 'order_match', # 
            'ER':                   'ER', # 
            'tau':                 'tau', # 
            'kappa':             'kappa', # 
            'gamma':             'gamma', # 
            'ER_slope':       'ER_slope', # 
            'caus_area':     'caus_area', # 
            'tcaus':             'tcaus', # 
            'config':           'config', # 
            'redraws':         'redraws', # 
            'm_src':             'm_src', # 
            'detected':       'detected'} # 
    
    #> saving arrays
    for skey, key in ends.items():
        if saveDict.get(skey, False) and key in data: np.save(parent_dir + fileName[:-1] + f'_{key}', data[key])
    if saveDict.get('csv', False):
        df = data['df'] if 'df' in data else parse.bprof_to_df(bprofiles=data['bprofiles'])
        df.to_csv(parent_dir + fileName[:-1] + '_df.csv', index=False)
    
    #> print
    print(f'> Saved {len(data["nims"])} sources from {len(data["bprofiles"])} galaxies to {parent_dir}')
    
    return parent_dir


""" #> EXTRA OUTPUTS =================
================================== """

#> convergence + shear at every image
def image_kappa_gamma(images, bprof):
    
    #> modules
    import profiles
    
    #> declarations
    x, y  = images[:,:,0], images[:,:,1]
    ok    = np.isfinite(x)
    kappa = np.full(x.shape, np.nan)
    gamma = np.full(x.shape, np.nan)
    if not ok.any(): return kappa, gamma
    
    #> lensing jacobian at the images
    _, _, axx, axy, ayx, ayy = profiles.alpha_jac_points(x[ok], y[ok], bprof)
    kappa[ok] = 0.5*(axx + ayy)
    gamma[ok] = np.hypot(0.5*(axx - ayy), 0.5*(axy + ayx))
    
    return kappa, gamma


#> adds the non-quad draws by number of images to counts
def count_nonquads(nims, counts):
    n, c = np.unique(nims[nims != 5], return_counts=True)
    for k, v in zip(n, c): counts[int(k)] = counts.get(int(k), 0) + int(v)
    return counts


#> caustic geometry: areas [arcsec^2]
def caustic_geometry(xg, yg, bprof, verbose=True):
    
    #> modules
    import newtlens
    
    #> critical curves + caustics (analytic jacobian)
    caus = newtlens.crit_caustics(xg, yg, bprof)
    if caus['edge'] and verbose: error.highlight('a critical curve touches the grid edge, caustic areas may be wrong')
    
    #> no tangential curve --> no quad area
    if caus['tcaus'] is None: return np.array([0.0, newtlens.r_area(caus), 0.0, 0.0]), None
    
    #> areas
    areas = np.array([newtlens.t_area(caus),
                      newtlens.r_area(caus),
                      newtlens.nc_area(caus),
                      newtlens.q_area(caus)])
    
    return areas, caus['tcaus']


#> quad configuration of every source (configuration.applyMasks on the morph-order angles)
#> EC = cross, F = fold, CM = major cusp, Cm = minor cusp, overlaps joined by '/' (e.g., F/CM), A = ambiguous, '' = not a quad
def quad_configs(images, quad, method='lpot'):
    
    #> modules
    import pandas as pd
    import order
    import modules.astrometry.configuration as configuration
    
    #> declarations
    configs = np.full(len(images), '', dtype='<U16') # '' = not a quad
    if not quad.any(): return configs
    
    #> quad images in the morphological arrival sequence [arcsec]
    mims = images[quad][:,:5]
    if method == 'lpot': mims = order.morph_order(mims) # fermat --> morph order
    
    #> angles between images [deg]
    angles = pd.DataFrame(geometry.quad_obs(mims, ['t12', 't23', 't34']), 
                          columns=['t12', 't23', 't34'])
    
    #> configurations
    configs[quad] = configuration.applyMasks(angles)['algo'].to_numpy()
    
    return configs


""" #> NEWTON METHOD =================
================================== """

#> per-galaxy keys of a galaxy output
PER_GAL = ['tcaus', 'redraws', 'bprof']

#> keeps sources idx of one galaxy output
def keep_sources(o, idx):
    kept = {}
    for k, v in o.items():
        kept[k] = v
        if k not in PER_GAL: kept[k] = np.asarray(v)[idx]
    return kept

#> lenses numSource sources behind one galaxy (all vectorized, newton method)
def genQuadNewt(bprof, numSource, nph=50, rng=None, **kwargs):

    #> modules
    import profiles
    import newtlens
    import order
    import modules.priors as priors
    
    #> unpacking kwargs
    method      = kwargs.get('method', 'deflect')   # 'deflect' (morph order) or 'lpot' (fermat order + delays)
    observables = kwargs.get('observables', None)   # list of lenisng observables
    srcs        = kwargs.get('sources', kwargs.get('srcs', None)) # supplied sources [arcsec], 'sources' or 'srcs' (otherwise random in caustic)
    maxRedraw   = kwargs.get('maxRedraw', 10)       # redraw rounds for non-quads
    verbose     = kwargs.get('verbose', True)       # if wanting print statements
    order_comp  = kwargs.get('order_comp', False)   # compares morph vs fermat order of quads (lpot only)
    qso         = kwargs.get('red_func') == 'qso'   # qso sources: magnitudes + detection
    m_lim       = kwargs.get('m_lim', 24.9)         # survey i-band limit [mag]
    cosmo       = kwargs.get('cosmo', u.cosmo)      # cosmology
    if rng is None: rng = np.random
    
    #> declarations
    pix_arc = bprof['pix_arc']
    
    
    #>>># CREATING GALAXY #<<<#
    
    #> lens-plane grid (theta)
    w = np.arange(-nph, nph, 1, dtype=float) / pix_arc
    xg, yg = np.meshgrid(w, w)
    
    #> compiled galaxy
    lens = profiles.compile_lens(bprof)
    
    #> deflection angles, calculating beta
    ax, ay   = profiles.alpha_points(xg, yg, bprof, lens) # arcsec
    bxg = xg - ax          # beta_i = theta_i - alpha_i [arcsec]
    byg = yg - ay
    
    
    #> tangential eigenvalue (caustic + source-caustic proximity)
    lamt = newtlens.lamt_grid(ax, ay, w[1] - w[0])
    
    
    #>>># LENSING #<<<#
    
    #> sources
    if srcs is None:
        
        #> calculating tangential caustic
        caus = newtlens.caustic_points(xg, yg, bprof, lamt, lens)
        
        #> no critical curve
        if caus is None:
            
            #> filling requested data with nans
            out = {'images': np.full((numSource, 5, 2), np.nan), 
                   'mu':     np.full((numSource, 5),    np.nan),
                   'srcs':   np.full((numSource, 2),    np.nan),    
                   'nims':   np.zeros(numSource,     dtype=int), 
                   'flag':   np.zeros(numSource,    dtype=bool),
                   'delays': np.full((numSource, 5),    np.nan)}
            
            #> if requesting obsrevables
            if observables is not None: 
                out['obs'] = np.full((numSource, len(observables)), np.nan)
            
            #> if requesting source-caustic proximity
            if kwargs.get('scprox', False): 
                out['scprox'] = np.full((numSource, 2), np.nan)
            
            #> if requesting einstein radii
            if kwargs.get('ER', False): 
                out['ER'] = np.full((numSource, 2), np.nan)
            
            #> if comparing morph vs fermat order
            if order_comp and method == 'lpot':
                out['order_comp']  = np.zeros((numSource, 5), dtype=int)
                out['order_match'] = np.full(numSource, np.nan)
            
            #> extra outputs
            if kwargs.get('tau', False) and method == 'lpot': out['tau'] = np.full((numSource, 5), np.nan)
            if kwargs.get('kappa_gamma', False): out['kappa'], out['gamma'] = np.full((numSource, 5), np.nan), np.full((numSource, 5), np.nan)
            if kwargs.get('ER_slope', False):    out['ER_slope'] = np.full(numSource, np.nan)
            if kwargs.get('caus_area', False):   out['caus_area'], out['tcaus'] = np.full((numSource, 4), np.nan), None
            if kwargs.get('config', False):      out['config'] = np.full(numSource, '', dtype='<U16')
            out['redraws'] = {}
            
            #> printing and returning
            error.highlight(f'Caustic does not exist! bprof={bprof}')
            return out
        
        #> drawing sources inside the caustic
        srcs = newtlens.sample_sources(caus, numSource, rng=rng)
        
        #> lensing!
        res = newtlens.find_images(xg, yg, bxg, byg, srcs, bprof, lens=lens)
        
        #> redrawing non-quads
        nEven   = 0   # redraws due to even image count (a missed image)
        redraws = {}  # redrawn draws by number of images
        for _ in range(maxRedraw):
            
            #> finds non-quads
            bad = np.flatnonzero(res['nims'] != 5)
            if len(bad) == 0: break #> all quads
            count_nonquads(res['nims'][bad], redraws)
            
            #> counting even-count failures
            nEven += int(np.sum(res['nims'][bad] % 2 == 0))
            
            #> redraws bad sources + replaces
            srcs[bad] = newtlens.sample_sources(caus, len(bad), rng=rng)
            new_res = newtlens.find_images(xg, yg, bxg, byg, srcs[bad], bprof, lens=lens)
            w = max(res['mu'].shape[1], new_res['mu'].shape[1])
            
            #> resaving
            for i in ['images', 'mu']: 
                res[i]     = newtlens.pad(res[i], w)
                new_res[i] = newtlens.pad(new_res[i], w)
            for i in res: res[i][bad] = new_res[i]
        
        #> printing even-count failures
        if nEven > 0 and verbose: 
            print(f'> {nEven} redraw(s) were even-count failures (missed images)')
        
        #> non-quads left after the last redraw
        redraws['left'] = int(np.sum(res['nims'] != 5))
            
        #> getting source-caustic proximity
        if kwargs.get('scprox', False):
            scprox = np.column_stack(newtlens.tcaus_prox(xg, yg, bprof, lamt, srcs)) # (N, 2): distance [arcsec], distance / sqrt(t_area) []
            
    else: #> if sources are provided
        srcs = np.asarray(srcs, dtype=float)
        res = newtlens.find_images(xg, yg, bxg, byg, srcs, bprof)
        redraws = {}  # supplied sources are not redrawn
        
        #> getting source-caustic proximity
        if kwargs.get('scprox', False):
            scprox = np.column_stack(newtlens.tcaus_prox(xg, yg, bprof, lamt, srcs)) # (N, 2): distance [arcsec], distance / sqrt(t_area) []
        
        
    #>>># LENSING OBSERVABLES #<<<#
    
    #> declarations
    ims  = res['images']     # image positions [arcsec]
    mu   = res['mu']         # image magnifications
    quad = res['nims'] == 5  # quad mask
    flag = res['flag']       # true if nims > jmax
    
    #> out dictionary (fills with nans if needed)
    out = {'images': np.full_like(ims, np.nan), 
           'mu':     np.full_like(mu, np.nan),
           'srcs':   srcs,                      # sources
           'nims':   res['nims'],               # number of images
           'flag':   flag,                      # true if nims > jmax
           'delays': np.full_like(mu, np.nan)}  # time delays [days] (nan for deflect)
    
    #> if using lens potential (fermat order)
    if method == 'lpot':
        
        #> returns images and mags in fermat order (for nan: tau = inf, sorted last)
        sel = res['nims'] > 0  # every source w/ images
        out['images'][sel], out['mu'][sel], tau = order.fermat_order(ims[sel], mu[sel], srcs[sel], bprof)
        
        #> gets time delays (nan for padding)
        D_dt = (1 + bprof['zl']) * (4 * np.pi * u.G_kpc_solMass) * bprof['angDist']**2 * bprof['sigCrit'] / u.c_kpc**2 # kpc
        out['delays'][sel] = np.where(np.isinf(tau), np.nan, D_dt / u.c_kpc * (tau - tau[:,:1]) / 86400) # days
        
        #> fermat potential of each image (fermat order, nan for padding) [rad^2 --> arcsec^2]
        if kwargs.get('tau', False):
            out['tau'] = np.full_like(mu, np.nan)
            out['tau'][sel] = np.where(np.isinf(tau), np.nan, tau * u.arc_rad**2) # arcsec^2
        
        #> morph vs fermat order (quads): arrival number (1-5) of each morph image (0 = not a quad), match (1/0, nan = not a quad)
        if order_comp:
            out['order_comp']  = np.zeros((len(srcs), 5), dtype=int)
            out['order_match'] = np.full(len(srcs), np.nan)
            if quad.any(): out['order_comp'][quad], out['order_match'][quad] = order.morph_vs_fermat(out['images'][quad][:,:5])
    
    else: #> if only using deflection angles (morphological order for quads)
        nq = (res['nims'] > 0) & ~quad & ~flag                                          # non-quads w/ images
        out['images'][quad,:5], out['mu'][quad,:5] = order.morph_order(ims[quad][:,:5], mu[quad][:,:5])
        out['images'][flag], out['mu'][flag]       = ims[flag], mu[flag]
        out['images'][nq], out['mu'][nq]           = ims[nq], mu[nq]                    # unordered (no morph order)
        if order_comp and verbose: error.highlight("order_comp needs method='lpot' (no arrival times), skipping")
        if kwargs.get('tau', False) and verbose: error.highlight("tau needs method='lpot' (no lens potential), skipping")
    
    #> observables (quads only), in the morphological arrival sequence
    if observables is not None:
        out['obs'] = np.full((len(srcs), len(observables)), np.nan)                     # padding
        mims = out['images'][quad][:,:5]                                                # quad images [arcsec]
        if method == 'lpot' and quad.any(): mims = order.morph_order(mims)              # fermat --> morph order
        out['obs'][quad] = geometry.quad_obs(mims, observables)                         # calculating
    
    #> non-quad draws by number of images (+ non-quads left)
    out['redraws'] = redraws
        
    #> if getting 
    if kwargs.get('scprox', False):
        out['scprox'] = scprox
    
    #> einstein radius from the tangential critical curve area (area = pi ER^2) [arcsec]
    if kwargs.get('ER', False) or kwargs.get('ER_slope', False):
        er_cc = newtlens.ER_TCC(xg, yg, lamt)
    
    #> einstein radius [arcsec]: (0) mean distance of the 4 outer images to the lens center (quads), (1) root of the tangential critical curve area / pi
    if kwargs.get('ER', False):
        out['ER'] = np.full((len(srcs), 2), np.nan)
        r = np.sort(np.hypot(out['images'][quad][:,:5,0], out['images'][quad][:,:5,1]), axis=1) # arcsec
        out['ER'][quad,0] = r[:,1:].mean(axis=1)                                             # outer 4 images
        out['ER'][:,1]    = er_cc
    
    #> convergence + shear at every image []
    if kwargs.get('kappa_gamma', False):
        out['kappa'], out['gamma'] = image_kappa_gamma(out['images'], bprof)
    
    #> logarithmic slope of the circularly averaged convergence at the einstein radius (same for every source) []
    if kwargs.get('ER_slope', False):
        out['ER_slope'] = np.full(len(srcs), newtlens.ring_slope(bprof, er_cc))
    
    #> caustic geometry: areas (same for every source) [arcsec^2] + tangential caustic polygon (one per galaxy) [arcsec]
    if kwargs.get('caus_area', False):
        areas, out['tcaus'] = caustic_geometry(xg, yg, bprof, verbose=verbose)
        out['caus_area'] = np.tile(areas, (len(srcs), 1))
    
    #> quad configuration (quads only), from the morphological arrival sequence
    if kwargs.get('config', False):
        out['config'] = quad_configs(out['images'], quad, method)
    
    #> qso magnitudes + detection
    if qso:
        out['m_src']    = priors.draw_qso_mag(bprof['zs'], m_lim + priors.QSO_DEPTH, len(srcs), rng, cosmo) # mag
        m_ims           = out['m_src'][:,None] - 2.5*np.log10(np.abs(out['mu']))                              # mag
        out['detected'] = np.zeros(len(srcs), dtype=bool)
        if quad.any(): out['detected'] = quad & (np.sort(m_ims, axis=1)[:,2] < m_lim)
    
    return out

""" #> GENERATE ======================
================================== """

#> main generate function
def gen(**kwargs):
    
    #> imports
    import params
    
    #> random
    seed        = kwargs.get('seed', 42)        # random seed
    rng         = kwargs.get('rng', np.random.default_rng(seed))
    
    #> cosmology
    cosmo  = dict(kwargs.get('cosmo', u.cosmo)) # cosmology dict
    cosmo |= {k: kwargs[k] for k in ['h0', 'omega_m_0', 'omega_lam_0'] if k in kwargs}  # changes params if passed
    for p1, p2 in zip(('omega_m_0', 'omega_lam_0'), ('omega_lam_0', 'omega_m_0')):      # ensures flat cosmology
        if p1 in kwargs and p2 not in kwargs: cosmo[p2] = 1 - cosmo[p1] 
    if abs(cosmo['omega_m_0'] + cosmo['omega_lam_0'] - 1) > 1e-6:                       # if not flat, highlight message
        error.highlight(f'non-flat cosmology: omega_m_0 + omega_lam_0 = {cosmo["omega_m_0"] + cosmo["omega_lam_0"]:.3f}')
    
    #> unpacking kwargs
    numGals     = kwargs.get('numGals'  ,    1) # number of galaxies to lens from
    numSource   = kwargs.get('numSource',    1) # number of sources per galaxy
    nph         = kwargs.get('nph'      ,   50) # half pixel grid width
    pix_arc     = kwargs.get('pix_arc'  , None) # pixel per arcsec conversion
    redshifts   = kwargs.get('redshifts', None) # redshifts of sources
    observables = kwargs.get('observables', getObservables(add=kwargs.get('add', None)))
    
    #> initializing galaxies
    nfw         = kwargs.get('nfw' , True)      # nfw profile
    hern        = kwargs.get('hern', True)      # hernquist profile
    mult        = kwargs.get('mult', [1,3,4])   # multipoles (i.e., m=1,3,4,...)
    ex          = kwargs.get('ex'  , True)      # external shear
    subh        = kwargs.get('subh', False)     # tnfw subhalos from pyHalo
    galProf     = galProfiles(nfw=nfw, hern=hern, mult=mult, ex=ex, subh=subh)
    paramRanges = params.toggleParams(galProf)
    
    #> galaxy params given (toggled only by the profile kwargs passed, i.e., mult=[] removes its multipoles)
    if kwargs.get('paramRanges', None) is not None:
        import copy
        paramRanges = copy.deepcopy(kwargs['paramRanges'])
        passed      = {} # profile kwargs that were passed (nfw, hern, mult, ex)
        for key in galProf:
            if key in kwargs: passed[key] = galProf[key]
        if 2 in kwargs.get('mult', []): passed['ex'] = True # m=2 is ex
        paramRanges = params.toggleParams(passed, ranges=paramRanges)
    
    #> galaxy parameter priors
    priors      = kwargs.get('priors', True)
    nfw_priors  = kwargs.get('nfw_priors' , priors)            # halo mass function + mass-concentration relation
    hern_priors = kwargs.get('hern_priors', priors)            # stellar-to-halo mass relation + mass-size relation
    red_priors  = kwargs.get('red_priors' , redshifts is None) # redshift distribution (drawn if no redshifts given)
    oh25_priors = kwargs.get('oh25_priors', priors)            # oh 2025 axis ratios + m=3, m=4 multipoles
    priorDict   = kwargs.get('priorDict', params.getPriorDict(nfw=nfw_priors, hern=hern_priors, red=red_priors, oh25=oh25_priors))
    selDict     = kwargs.get('selDict', params.getSelDict(**kwargs)) # selection effects (res, qcs, ER_resolution, ...)
    selector    = kwargs.get('selector', 'andata')                   # 'andata' or 'lookup' selection
    
    #> qso detection
    qso       = kwargs.get('red_func') == 'qso'       # qso sources: magnitudes + detection
    keep_all  = kwargs.get('keep_undetected', False)  # keeps undetected qso sources
    maxRounds = kwargs.get('maxRounds', 100)          # galaxy rounds to reach the detected sources
    verbose   = kwargs.get('verbose', True)           # print statements
    
    #> setting pix_arc
    if pix_arc is None:                        # autoscaled if drawing from priors
        pix_arc = paramRanges['pix_arc']       # if not supplied, revert to paramRanges default
    
    #> draws n galaxies
    dkw = dict(kwargs)
    def draw_gals(n, s):
        z = redshifts
        if np.ndim(redshifts) == 1: z = np.tile(np.array(redshifts, dtype=object), (n, 1)) # same (zl, zs) for every galaxy
        return params.bprofiles(**(dkw | {'numGals':   n,                   # number of galaxies
                                          'ranges':    paramRanges,         # galaxy params
                                          'pix_arc':   np.full(n, pix_arc), # pix/arcsec
                                          'redshifts': z,                   # (n, 2) or None
                                          'priorDict': priorDict,           # what to draw from priors
                                          'selDict':   selDict,             # selection effects
                                          'selector':  selector,            # 'andata' or 'lookup' selection
                                          'nph':       nph,                 # half pixel grid width (autoscaling)
                                          'seed':      s,                   # random seed
                                          'cosmo':     cosmo}))             # cosmology
    
    #> galaxies (supplied, otherwise drawn)
    bprofiles = kwargs.get('bprofiles', None)
    discard   = qso and not keep_all                                     # only detected sources kept
    topup     = discard and bprofiles is None and np.ndim(redshifts) < 2 # new galaxies drawn if short
    if bprofiles is None: bprofiles = draw_gals(numGals, seed)
    numGals = len(bprofiles)      # number of galaxies (supplied or drawn)
    target  = numGals * numSource # sources wanted
    
    #> removing keys passed not in kwargs
    popKeys = ['numGals', 'numSource', 'nph', 'rng', 'bprofiles']
    for key in popKeys:
        if kwargs.get(key, None) is not None:
            kwargs.pop(key)
    
    #> adding kwargs
    addKeys = [{'observables': observables}]
    for dic in addKeys:
        key = list(dic.keys())[0]
        if kwargs.get(key, None) is None:
            kwargs |= dic

    #> generating quads
    out   = {}
    nkept = 0 # sources kept
    nused = 0 # galaxies used
    for r in range(maxRounds):
        for bprof in bprofiles:
            
            #> generating
            o = genQuadNewt(bprof=bprof,                     # all galaxy parameters
                            numSource=numSource,             # number sources per galaxy
                            nph=nph,                         # half pixel grid width
                            rng=rng,                         # random generator
                            **(kwargs | {'cosmo': cosmo}))   # everything else! yippee!
            o     |= {'bprof': bprof}
            nused += 1
            
            #> no caustic: undetected qso sources
            if qso and 'detected' not in o:
                o['m_src']    = np.full(numSource, np.nan)
                o['detected'] = np.zeros(numSource, dtype=bool)
            
            #> detected sources only, up to the target
            if discard:
                o = keep_sources(o, np.flatnonzero(o['detected'])[:target - nkept])
                if not len(o['nims']): continue
            
            #> saving to out
            out   |= {parse.bnum(len(out), numGals): o}
            nkept += len(o['nims'])
            if nkept >= target: break
        
        #> new galaxies from the detected rate
        if nkept >= target or not topup: break
        n = min(int(np.ceil((target - nkept) * nused / max(nkept, 1))), 10 * numGals)
        s = None
        if seed is not None: s = int(np.random.SeedSequence([seed, r + 1]).generate_state(1)[0])
        bprofiles = draw_gals(n, s)
    
    #> prints + warnings
    if discard and verbose: print(f'> {nkept} detected qso sources from {nused} galaxies')
    if nkept < target: error.highlight(f'only {nkept} of {target} sources kept')
    
    #> one row per source (same format as the saved files), unless stack=False
    if kwargs.get('stack', True): out = parse.stack(out, paramRanges=paramRanges)
    
    return out


""" #> BATCHES =======================
================================== """

#> seed of each batch
def batch_seeds(seed, nbatch):
    if nbatch == 1: return [seed]
    return np.random.SeedSequence(seed).generate_state(nbatch)


#> galaxy-indexed inputs of one batch
def batch_inputs(kwargs, i0, i1):
    
    #> slicing
    sliced = {}
    if kwargs.get('bprofiles', None) is not None: sliced['bprofiles'] = kwargs['bprofiles'][i0:i1]
    if np.ndim(kwargs.get('redshifts', None)) == 2: sliced['redshifts'] = kwargs['redshifts'][i0:i1]
    
    return {k: v for k, v in kwargs.items() if k != 'rng'} | sliced


#> joins stacked batch outputs
def join_batches(outs):
    
    #> imports
    import pandas as pd
    import newtlens
    
    #> declarations
    w      = max(o['images'].shape[1] for o in outs)
    offset = np.cumsum([0] + [len(o['bprofiles']) for o in outs[:-1]])
    padded = ['images', 'mags', 'delays', 'tau', 'kappa', 'gamma']
    
    #> joining
    data = {}
    for key in outs[0]:
        if key == 'paramRanges': data[key] = outs[0][key]
        elif key == 'df':        data[key] = pd.concat([o[key] for o in outs], ignore_index=True)
        elif key == 'gal':       data[key] = np.concatenate([o[key] + off for o, off in zip(outs, offset)])
        elif key in padded:      data[key] = np.concatenate([newtlens.pad(o[key], w) for o in outs])
        else:                    data[key] = np.concatenate([o[key] for o in outs])
    
    return data


#> loads the look-up tables + halo cdf table once (shared by forked workers)
def preload(**kwargs):
    
    #> modules
    import modules.priors as priors
    import cosmology
    import modules.look_up_tables.lookup as lookup
    
    #> look-up tables
    if kwargs.get('selector', 'andata') == 'lookup':
        loc = kwargs.get('lookup_loc', lookup.lookup_dir_newt(kwargs.get('mdef', 'vir')))
        priors.fast_lookup_tables(loc, kwargs.get('max_er', 2.4))
    
    #> halo cdf table
    ccosmo = cosmology.colossus_cosmology(kwargs.get('cosmo', u.cosmo))
    priors.halo_cdf_table(ccosmo.H0/100, ccosmo.Om0, kwargs.get('hmf_log10Mmin', 11.5), kwargs.get('hmf_log10Mmax', 14.5),
                          kwargs.get('mdef', 'vir'), kwargs.get('hmf_ngrid', 4096))


#> runs one batch (one worker task)
def run_batch(task):
    
    #> unpacking
    i, i0, i1, seed, nbatch, kwargs = task
    
    #> generating
    t0  = time.time()
    out = gen(**(batch_inputs(kwargs, i0, i1) | {'numGals': i1 - i0, 'seed': seed, 'stack': True}))
    dt  = time.time() - t0
    print(f'> Batch {i+1}/{nbatch}: {i1 - i0} galaxies in {dt:.0f} s', flush=True)
    
    #> saving or keeping
    if kwargs.get('saveBatch', True): out = save(out, **(kwargs | {'suffix': f'_b{str(i).zfill(4)}'}))
    
    return i, out, dt


#> generates numGals galaxies in batches of batchSize (in parallel over workers)
def gen_batches(**kwargs):
    
    #> imports
    import multiprocessing as mp
    
    #> kwargs
    numGals   = kwargs.get('numGals', 1)          # total galaxies
    batchSize = kwargs.get('batchSize', 100_000)  # galaxies per batch
    seed      = kwargs.get('seed', 42)            # master seed
    ibatch    = kwargs.get('ibatch', None)        # batches to run
    saveBatch = kwargs.get('saveBatch', True)     # save each batch
    workers   = kwargs.get('workers', 1)          # parallel processes
    
    #> batches
    if kwargs.get('bprofiles', None) is not None: numGals = len(kwargs['bprofiles'])
    nbatch = int(np.ceil(numGals / batchSize))
    seeds  = batch_seeds(seed, nbatch)
    todo   = range(nbatch) if ibatch is None else np.atleast_1d(ibatch)
    tasks  = [(i, i*batchSize, min((i+1)*batchSize, numGals), int(seeds[i]), nbatch, kwargs) for i in todo]
    
    #> running (serial, or a pool of workers forked after the tables are loaded)
    if workers == 1: results = [run_batch(t) for t in tasks]
    else:
        if kwargs.get('preload', True): preload(**kwargs)
        ctx = mp.get_context(kwargs.get('start', 'fork' if 'fork' in mp.get_all_start_methods() else 'spawn'))
        with ctx.Pool(workers) as pool: results = list(pool.imap_unordered(run_batch, tasks))
    
    #> batch order
    results = sorted(results, key=lambda r: r[0])
    outs    = [r[1] for r in results]
    gen_batches.times = [r[2] for r in results]
    
    return outs if saveBatch else join_batches(outs)


""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    print('> '+os.path.basename(__file__),'\n')
    
    import plot
    import params
    import modules.radialprof as radialprof
    
    paramRanges = params.paramRanges()
    paramRanges['nfw'][0]['axisrat']['init'] = 0.7
    # paramRanges['mult'][2]['slope']['init'] = 2
    # paramRanges['nfw'][0]['axisrat']['std'] = 0.01
    
    #> test generate
    observables = getObservables(add=['d23'])
    out = gen(numGals=1, numSource=1,
              paramRanges=paramRanges,
              priors=False, mult=[], ex=False, 
              subh=False, verbose=True,
              c_scatter_dex=0,
              redshifts=(0.5, 2.0), seed=12, ER=True)
    
    print(out.keys())
    
    print(out['ER'])

    #> calculating mass    
    # bprof = out['bprofiles'][0]
    # shmf     = radialprof.subhalo_mass_frac(bprof, radius='ER', nph=50)
    
    # print(shmf)
    
    # radialprof.analytic_radialprof(out['bprofiles'])#, profs='nfw')#,subhalo=1)
    
    plot.request(out, ['caustics'], zoom=1)
    
    #> journal club figures
    # plot.request(out, ['ccurves'], zoom=1.2, naked=True, outFile='ccurves_pres_double')
    # plot.request(out, ['caustics'], source=True, zoom=3, images=None, naked=True, outFile='caustics_pres_double')
    
    # parent_dir = save(out)
    #data = parse.load(parent_dir)

    # end
# thank