#> name: order.py
#> author: John Miller Jr
#> descrp: image ordering for opus: fermat (arrival-time) order and morphological order

""" #> IMPORTS =======================
================================== """

#> standard imports
import numpy as np

#> modules
import profiles
from modules.units import u; u=u()

""" #> ORDERING ======================
================================== """

#> orders images by fermat potential
def fermat_order(ims, mu, srcs, bprof):

    #> flatting images (S=# sources, I=# images per source)
    S, I, _ = ims.shape
    th      = ims.reshape(-1, 2) # thetas
    
    #> nan handling
    ok = ~np.isnan(th[:,0])
    
    #> declarations
    tau  = np.full(S*I, np.inf)        # rad^2
    beta = np.repeat(srcs, I, axis=0)  # source positions

    #> lens potential
    psi = profiles.lpot_points(th[ok,0], th[ok,1], bprof) # rad^2
    
    #> fermat potentail
    al2 = np.sum( ( (th[ok] - beta[ok]) / u.arc_rad )**2, axis=1)
    tau[ok] = 0.5*al2 - psi  # rad^2
    tau = tau.reshape(S, I) 

    #> fermat order
    order = np.argsort(tau, axis=1)
    
    #> sorting all observables
    take = lambda array: np.take_along_axis(array, order, axis=1)
    ims = np.stack([take(ims[:,:,0]), take(ims[:,:,1])], axis=-1)

    return ims, take(mu), take(tau) # arcsec, signed mags, rad^2


#> morphological arrival order
def morph_order(ims, mu=None):
    
    #> declarations
    numIms = len(ims)
    q = np.arange(numIms)[:,None]
    
    #> sorting by distance (furthest first)
    r = np.hypot(ims[:,:,0], ims[:,:,1]) # arcsec
    o = np.argsort(r, axis=1)[:,::-1]
    oims, r = ims[q, o], r[q, o]
    
    #> 1st (or 4th) image, depending on the biggest radial gap between ims 12 or 34
    ind = np.where(r[:,0]-r[:,1] >= r[:,2]-r[:,3], 0, 3)
    
    #> removing 5th image (for now)
    dummy = oims[:,:4]
    
    #> sorting by angle (ensures switching between m & s)
    ang    = np.arctan2(dummy[:,:,1], dummy[:,:,0]) # rad
    oaindx = np.argsort(ang, axis=1)
    
    #> starts quad arrays at ind, orders in ccw angle
    pos  = np.argmax(oaindx == ind[:,None], axis=1)
    wrap = (np.arange(4)[None] + pos[:,None]) % 4
    roll = oaindx[q, wrap]
    d0, d1, d2, d3 = [ dummy[ np.arange(numIms), roll[:,k] ] for k in range(4) ]
    
    #> d0 is first (fourth), and d2 is second (third)
    
    #> angles at the origin
    def lawcos(a, b):
        
        #> calculating distances
        ra = np.hypot(*a.T)
        rb = np.hypot(*b.T)
        c  = np.hypot(*(a-b).T)
        
        #> calc anlge C
        tc = (ra**2 + rb**2 - c**2) / (2*ra*rb)
        return np.degrees(np.arccos(np.clip(tc, a_min=-1, a_max=1)))
    
    #> finding third (second) by finding smallest t23
    a21   = lawcos(d2, d1)
    a23   = lawcos(d2, d3)
    near1 = (a21 < a23)[:,None]
    
    #> quads where first arriving is found (=True), (fourth=False)
    first = (ind == 0)[:,None]
    
    #> if ind == 0 (i.e., first arriving is found)
    #> d0 = first
    #> d2 = second
    #> if near1=True, d1 is third , else d3 is third
    #> if near1=True, d3 is fourth, else d1 is fourth
    
    #> if ind == 3 (i.e., fourth arriving is found)
    #> d0 = fourth
    #> d2 = third
    #> if near1=True, d1 is second, else d3 is second
    #> if near1=True, d3 is first , else d1 is first
    
    #> assigning images  # if first               # if fourth
    i1 = np.where(first, dummy[:,0]             , np.where(near1, d3, d1))
    i2 = np.where(first, d2                     , np.where(near1, d1, d3))
    i3 = np.where(first, np.where(near1, d1, d3), d2)
    i4 = np.where(first, np.where(near1, d3, d1), dummy[:,3])
    
    #> collecting + adding back fifth arriving
    out = np.stack([i1, i2, i3, i4, oims[:,4]], axis=1)
    
    #> reordering mags to match (by position)
    if mu is not None:
        
        #> distance from every output image to every input image
        diff = out[:,:,None,:] - ims[:,None,:,:]           # (Q,5,5,2)
        dist = np.hypot(diff[:,:,:,0], diff[:,:,:,1])      # (Q,5,5)
        
        #> input slot of each output image (closest match)
        idx = np.argmin(dist, axis=2)                      # (Q,5)
        
        #> reordering mags
        mu = np.take_along_axis(mu, idx, axis=1)
        return out, mu
    
    return out


""" #> COMPARING =====================
================================== """

#> morphological vs fermat order of quads (images given in fermat order)
def morph_vs_fermat(fims):
    
    #> morphological order of the fermat-ordered images
    mims = morph_order(fims)
    
    #> compares
    return quad_order_comp(fims, mims)

#> compares ims1 versus ims2 sets of quads
def quad_order_comp(ims1, ims2):
    
    #> fermat slot of each morph image (closest match)
    diff = ims1[:,:,None,:] - ims2[:,None,:,:]              # (Q,5,5,2) arcsec
    dist = np.hypot(diff[:,:,:,0], diff[:,:,:,1])           # (Q,5,5) arcsec
    comp = np.argmin(dist, axis=2) + 1                      # (Q,5) arrival number (1-5)
    
    #> agreement of the 4 outer images
    match = np.all(comp[:,:4] == np.arange(1, 5), axis=1).astype(float)
    
    return comp, match


#> matches the images of quad 2 to the images of quad 1 (smallest total separation)
def match_images(ims1, ims2):
    
    #> imports
    from itertools import permutations
    
    #> separation of every image pair
    sep = np.hypot(ims1[:,None,0] - ims2[None,:,0],
                   ims1[:,None,1] - ims2[None,:,1]) # arcsec
    
    #> every pairing & its total separation
    perms = np.array(list(permutations(range(len(ims2)))))
    total = sep[np.arange(len(ims1)), perms].sum(axis=1) # arcsec
    
    return perms[np.argmin(total)]


""" #> ORDER PROB ====================
================================== """

#> assigns astrometric error to images w/o
def astrometric_errors(ims, **kwargs):
    return np.full_like(ims, kwargs.get('res', 0.003))

#> assigns a time delay covariance to delays w/o
def delay_errors(delays, **kwargs):
    
    #> unpacking kwargs
    td_abs  = kwargs.get('td_abs', 1.0)   # days (absolute floor)
    td_frac = kwargs.get('td_frac', 0.05) # fraction of the delay
    td_r    = kwargs.get('td_r', 0.25)    # correlation between delays
    ind     = kwargs.get('ind', False)    # True = independent
    
    #> error of each delay
    ers = np.sqrt(td_abs**2 + (td_frac * delays)**2) # days
    
    #> correlation matrix
    r = td_r
    if ind: r = 0.0
    corr = np.full((len(delays), len(delays)), r)
    np.fill_diagonal(corr, 1.0)
    
    #> covariance
    return corr * np.outer(ers, ers) # days^2

#> covariance of [t_AB, t_AC, t_AD] from the six pair errors
def delay_cov(ers):
    
    #> pair errors
    eAB, eAC, eAD, eBC, eBD, eCD = ers # days
    
    #> variances
    cov = np.diag([eAB**2, eAC**2, eAD**2]) # days^2
    
    #> no BC, BD, CD errors
    if np.isnan([eBC, eBD, eCD]).any(): return cov
    
    #> covariances
    cov[0,1] = cov[1,0] = 0.5 * (eAB**2 + eAC**2 - eBC**2) # days^2
    cov[0,2] = cov[2,0] = 0.5 * (eAB**2 + eAD**2 - eBD**2) # days^2
    cov[1,2] = cov[2,1] = 0.5 * (eAC**2 + eAD**2 - eCD**2) # days^2
    
    #> inconsistent errors
    if np.linalg.eigvalsh(cov).min() <= 0: return np.diag([eAB**2, eAC**2, eAD**2])
    
    return cov

#> mock delays (t_i - t_first) --> [t_AB, t_AC, t_AD] (t_XY = t_X - t_Y)
def mock_delays(dts):
    return dts[0] - dts[1:4] # days

#> monte carlo morph order w/ errors (one quad at a time)
#  answers: does resampling within errors change the morph order?
#  i.e., is the morph order stable?
def morph_order_mc(ims, ers=None, draws=1000, **kwargs):
    
    #> imports
    import modules.error as error
    
    #> one quad only (A, B, C, D)
    if np.shape(ims) != (4, 2): error.phrase(f'morph_order_mc takes four images (4, 2), not {np.shape(ims)}')
    
    #> unpacking kwargs
    seed   = kwargs.get('seed', None)
    origin = kwargs.get('origin', (0.0, 0.0)) # arcsec
    if ers is None: ers = astrometric_errors(ims, **kwargs)
    
    #> images w.r.t. the origin
    ims = ims - np.array(origin) # arcsec
    
    #> random generator
    rng = np.random.default_rng(seed)
    
    #> drawing N=draws number of Gaussian samples
    samples = rng.normal(ims, ers, size=(draws,) + ims.shape)
    
    #> galaxy position error
    samples = lens_center_error(samples, rng=rng, **kwargs) # arcsec
    
    #> placeholder central image at the origin (morph_order takes 5)
    cen = np.zeros((draws, 1, 2))
    
    #> getting morph order
    samples_morph_order = morph_order(np.concatenate([samples, cen], axis=1))[:,:4]
    
    #> image (A, B, C, D) in each morph slot
    diff = samples_morph_order[:,:,None,:] - samples[:,None,:,:]
    idx  = np.argmin(np.hypot(diff[:,:,:,0], diff[:,:,:,1]), axis=2)
    
    #> morph rank of each image (A, B, C, D)
    ranks = np.argsort(idx, axis=1) + 1
    
    #> every unique order + % of samples following that order
    orders, counts = np.unique(ranks, axis=0, return_counts=True)
    probs = counts / draws
    
    #> sorting by probability
    sort   = np.argsort(-probs, kind='stable')
    orders = orders[sort]
    probs  = probs[sort]
    
    return {'orders': orders, 'probs': probs}


#> monte carlo time delay order w/ errors (one quad at a time)
#  answers: does resampling within errors change the delay order?
#  i.e., is the delay order stable?
def delay_order_mc(ims, delays, cov, draws=1000, **kwargs):
    
    #> imports
    import modules.error as error
    
    #> one quad only (A, B, C, D) & [t_AB, t_AC, t_AD]
    if np.shape(ims) != (4, 2): error.phrase(f'delay_order_mc takes four images (4, 2), not {np.shape(ims)}')
    if np.shape(delays) != (3,): error.phrase(f'delay_order_mc takes [t_AB, t_AC, t_AD] (3,), not {np.shape(delays)}')
    
    #> unpacking kwargs
    seed   = kwargs.get('seed', None)
    origin = kwargs.get('origin', (0.0, 0.0)) # arcsec
    if cov is None: cov = delay_errors(delays, **kwargs)
    
    #> random generator
    rng = np.random.default_rng(seed)
    
    #> drawing N=draws number of Gaussian samples
    samples = rng.multivariate_normal(delays, cov, size=draws) # days
    
    #> arrival times (t_AX  = t_A - t_X)
    times = np.hstack([np.zeros((draws, 1)), -samples]) # days
    
    #> True=physical, False=unphysical
    ok    = TDPhysical(times, ims, origin)
    
    #> arrival rank of each image (A, B, C, D) in every physical draw
    ranks = np.argsort(np.argsort(times[ok], axis=1), axis=1) + 1
    
    #> every unique order + % of samples following that order
    orders, counts = np.unique(ranks, axis=0, return_counts=True)
    probs = counts / max(ok.sum(), 1)
    
    #> sorting by probability
    sort   = np.argsort(-probs, kind='stable')
    orders = orders[sort]
    probs  = probs[sort]
    
    return {'orders': orders, 'probs': probs, 'accepted': ok.mean()}


#> returns if config is physical or not
def TDPhysical(times, ims, origin):
    
    #> angular slot of each image around the lens
    ang  = np.arctan2(ims[:,1] - origin[1], # y
                      ims[:,0] - origin[0]) # x
    slot = np.argsort(np.argsort(ang))      # sorted angles
    
    #> checks to ensure physical draws (i.e., m, s, m, s -- from sorted angles)
    first2 = np.argsort(times, axis=1)[:,:2]
    return np.abs(slot[first2[:,0]] - slot[first2[:,1]]) == 2


#> arrival ranks of each image --> image labels in arrival order
def rank_labels(ranks, labels='ABCD'):
    return ''.join(np.array(list(labels))[np.argsort(ranks)])

#> probability that the morph & delay orders agree
def order_match_prob(out_mo, out_dt):
    
    #> summing P_morph * P_delay over the same orders
    p_match = 0.0
    for order, p in zip(out_mo['orders'], out_mo['probs']):
        same     = np.all(out_dt['orders'] == order, axis=1)
        p_match += p * np.sum(out_dt['probs'][same])
    
    return p_match

""" #> MOCK COMP =====================
================================== """

#> compares prob match w/ mismatch
def mock_comp(ims, dts, match, **kwargs):
    
    #> imports
    import matplotlib.pyplot as plt
    
    #> unpacking kwargs
    num  = kwargs.get('num', None) # quads per class
    seed = kwargs.get('seed', None)
    bins = kwargs.get('bins', 20)
    
    #> random generator
    rng = np.random.default_rng(seed)
    
    #> p_match of each class
    p_match = {}
    for m in [1, 0]:
        
        #> quads of this class
        inds = np.nonzero(match == m)[0]
        if num is not None: inds = rng.choice(inds, size=min(num, len(inds)), replace=False)
        
        #> p_match of each quad
        p = np.zeros(len(inds))
        for k, i in enumerate(inds):
            out_mo = morph_order_mc(ims[i], **kwargs)
            out_dt = delay_order_mc(ims[i], mock_delays(dts[i]), None, **kwargs)
            p[k]   = order_match_prob(out_mo, out_dt)
        p_match[m] = p
    
    #> initializing plot!
    fig, ax = plt.subplots(1,1,figsize=(6,6))
    ax.grid(ls=':', alpha=0.5)
    ax.set_xlabel(r'$P_{match}$', fontsize=15, fontweight='bold')
    ax.set_ylabel('# of quads', fontsize=15, fontweight='bold')
    
    #> plotting!
    ax.hist(p_match[1], bins=bins, range=(0, 1), alpha=0.5, label=f'match ({len(p_match[1])})')
    ax.hist(p_match[0], bins=bins, range=(0, 1), alpha=0.5, label=f'mismatch ({len(p_match[0])})')
    
    #> legend, showing, and closing
    ax.legend(fontsize=12)
    plt.show(); plt.close()
    
    return p_match


""" #> LENS CENTER UNCERTAINTY =======
================================== """

#> assigns error due to lens light uncertainty
#  i.e., shifts all images by same offset
def lens_center_error(ims, **kwargs):
    
    #> unpacking kwargs
    res_g = kwargs.get('res_g', 0.0) # arcsec
    rng   = kwargs.get('rng', None)  # shared generator
    
    #> setting random seed
    if rng is None: rng = np.random.default_rng(kwargs.get('seed', None))
    
    #> same offset for every image in a quad
    shift = rng.normal(0.0, res_g, size=np.shape(ims)[:-2] + (1, 2)) # arcsec
    
    return ims + shift # arcsec



""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    import os
    print('> '+os.path.basename(__file__))
    
    #> loading quads from increment
    import modules.parse as parse
    folder = '../arrival_order/data/increment/nfw_axisrat/26102418345308_bin14_0.85/'
    folder = '../arrival_order/data/increment/mult_m1_norm/26102419380107_bin04_0.01111/'
    data   = parse.load(folder, keys=['images', 'nims', 'delays', 'ER', 'order_match'])
    
    #> declaration
    idx = 5
    seed = 42
    draws = 1000
    
    #> target einstein radius (arcsec)
    #  none = no rescaling
    theta_E = None
    
    #> quads only
    quad = data['nims'] == 5                        # (N,)
    ims  = data['images'][quad][:,:4,:]             # arcsec
    dts  = data['delays'][quad][:,:5]               # days
    ERs  = data['ER'][quad][:,1]                    # arcsec
    match = data['order_match'][quad]
    
    #> rescaling to the target einstein radius
    if theta_E is not None:
        scale = theta_E / ERs
        ims   = ims * scale[:,None,None]
        dts   = dts * scale[:,None]**2
    
    #> monte carlo morph order w/ astrometric errors (first quad)
    out_mo = morph_order_mc(ims[idx], draws=draws, res=0.003, seed=seed)
    
    print(out_mo)
    
    #> monte carlo delay order w/ time delay errors
    out_dt = delay_order_mc(ims[idx], mock_delays(dts[idx]), None, draws=draws, seed=seed)
    
    print(out_dt)
    
    #> probability that the orders agree
    p_match = order_match_prob(out_mo, out_dt)
    
    print(match[idx], p_match)
    
    #> p_match of every quad (match vs mismatch)
    p_match_all = mock_comp(ims, dts, match, draws=draws, res=0.003, seed=seed, num=10000)


    # end
# thank