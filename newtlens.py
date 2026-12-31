#> name: newtlens.py
#> author: John Miller Jr
#> descrp: newton-method lensing for opus
#  image finding w/ grid seeding and newton refinement

""" #> IMPORTS =======================
================================== """

#> standard imports
import os
import numpy as np
from matplotlib.path import Path

#> modules
import profiles
import modules.error as error
from modules.units import u; u=u()



""" #> COMPILED KERNELS (NUMBA) ======
================================== """

#> numba (optional)
try:
    from numba import njit
    NUMBA = True
except ImportError:
    NUMBA = False


#> tangential eigenvalue of the grid from the deflections (central differences, one-sided at the edges)
def lamt_grid(ax, ay, h):
    if not NUMBA:
        axy_, axx_ = np.gradient(ax, h, h)
        ayy_, ayx_ = np.gradient(ay, h, h)
        return 1 - 0.5*(axx_ + ayy_) - np.hypot(0.5*(axx_ - ayy_), 0.5*(axy_ + ayx_))
    return _lamt_nb(ax, ay, h)


if NUMBA:
    @njit(cache=True, fastmath=True)
    def _d(f, i, j, axis, h):
        n = f.shape[axis]
        k = i if axis == 0 else j
        if k == 0:     return ((f[1, j] - f[0, j]) if axis == 0 else (f[i, 1] - f[i, 0])) / h
        if k == n - 1: return ((f[n-1, j] - f[n-2, j]) if axis == 0 else (f[i, n-1] - f[i, n-2])) / h
        return ((f[k+1, j] - f[k-1, j]) if axis == 0 else (f[i, k+1] - f[i, k-1])) / (2*h)

    @njit(cache=True, fastmath=True)
    def _lamt_nb(ax, ay, h):
        ny, nx = ax.shape
        lamt = np.empty((ny, nx))
        for i in range(ny):
            for j in range(nx):
                axx, axy = _d(ax, i, j, 1, h), _d(ax, i, j, 0, h)
                ayx, ayy = _d(ay, i, j, 1, h), _d(ay, i, j, 0, h)
                lamt[i, j] = 1 - 0.5*(axx + ayy) - np.hypot(0.5*(axx - ayy), 0.5*(axy + ayx))
        return lamt

    @njit(cache=True)
    def _seed_cells_nb(bx_g, by_g, sx, sy):
        ny, nx = bx_g.shape
        sidx = np.empty(64, np.int64); cell = np.empty(64, np.int64); n = 0
        x0, x1, y0, y1 = sx.min(), sx.max(), sy.min(), sy.max()
        for s in range(sx.size):
            for iy in range(ny - 1):
                for ix in range(nx - 1):
                    a, b, c, d = bx_g[iy, ix], bx_g[iy+1, ix], bx_g[iy, ix+1], bx_g[iy+1, ix+1]
                    bmin, bmax = min(a, b, c, d), max(a, b, c, d)
                    if bmax < x0 or bmin > x1 or bmax < sx[s] or bmin > sx[s]: continue
                    a, b, c, d = by_g[iy, ix], by_g[iy+1, ix], by_g[iy, ix+1], by_g[iy+1, ix+1]
                    bmin, bmax = min(a, b, c, d), max(a, b, c, d)
                    if bmax < y0 or bmin > y1 or bmax < sy[s] or bmin > sy[s]: continue
                    if n == sidx.size:
                        sidx = np.concatenate((sidx, np.empty(n, np.int64))); cell = np.concatenate((cell, np.empty(n, np.int64)))
                    sidx[n] = s; cell[n] = iy*(nx - 1) + ix; n += 1
        return sidx[:n], cell[:n]


""" #> SOURCES =======================
================================== """

#> uniform random sources inside a polygon
def sample_sources(poly_pts, nsrc, rng=None, oversample=3):

    #> declarations
    if rng is None: rng = np.random
    
    #> deconstructing polygon points
    path = Path(poly_pts)
    (xmin, ymin) = poly_pts.min(axis=0)
    (xmax, ymax) = poly_pts.max(axis=0)
    
    #> drawing batches until enough sources are found
    out = np.empty(shape=(0, 2))
    while len(out) < nsrc:
        
        #> uniform oversampling
        k = max(oversample*(nsrc - len(out)), 16)
        pts = np.column_stack([rng.uniform(xmin, xmax, k), 
                               rng.uniform(ymin, ymax, k)])
        
        #> only add points that are inside paths
        mask = path.contains_points(pts)
        out = np.vstack([out, pts[mask]])
        
    #> only returns number of requested sources
    return out[:nsrc] # arcsec


""" #> IMAGE FINDING =================
================================== """

#> finds images for many sources of one galaxy at once
def find_images(xg, yg, bx_g, by_g, srcs, bprof, **kwargs):
    """
    xg, yg     [np.ndarray]: (Ny, Nx) grid [arcsec]
    bx_g, by_g [np.ndarray]: (Ny, Nx) source-plane map beta = theta - alpha [arcsec]
    srcs       [np.ndarray]: (S, 2) sources [arcsec]
    bprof      [dict]      : galaxy profile
    returns: dict w/ images (S, jw, 2) [arcsec], mu (S, jw) [signed], nims (S,), flag (S,) [nims > jmax]; jw = max(jmax, nims.max())
    """

    #> unpacking kwargs
    nit1      = kwargs.get('nit1', 20)         # stage-1 (grid) newton iterations
    nit       = kwargs.get('nit', 15)          # stage-2 (analytic) max newton iterations
    maxstep   = kwargs.get('maxstep', 3.0)     # max stage-2 newton step [pix]
    tol       = kwargs.get('tol', 1e-9)        # convergence on step size [arcsec]
    tol_res   = kwargs.get('tol_res', 1e-7)    # accepted lens-eq residual [arcsec]
    tol_merge = kwargs.get('tol_merge', 1e-5)  # duplicate roots closer than this are merged [arcsec]
    jmax      = kwargs.get('jmax', 5)          # expected max images per source (min array width)
    lens      = kwargs.get('lens', None)       # compiled galaxy

    #> declarations
    nsrcs   = len(srcs)                        # number of sources (S)
    Ny, Nx  = xg.shape                         # grid size [pix]
    arc_pix = xg[0,1] - xg[0,0]                # arcsec/pix
    x0g     = xg[0,0]                          # grid lower-left corner [arcsec]
    y0g     = yg[0,0]                          # arcsec

    #>>># 0. SEEDING #<<<#
    
    #> steps
    #  1. backprojects and creates beta cells
    #  2. creates source box containing ALL sources in the source plane
    #  3. prune beta cells that do not overlap with the source box (i.e., do not contain a source)
    #  4. seed lens-plane cells that contain a source

    #> seeds: (source, cell) pairs whose beta box holds the source (compiled)
    if NUMBA and nsrcs <= 64:
        sidx, cells = _seed_cells_nb(np.ascontiguousarray(bx_g), np.ascontiguousarray(by_g), np.ascontiguousarray(srcs[:,0]), np.ascontiguousarray(srcs[:,1]))
        iy, ix = np.divmod(cells, Nx-1)
    
    #> creates source-plane box of every grid cell
    def cell_minmax(b):
        c = np.stack([ b[:-1,:-1], b[1:,:-1], b[:-1,1:], b[1:,1:] ], axis=0) #> four corners of each cell
        return c.min(axis=0).ravel(), c.max(axis=0).ravel() #> min and max of each grid cell
    if not (NUMBA and nsrcs <= 64):
        bxmin, bxmax = cell_minmax(bx_g)
        bymin, bymax = cell_minmax(by_g)

        #> box containing ALL sources in the source plane
        (sx0, sy0) = srcs.min(axis=0)
        (sx1, sy1) = srcs.max(axis=0)

        #> only keep beta cells that overlap with the source box
        #> must pass all four requirements
        cand = np.flatnonzero((bxmax >= sx0) & 
                              (bxmin <= sx1) & 
                              (bymax >= sy0) & 
                              (bymin <= sy1))
        bxmin, bxmax = bxmin[cand], bxmax[cand]
        bymin, bymax = bymin[cand], bymax[cand]

        #> source reformat, shape=(S,1)
        xs_ = srcs[:,0,None]
        ys_ = srcs[:,1,None]

        #> flag if a source falls within a beta box
        #> each row is a source
        flag = ((bxmin <= xs_) & 
                (xs_ <= bxmax) & 
                (bymin <= ys_) & 
                (ys_ <= bymax))

        #> one seed per flagged (source, beta cell) pair
        sidx, k = np.nonzero(flag)          # source index, candidate index (per seed)
        iy, ix  = np.divmod(cand[k], Nx-1)  # cell row, column

    #> seeds start at cell centers, each paired w/ its source position
    x = x0g + (ix + 0.5)*arc_pix               # arcsec
    y = y0g + (iy + 0.5)*arc_pix               # arcsec
    bx, by = srcs[sidx,0], srcs[sidx,1]        # arcsec


    #>>># 1. NEWTON ON BILINEAR GRID #<<<#
    
    #> steps
    #  1. interpolate each seeds source-plane grid
    #  2. calculate newton step
    #  3. dampen step if needed (max 1 cell length)
    #  4. iterate nit1 times
    #  5. merge seeds of the same source if closer than a quarter of a cell 

    #> beta at the 4 corners of each seed's current cell
    def corners(b): return b[jy,jx], b[jy,jx+1], b[jy+1,jx], b[jy+1,jx+1]

    #> newton loop
    #> iterates through nit1 newtonian iterations for each seed
    for _ in range(nit1):

        #> seed positions
        fx = np.clip((x - x0g) / arc_pix, a_min=0, a_max=(Nx - 1 - 1e-9)) # pix
        fy = np.clip((y - y0g) / arc_pix, a_min=0, a_max=(Ny - 1 - 1e-9)) # pix

        #> lower-left node of each seed-containing cell
        jx = np.minimum(fx.astype(int), Nx-2)  # pix
        jy = np.minimum(fy.astype(int), Ny-2)  # pix
        
        #> seeds fractional position inside cell
        dx = fx - jx                           # [0,1)
        dy = fy - jy                           # [0,1)

        #> beta_x and beta_y at the cell corners
        bx00, bx01, bx10, bx11 = corners(bx_g)     # arcsec
        by00, by01, by10, by11 = corners(by_g)     # arcsec

        #> bilinear interpolation of beta at the seeds
        bxi = bx00*(1-dx)*(1-dy) + bx01*dx*(1-dy) + bx10*(1-dx)*dy + bx11*dx*dy # arcsec
        byi = by00*(1-dx)*(1-dy) + by01*dx*(1-dy) + by10*(1-dx)*dy + by11*dx*dy # arcsec

        #> jacobian of the bilinear map, A = [beta_x=[a, b], beta_y=[c, d]]
        a = ( (bx01-bx00)*(1-dy) + (bx11-bx10)*dy ) / arc_pix # dimensionless
        b = ( (bx10-bx00)*(1-dx) + (bx11-bx01)*dx ) / arc_pix
        c = ( (by01-by00)*(1-dy) + (by11-by10)*dy ) / arc_pix
        d = ( (by10-by00)*(1-dx) + (by11-by01)*dx ) / arc_pix

        #> lens-equation residual, f = beta(theta) - beta_s
        rx = bxi - bx                          # arcsec
        ry = byi - by                          # arcsec

        #> determinant (guarded against singular cells)
        det = a*d - b*c
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)

        #> newton step, s = A^-1 f
        sx = ( d*rx - b*ry) / det              # arcsec
        sy = (-c*rx + a*ry) / det              # arcsec
        
        ##> stopped here

        #> damping: step length capped at 1 pixel
        lam = np.minimum(1.0, arc_pix / np.maximum(np.hypot(sx, sy), 1e-300))

        #> updating seeds, theta <-- theta - lam*s
        x -= lam*sx                            # arcsec
        y -= lam*sy                            # arcsec
        
        #> converged seeds
        if np.max(lam*np.hypot(sx, sy), initial=0) < 1e-6*arc_pix: break

    #> merging seeds that landed on the same root (within a quarter pixel)
    sidx, x, y = merge(sidx, x, y, 0.25*arc_pix)
    bx = srcs[sidx,0]                          # arcsec
    by = srcs[sidx,1]                          # arcsec


    #>>># 2. NEWTON ON ANALYTIC DEFLECTIONS #<<<#

    #> steps
    #  1. calculate initial deflect + jacobian of each seed analytically
    #  2. calculate newton step
    #  3. dampen step if needed (max 3 cell lengths)
    #  4. backtrack (i.e., halve step) until decrease found
    #  5. iterate until converged, stalled, or no decrease found

    #> deflections + jacobian at each seed position (x,y)
    ax, ay, axx, axy, ayx, ayy = profiles.alpha_jac_points(x, y, bprof, lens)

    #> initializing residuals (f_x = theta_x - alpha_x - beta_x)
    rx = x - ax - bx 
    ry = y - ay - by 
    rn = np.hypot(rx, ry)

    #> active list
    active = np.ones(len(x), dtype=bool)

    #> newton loop
    #> iterates nit times only 'active' seeds exist
    for _ in range(nit):
        
        #> if converged already
        if not active.any(): break
        ia = np.flatnonzero(active) # indices of active roots

        #> lensing jacobian
        a = 1-axx[ia]            # 1 - da_x/d_x
        b =  -axy[ia]            # 0 - da_x/d_y
        c =  -ayx[ia]            # 0 - da_y/d_x
        d = 1-ayy[ia]            # 1 - da_y/d_y
        det = a*d - b*c

        #> newton step, s = A^-1 f
        sx = ( d*rx[ia] - b*ry[ia]) / det                    # arcsec
        sy = (-c*rx[ia] + a*ry[ia]) / det                    # arcsec
        step = np.hypot(sx, sy)

        #> dampening step size, length capped at maxstep (3) pixels
        lam = np.minimum(1.0, maxstep*arc_pix / np.maximum(step, 1e-300))

        #> backtracking, halving the step until the residual decreases (max 8 halvings)
        todo = np.arange(len(ia))
        for _ in range(8):

            #> trial positions, theta - lam*s
            k = ia[todo]                                     # root indices
            xt = x[k] - lam[todo]*sx[todo]                   # arcsec
            yt = y[k] - lam[todo]*sy[todo]                   # arcsec

            #> trial residuals
            o = profiles.alpha_jac_points(xt, yt, bprof, lens) # (ax, ay, axx, axy, ayx, ayy)
            rxt = xt - o[0] - bx[k]                          # arcsec
            ryt = yt - o[1] - by[k]                          # arcsec
            rnt = np.hypot(rxt, ryt) 

            #> accepting trials w/ a sufficient decrease in |f|
            ok = rnt < rn[k] * (1 - 1e-4*lam[todo]) + 1e-12
            kk = k[ok]

            #> updating accepted roots (positions, residuals, jacobian)
            x[kk], y[kk], rx[kk], ry[kk], rn[kk] = xt[ok], yt[ok], rxt[ok], ryt[ok], rnt[ok]
            axx[kk], axy[kk], ayx[kk], ayy[kk] = o[2][ok], o[3][ok], o[4][ok], o[5][ok]

            #> updating seeds 
            todo = todo[~ok]                  # removing accepted step
            lam[todo] *= 0.5                  # halving step size to try next
            if len(todo) == 0: break          # if all have been accepted

        #> deactivating seeds
        active[ia[(lam*step < tol)]] = False  # converged
        active[ia[lam < 1e-2]] = False        # stalled (step size is tiny)
        active[ia[todo]] = False              # no decrease found (still trying to half)


    #>>># KEEPING ROOTS #<<<#

    #> keeping roots that solve the lens equation
    good = rn < tol_res
    
    #> saving info
    detA = (1-axx)*(1-ayy) - axy*ayx
    sidx, x, y, detA = sidx[good], x[good], y[good], detA[good]

    #> merging duplicate roots
    sidx, x, y, detA = merge(sidx, x, y, tol_merge, detA)


    #>>># PACKING PER SOURCE (NAN PADDED) #<<<#

    #> number of images per source
    nims = np.bincount(sidx, minlength=nsrcs)

    #> flagging sources w/ more than jmax images (rare, but possible for complicated lenses)
    flag = nims > jmax
    if flag.any(): error.highlight(f'{flag.sum()} source(s) have more than {jmax} images (max = {nims.max()})! sidx = {np.flatnonzero(flag)}')

    #> array width, grown so no image is dropped
    jw = max(jmax, nims.max(initial=0))                      # images per source

    #> grouping roots by source
    order = np.argsort(sidx, kind='stable')
    sidx, x, y, detA = sidx[order], x[order], y[order], detA[order]

    #> slot of each root within its source (0, 1, 2, ...)
    slot = np.arange(len(sidx)) - np.repeat(np.cumsum(nims) - nims, nims)

    #> filling (S, jw) arrays
    ims = np.full((nsrcs, jw, 2), np.nan)                    # arcsec
    mu  = np.full((nsrcs, jw), np.nan)                       # signed mags
    ims[sidx, slot, 0] = x
    ims[sidx, slot, 1] = y
    mu[sidx, slot]     = 1/detA

    return {'images': ims, 'mu': mu, 'nims': nims, 'flag': flag} # arcsec, signed mags, counts, bool


#> pads (S, j, ...) arrays w/ nans along axis=1 to width w
def pad(a, w): 
    shape = (a.shape[0], w - a.shape[1]) + a.shape[2:]     # (S, w - j, ...)
    nans  = np.full(shape, np.nan)                         # nan columns
    return np.concatenate([a, nans], axis=1)               # (S, w, ...)


#> merges points of the same source closer than tol
def merge(sidx, x, y, tol, *extra):

    #> sorting by source, then x, then y
    order = np.lexsort((y, x, sidx))
    sidx, x, y = sidx[order], x[order], y[order]
    extra = [e[order] for e in extra] # extra arrays follow the same order

    #> flagging later points within tol of an earlier kept point (up to 15 neighbours back)
    dup = np.zeros(len(x), dtype=bool)
    for lag in range(1, 16):
        
        #> if end is reached
        if lag >= len(x): break

        #> point i vs point i-lag: same source + closer than tol
        same = (sidx[lag:] == sidx[:-lag]) & (np.hypot(x[lag:]-x[:-lag], y[lag:]-y[:-lag]) < tol)

        #> duplicate only if the earlier point is itself kept
        dup[lag:] |= same & ~dup[:-lag]

    #> keeping non-duplicates
    keep = ~dup
    return (sidx[keep], x[keep], y[keep], *[e[keep] for e in extra])


""" #> CRITICAL CURVES ===============
================================== """

#> returns tangential critical curve points
def caustic_points(xg, yg, bprof, lamt, lens=None):
    
    #> imports
    from skimage import measure
    
    #> declarations
    arc_pix = xg[0,1] - xg[0,0]
    
    #> finding lamt = 0
    cs = measure.find_contours(lamt, 0.0)
    
    #> if no critical curve
    if not cs: return None
    cc = max(cs, key=len)
    
    #> tangential critical curve [arcsec]
    tx = xg[0,0] + (cc[:,1] * arc_pix)
    ty = yg[0,0] + (cc[:,0] * arc_pix)
    
    #> deflection angles at tcc
    ax, ay = profiles.alpha_points(tx, ty, bprof, lens)
    
    #> back-projecting
    return np.column_stack((tx - ax, ty - ay)) # arcsec


#> tangential caustic of a galaxy
def tcaustic(bprof, nph=100):
    
    #> lens-plane grid
    w = np.arange(-nph, nph, 1, dtype=float) / bprof['pix_arc'] # arcsec
    xg, yg = np.meshgrid(w, w)
    
    #> tangential eigenvalue
    _, _, axx, axy, ayx, ayy = profiles.alpha_jac_points(xg, yg, bprof)
    kappa = 0.5*(axx + ayy)
    gamma = np.hypot(0.5*(axx - ayy), 0.5*(axy + ayx))
    lamt  = 1 - kappa - gamma
    
    return caustic_points(xg, yg, bprof, lamt) # arcsec


#> area enclosed by the tangential critical curve (longest lamt = 0 contour) [arcsec^2]
def tcrit_area(xg, yg, lamt):
    
    #> imports
    from skimage import measure
    
    #> lamt = 0 contours, (row, col) indices [pix]
    cs = measure.find_contours(lamt, 0.0)
    if len(cs) == 0 or len(max(cs, key=len)) < 4: return np.nan  # no (or unresolved) curve
    
    #> longest curve: pix --> arcsec
    arc_pix = xg[0,1] - xg[0,0]                                  # arcsec/pix
    return poly_area(max(cs, key=len) * arc_pix)                 # arcsec^2


#> logarithmic slope g of the circularly averaged convergence at radius ER (kappa ~ theta^(1-g); SIS: g = 2) []
def ring_slope(bprof, ER, frac=0.05, ntheta=64):
    
    #> no einstein radius
    if not np.isfinite(ER) or ER <= 0: return np.nan
    
    #> circles just inside + outside ER (lens center at 0, 0)
    phi  = np.linspace(0, 2*np.pi, ntheta, endpoint=False)    # rad
    r    = ER*np.array([1 - frac, 1 + frac])                   # arcsec
    x, y = r[:,None]*np.cos(phi)[None,:], r[:,None]*np.sin(phi)[None,:] # arcsec
    
    #> circularly averaged convergence on each circle
    _, _, axx, axy, ayx, ayy = profiles.alpha_jac_points(x, y, bprof)
    kap = (0.5*(axx + ayy)).mean(axis=1)
    
    #> slope between the two circles
    return float(1 - np.log(kap[1]/kap[0]) / np.log(r[1]/r[0]))


#> distance of each point to a closed polygon: nearest point on its segments [arcsec]
def poly_dist(poly, pts, chunk=2000):
    
    #> segments P_k --> P_k+1 (closed)
    d  = np.roll(poly, -1, axis=0) - poly      # (M, 2) arcsec
    dd = np.sum(d**2, axis=1)                  # (M,) arcsec^2
    dd = np.where(dd > 0, dd, 1.0)             # zero-length segments --> endpoint
    
    #> sources in chunks (bounded memory)
    dist = np.empty(len(pts))
    for i in range(0, len(pts), chunk):
        
        #> source relative to each segment start
        rel = pts[i:i+chunk,None,:] - poly[None,:,:]        # (n, M, 2) arcsec
        
        #> fraction along each segment of the closest point, kept on the segment
        t = np.clip(np.sum(rel*d[None], axis=2) / dd, 0, 1) # (n, M)
        
        #> distance to that closest point, nearest segment
        near = rel - t[:,:,None]*d[None]                    # (n, M, 2) arcsec
        dist[i:i+chunk] = np.min(np.hypot(near[:,:,0], near[:,:,1]), axis=1)
    
    return dist # arcsec


#> returns the source's proximity to the tangential caustic
def tcaus_prox(xg, yg, bprof, lamt, srcs):
    
    #> getting tcaus points
    tcaus = caustic_points(xg, yg, bprof, lamt)
    
    #> no tangential caustic
    if tcaus is None or len(tcaus) < 4: 
        return np.full(len(srcs), np.nan), np.full(len(srcs), np.nan)
    
    #> distance to the caustic segments
    dist = poly_dist(tcaus, np.asarray(srcs, dtype=float)) 
    
    #> dist and normalized dist
    return dist, dist / np.sqrt(poly_area(tcaus))   # arcsec, []


""" #> CAUSTIC AREAS =================
================================== """

#> critical curves (lam = 0) + caustics of one galaxy on a grid, tangential (t) & radial (r) [arcsec]
#> uses the longest curve of each; edge = a curve touches the grid edge (within pad pixels) or is not closed
def crit_caustics(xg, yg, bprof, jac=None, pad=2.0):
    
    #> imports
    from skimage import measure
    
    #> getting jacobian if not supplied
    if jac is None: jac = profiles.alpha_jac_points(xg, yg, bprof)
    _, _, axx, axy, ayx, ayy = jac
    
    #> declarations
    x0, y0  = xg[0,0], yg[0,0]                          # arcsec
    arc_pix = xg[0,1] - xg[0,0]                         # arcsec per pixel
    Ny, Nx  = xg.shape
    
    #> eigenvalues
    kappa = 0.5*(axx + ayy)
    gamma = np.hypot(0.5*(axx - ayy), 0.5*(axy + ayx))
    lams  = {'t': 1 - kappa - gamma,                    # tangential
             'r': 1 - kappa + gamma}                    # radial
    
    #> curves + caustics
    out = {'edge': False}
    for key, lam in lams.items():
        
        #> lam = 0 contours, (row, col) indices [pix]
        cs = measure.find_contours(lam, 0.0)
        out[f'n_{key}curve'] = len(cs)
        
        #> curve touching the grid edge or not closed
        for c in cs:
            if (np.any(c[:,1] <= pad) or np.any(c[:,1] >= Nx-1-pad) or
                np.any(c[:,0] <= pad) or np.any(c[:,0] >= Ny-1-pad) or not np.allclose(c[0], c[-1])):
                out['edge'] = True
        
        #> no curve (or unresolved: fewer than 4 contour points)
        if len(cs) == 0 or len(max(cs, key=len)) < 4:
            out[f'{key}crit'], out[f'{key}caus'] = None, None
            continue
        
        #> longest curve: pix --> arcsec (col = x, row = y)
        c  = max(cs, key=len)
        th = np.column_stack((x0 + c[:,1]*arc_pix,                       # arcsec
                              y0 + c[:,0]*arc_pix))                      # arcsec
        
        #> back-projecting, beta = theta - alpha
        ax, ay = profiles.alpha_points(th[:,0], th[:,1], bprof)          # arcsec
        out[f'{key}crit'] = th                                           # arcsec
        out[f'{key}caus'] = np.column_stack((th[:,0] - ax, th[:,1] - ay))# arcsec
    
    return out


#> area of a polygon (shoelace) [arcsec^2]
def poly_area(p):
    x, y   = p[:,0], p[:,1]                            # arcsec
    x1, y1 = np.roll(x, -1), np.roll(y, -1)            # next vertex, arcsec
    return 0.5 * abs(np.dot(x, y1) - np.dot(y, x1))    # arcsec^2


#> overlap area of two polygons [arcsec^2]
def overlap_area(a, b, n=1000):
    
    #> degenerate polygon (fewer than 4 points) --> no area
    if len(a) < 4 or len(b) < 4: return 0.0
    
    #> exact (shapely)
    try:
        from shapely.geometry import Polygon
        return Polygon(a).buffer(0).intersection(Polygon(b).buffer(0)).area
    
    #> estimate: fraction of a fine grid (over a's bounding box) inside both
    except ImportError:
        (xmin, ymin), (xmax, ymax) = a.min(axis=0), a.max(axis=0)
        gx, gy = np.meshgrid(np.linspace(xmin, xmax, n), np.linspace(ymin, ymax, n))
        pts    = np.column_stack((gx.ravel(), gy.ravel()))
        inside = Path(a).contains_points(pts) & Path(b).contains_points(pts)
        return inside.mean() * (xmax - xmin) * (ymax - ymin)


#> tangential caustic area [arcsec^2]
def t_area(caus):
    if caus['tcaus'] is None: return np.nan
    return poly_area(caus['tcaus'])


#> radial caustic area [arcsec^2]
def r_area(caus):
    if caus['rcaus'] is None: return np.nan
    return poly_area(caus['rcaus'])


#> naked-cusp area [arcsec^2]
def nc_area(caus):
    if caus['tcaus'] is None: return np.nan
    if caus['rcaus'] is None: return 0.0
    return max(t_area(caus) - overlap_area(caus['tcaus'], caus['rcaus']), 0.0)


#> quad area: tangential caustic inside the radial caustic [arcsec^2]
def q_area(caus):
    return t_area(caus) - nc_area(caus)


#> all caustic areas of one galaxy on a grid [arcsec^2]
def caustic_areas(xg, yg, bprof, **kwargs):
    
    #> curves + caustics
    caus = crit_caustics(xg, yg, bprof, **kwargs)
    
    return {'t_area':   t_area(caus),          # tangential caustic
            'r_area':   r_area(caus),          # radial caustic
            'nc_area':  nc_area(caus),         # naked cusps (3 images)
            'q_area':   q_area(caus),          # quads (5 images)
            'n_tcurve': caus['n_tcurve'],      # number of tangential curves
            'n_rcurve': caus['n_rcurve'],      # number of radial curves
            'edge':     caus['edge']}          # a curve touches the grid edge


""" #> RAY CAUSTICS ==================
================================== """

#> tangential + radial eigenvalues at points
def ray_lams(x, y, bprof, lens=None):
    _, _, axx, axy, ayx, ayy = profiles.alpha_jac_points(x, y, bprof, lens)
    kappa = 0.5*(axx + ayy)
    gamma = np.hypot(0.5*(axx - ayy), 0.5*(axy + ayx))
    return 1 - kappa - gamma, 1 - kappa + gamma


#> critical curves + caustics of one galaxy along rays from the lens center, tangential (t) & radial (r) [arcsec]
#> lam = 0 at the outermost - to + crossing of a coarse log scan, refined by illinois regula falsi
#> multi = a ray crosses the tangential curve more than once
def ray_caustics(bprof, **kwargs):
    
    #> kwargs
    nRay  = kwargs.get('n', 128)          # number of rays
    nPts  = kwargs.get('m', 200)          # coarse radii per ray
    iters = kwargs.get('iters', 8)        # regula falsi iterations
    rmin  = kwargs.get('rmin', 1e-6)      # innermost radius [arcsec]
    rmax  = kwargs.get('rmax', 60.0)      # outermost radius [arcsec]
    
    #> compiled lens
    lens = profiles.compile_lens(bprof)
    
    #> declarations
    phi  = 2 * np.pi * np.arange(nRay) / nRay                    # rad
    rs   = 10**np.linspace(np.log10(rmin), np.log10(rmax), nPts) # arcsec
    
    #> ray directions, tangential then radial
    c = np.tile(np.cos(phi), 2)
    s = np.tile(np.sin(phi), 2)
    
    #> coarse scan along each ray
    lt, lr = ray_lams(rs*c[:nRay,None], rs*s[:nRay,None], bprof, lens)
    lams   = np.vstack((lt, lr))
    
    #> sign changes of the tangential eigenvalue on each ray
    flips = np.diff(lt < 0, axis=1).sum(axis=1)
    
    #> outermost - to + crossing on each ray
    #  a = inner, b = outer
    up     = (lams[:,:-1] < 0) & (lams[:,1:] >= 0)  # finding flip in sign for each ray
    found  = up.any(axis=1)                         # where the sign flips
    i      = np.arange(2*nRay)                      # row indx
    j      = np.where(up, np.arange(nPts - 1), -1).max(axis=1) # setting flip indx
    j      = np.where(found, j, nPts - 2)           # fixing bad
    a, b   = rs[j], rs[j+1]                         # inner & outer radii [arcsec]
    fa, fb = lams[i,j], lams[i,j+1]                 # lambs at a & b
    
    #> no tangential curve on a ray --> not a quad
    out = {'tcrit': None,
           'tcaus': None,
           'rcrit': None,
           'rcaus': None,
           'multi': bool(flips.max() > 1)}
    if not found[:nRay].all(): return out
    
    #> illinois regula falsi, locating zeroes, i.e., caustics
    #  https://en.wikipedia.org/wiki/Regula_falsi#The_Illinois_algorithm
    side = np.zeros(2*nRay)
    for _ in range(iters):
        
        #> re-eval at linear 'x'-intercept
        r      = a - fa*(b - a)/(fb - fa)
        lt, lr = ray_lams(r*c, r*s, bprof, lens)
        
        #> finding sign 'x'-intercept is
        fr     = np.concatenate((lt[:nRay], lr[nRay:]))
        lo     = fr < 0                                    # on inner side
        a, fa  = np.where(lo, r, a), np.where(lo, fr, fa)  # if inner, replace a
        b, fb  = np.where(lo, b, r), np.where(lo, fb, fr)  # if outer, replace b
        fb     = np.where( lo & (side < 0), 0.5*fb, fb)    # if same side twice, half other
        fa     = np.where(~lo & (side > 0), 0.5*fa, fa)
        side   = np.where(lo, -1, 1)                       # recording side
    
    #> critical curves are 'found'
    #  backprojecting and getting caustics
    r      = a - fa*(b - a)/(fb - fa)
    x, y   = r*c, r*s
    ax, ay = profiles.alpha_points(x, y, bprof, lens)
    crit   = np.column_stack((x, y))
    caus   = np.column_stack((x - ax, y - ay))
    
    #> tangential curve, radial curve if found on every ray
    rad = found[nRay:].all()
    return out | {'tcrit': crit[:nRay],
                  'tcaus': caus[:nRay],
                  'rcrit': crit[nRay:] if rad else None,
                  'rcaus': caus[nRay:] if rad else None}


""" #> FERMAT =========================
================================== """

#> calculates the fermat potential
def fermat(x, y, source, bprof):
    
    #> getting lpot
    lpot = profiles.lpot_points(x, y, bprof) * u.arc_rad**2 # arcsec^2
    
    #> getting theta - beta
    xs_ = source[:,0,None]
    ys_ = source[:,1,None]
    
    #> calculating fermat
    return np.hypot(x - xs_, y - ys_)**2 / 2 - lpot


""" #> EINSTEIN RADIUS ===============
================================== """

#> ER calcualted from area of tangential cc
def ER_TCC(xg, yg, lamt):
    return np.sqrt(tcrit_area(xg, yg, lamt) / np.pi)

def ER_bprof(bprof, **kwargs):
    
    #> unpacking kwargs
    nph_ref = kwargs.get('nph_ref', 50)       # nph of bprof's pix_arc
    nph_ER  = kwargs.get('nph_ER',  50)       # nph for the einstein radius
    origin  = kwargs.get('origin', None)      # disk center [arcsec]
    if origin is None: origin = (bprof['hern'][0]['x0'], bprof['hern'][0]['y0'])
    
    #> coarse grid
    pix_ER = bprof['pix_arc'] * nph_ER / nph_ref # pix/arcsec
    wc     = np.arange(-nph_ER, nph_ER, 1, dtype=float) / pix_ER
    xc, yc = np.meshgrid(wc + origin[0], wc + origin[1])
    
    #> getting alpha and jac points
    _, _, axx, axy, ayx, ayy = profiles.alpha_jac_points(xc, yc, bprof)
    
    #> kappa, gamma, and lamt
    kappa  = 0.5*(axx + ayy)
    gamma1 = 0.5*(axx - ayy)
    gamma2 = 0.5*(axy + ayx)
    lamt   = 1 - kappa - np.hypot(gamma1, gamma2)
    
    #> einstein radius
    ER = ER_TCC(xc, yc, lamt) # arcsec
    
    return ER

#> pixel scale [pix/arcsec] that puts the ER at r_pix_percentage of nph
def pixel_scale(ER, nph=50, r_pix_percentage=0.5):
    return np.divide(nph*r_pix_percentage, ER,
                     out=np.full_like(ER,np.nan),
                     where=ER > 0)

""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    print('> '+os.path.basename(__file__),'\n')
    
    
    
    # end
# thank
