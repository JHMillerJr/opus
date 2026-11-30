#> name: radialprof.py
#> author: John Miller Jr
#> descrp: measures the 2D radial density profile for Opus lenses

""" #> IMPORTS =======================
================================== """

#> standard imports
import numpy as np
from copy import deepcopy
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import RectBivariateSpline as spline

#> modules
import cosmology
from modules.units import u; u=u()
import modules.error as error 

#> declarations
fontsize = 15
labelpad = 10
fig_loc = 'figures/'
dpi = 600


""" #> DECLARATIONS ==================
================================== """

#> profile keys for params
PROF_KEYS = ['nfw', 'hern', 'mult', 'ex', 'tnfw', 'ms']

#> non-profile keys of ranges
GLOBAL_KEYS = ['zl', 'zs', 'pix_arc', 'angDist', 'sigCrit']



""" #> RADIAL PROF FIT ===============
================================== """

#> finds power-law slope to radial prof
def radialprof_slope(log_r_arc, log_kappa_2d_r):
        return np.polyfit(log_r_arc, log_kappa_2d_r, 1)


""" #> RADIAL PROF ===================
================================== """

#> calculates the radial profile of a lens from a grid
#> can also interpolate kappa, R_eff in kpc
def grid_radialprof(kappa, R_eff, pix_arc, zl, **kwargs):
    
    #> declarations
    ny, nx = kappa.shape       # shape of kappa
    nph = nx / 2               # width / 2
    
    #> kwargs
    interp = kwargs.get('interp', 1)                    # how file to interpolate (1, 2, etc.)
    plot = kwargs.get('plot', False)                    # plot flag
    outFile = kwargs.get('outFile', False)              # where to save file
    center = kwargs.get('center', (nph, nph))           # center of summation (theta=0 on the np.arange(-nph, nph) grid)
    
    #> checking for errors
    if nx != ny: error.phrase('kappa grid is not square')
    if int(nph) != nph: error.phrase('nph is not an integer')
    else: nph = int(nph)
    if int(interp) != interp: error.phrase('interp is not an integer')
    else: interp = int(interp)
    if interp < 1: error.phrase('interp must be >= 1')
    
    #> grid coordinates relative to center
    x0, y0 = center
    x = np.arange(nx) - x0
    y = np.arange(ny) - y0
    
    #> interpolating kappa
    f_kappa = spline(y, x, kappa)
    
    #> interpolated grid
    if interp > 1:
        x_interp = np.linspace(x[0], x[-1], (nx-1)*interp + 1)
        y_interp = np.linspace(y[0], y[-1], (ny-1)*interp + 1)
        kappa_interp = f_kappa(y_interp, x_interp)
    else: # no interp
        x_interp, y_interp = x, y
        kappa_interp = kappa
    
    #> radial grid
    xx, yy = np.meshgrid(x_interp, y_interp)
    rr = np.sqrt(xx**2 + yy**2)
    
    #> radial bins
    r_max = rr.max()                         # maximum r value
    dr = 1 / interp                          # dr width
    r_edges = np.arange(0, r_max + dr, dr)   # edges of pixel
    r_bin = (r_edges[:-1] + r_edges[1:]) / 2 # center of pixel

    #> assigning pixels (in grid) to radial bins
    inds = np.digitize(rr.flatten(), r_edges) - 1
    
    #> more declarations (eat me)
    kappa_r_bin     = np.zeros(len(r_bin))
    kappa_r_bin_pop = np.zeros(len(r_bin))
    
    #> iterating through grid
    for i in range(len(r_bin)):
        
        #> getting mask
        mask = (inds == i)
        
        #> saving to bin
        kappa_r_bin[i] = np.sum(kappa_interp.flatten()[mask])
        kappa_r_bin_pop[i] = np.sum(mask)
    
    #> removing empty bins
    mask = kappa_r_bin_pop > 0
    r_bin = r_bin[mask]
    kappa_r_bin = kappa_r_bin[mask]
    kappa_r_bin_pop = kappa_r_bin_pop[mask]
    
    #> normalizing
    kappa_2d_r = kappa_r_bin / kappa_r_bin_pop
    
    #> converting
    r_arc = r_bin / pix_arc                                           # pix-->arcsec
    R_eff_arc = (R_eff / 1000) / cosmology.angDist(0, zl) * u.arc_rad # kpc-->arcsec
    print(R_eff_arc)
    
    #> removing small radii
    percent = 10
    
    #> checking that the fit window (up to 1.1 R_eff) is inside the grid (largest full circle)
    r_grid = nph / pix_arc                                            # arcsec
    if (1+percent/100) * np.max(R_eff_arc) > r_grid:
        error.highlight(f'R_eff = {float(np.max(R_eff_arc)):.2f} arcsec is not within the grid (half-width = {r_grid:.2f} arcsec); increase nph')
        return r_arc, kappa_2d_r, np.nan, np.nan
    log10Rmin = np.log10((1-percent/100) * R_eff_arc)
    log10Rmax = np.log10((1+percent/100) * R_eff_arc)
    log_r_arc = np.log10(r_arc)
    print(log_r_arc)
    print(log10Rmin, log10Rmax)
    log_kappa_2d_r = np.log10(kappa_2d_r)
    log_mask = (log_r_arc > log10Rmin) & (log_r_arc < log10Rmax)
    
    #> calculating power law
    gamma, norm = radialprof_slope(log_r_arc[log_mask], log_kappa_2d_r[log_mask])
    
    #> plotting
    if plot:
        
        #> initializing plot
        fig, ax = plt.subplots(1,1,figsize=(6,6))
        ax.grid(ls=':', alpha=0.5)
        ax.set_title('Circularly Averaged Kappa', fontsize=fontsize, fontweight='bold')
        ax.set_xlabel(r'$\mathbf{log_{10} r ~[arcsec]}$', fontsize=fontsize, labelpad=labelpad)
        ax.set_ylabel(r'$\mathbf{log_{10} \kappa(r)}$', fontsize=fontsize, labelpad=labelpad)
        
        #> plotting!
        ax.plot(log_r_arc, gamma*log_r_arc + norm, c='r', ls=':', lw=3, label=r'$\gamma=$'+f'{gamma:.2f}')
        ax.plot(log_r_arc, log_kappa_2d_r, c='k', lw=4, alpha=1)
        
        ax.legend(fontsize=fontsize)
        
        #> saving and closing
        outFile = kwargs.get('outFile', None)
        if outFile is not None: 
            plt.savefig(fig_loc + outFile + '.png', dpi=dpi, bbox_inches='tight')
    
    return r_arc, kappa_2d_r, gamma, norm


#> calculates the radial profile of a lens analytically (circle sampling, no grid)
#> kappa is averaged around circles of radius r centered on the hernquist profile, then fit over [rmin, rmax]*R_eff
def analytic_radialprof(bprofiles, **kwargs):
    
    #> imports
    import profiles
    
    #> kwargs
    rmin    = kwargs.get('rmin', 0.001)     # inner edge of the fit window [R_eff]
    rmax    = kwargs.get('rmax', 10.0)      # outer edge of the fit window [R_eff]
    nr      = kwargs.get('nr', 50)          # number of radii (log-spaced)
    ntheta  = kwargs.get('ntheta', 64)      # number of angles per circle
    plot    = kwargs.get('plot', True)      # plot flag
    outFile = kwargs.get('outFile', None)   # where to save file
    profs   = kwargs.get('profs', None)     # what profiles to include (None=all)
    fit     = kwargs.get('fit', False)      # if to fit the radial density profile
    subhalo = kwargs.get('subhalo', 0)      # index of subhalo to use
    
    #> adjusting plot
    if outFile is not None: plot = True
    
    #> one galaxy --> list
    if isinstance(bprofiles, dict): bprofiles = [bprofiles]
    
    #> checking requested profiles exist (one name or a list)
    if profs is not None:
        profs = list(np.atleast_1d(profs))
        bad   = [p for p in profs if p not in PROF_KEYS]
        if len(bad) > 0: error.phrase(f'The prof(s) {bad} do not exist. These exist: {PROF_KEYS}')
    numGals = len(bprofiles)
    
    #> declarations
    th      = np.linspace(0, 2*np.pi, ntheta, endpoint=False)   # rad
    r_arc   = np.zeros((numGals, nr))                           # arcsec
    kappa_r = np.zeros((numGals, nr))                           # --
    gamma   = np.zeros(numGals)                                 # slope of log kappa vs log r
    norm    = np.zeros(numGals)                                 # intercept
    
    #> iterating thru galaxies
    for i, b in enumerate(bprofiles):
        
        #> copying
        b = deepcopy(b)
        
        #> adjusting if requesting specific profiles
        if profs is not None:
                
            #> removing other keys
            keys = list(b.keys())
            for key in keys:
                if key not in profs and key not in GLOBAL_KEYS:
                    b.pop(key)
            
            #> keeping indexed subhalo
            if 'tnfw' in profs:
                tnfw = b['tnfw'][0]
                n_sub = len(tnfw['x0'])
                if subhalo >= n_sub: error.phrase(f'subhalo = {subhalo}, but there are only {n_sub} subhalos')
                for key in tnfw: tnfw[key] = tnfw[key][subhalo:subhalo+1]
                    
            #> adjusting origin & radius
            if 'hern' in profs:
                x0 = b['hern'][0].get('x0', 0.0)
                y0 = b['hern'][0].get('y0', 0.0)
                R_eff = cosmology.kpc_to_arcsec(b['hern'][0]['radius'], b['zl'])
            elif 'nfw' in profs:
                x0 = b['nfw'][0].get('x0', 0.0)
                y0 = b['nfw'][0].get('y0', 0.0)
                R_eff = cosmology.kpc_to_arcsec(b['nfw'][0]['radius'], b['zl'])
            elif 'tnfw' in profs:
                x0 = tnfw['x0'][0]
                y0 = tnfw['y0'][0]
                R_eff = cosmology.kpc_to_arcsec(tnfw['rs'][0], b['zl'])
            else: error.phrase(f'profs = {profs} needs nfw, hern or tnfw (sets the center & radius)')

        else: # uses all given if 
            
            #> getting radius and center of hernquist
            hern  = b['hern'][0]
            R_eff = cosmology.kpc_to_arcsec(hern['radius'], b['zl'])
            x0 = hern.get('x0', 0.0)
            y0 = hern.get('y0', 0.0)
            
        
        #>>># CALCULATES R_PROF #<<<#
        
        #> circles of radius r (log-spaced over the fit window)
        r = R_eff * np.logspace(np.log10(rmin), np.log10(rmax), nr)          # arcsec
        x = x0 + r[:,None]*np.cos(th)[None,:]                                # arcsec, (nr, ntheta)
        y = y0 + r[:,None]*np.sin(th)[None,:]                                # arcsec, (nr, ntheta)
        
        #> kappa on each circle (analytic jacobian), averaged over angle
        _, _, axx, _, _, ayy = profiles.alpha_jac_points(x, y, b)
        kappa = 0.5*(axx + ayy)                                              # (nr, ntheta)
        
        #> saving + power-law fit
        r_arc[i], kappa_r[i] = r, kappa.mean(axis=1)
        if fit: gamma[i], norm[i] = radialprof_slope(np.log10(r_arc[i]), np.log10(kappa_r[i]))
    
    #> plotting (first 10 galaxies)
    if plot:
        
        #> imports
        import matplotlib.ticker as ticker
        
        #> declarations
        tick_width = 1
        
        #> initializing plot
        fig, ax = plt.subplots(1,1,figsize=(6,6))
        ax.grid(ls=':', alpha=0.5)
        ax.set_title('Circularly Averaged Kappa', fontsize=fontsize, fontweight='bold')
        ax.set_xlabel(r'$\mathbf{log_{10} r ~[arcsec]}$', fontsize=fontsize, labelpad=labelpad)
        ax.set_ylabel(r'$\mathbf{log_{10} \kappa(r)}$', fontsize=fontsize, labelpad=labelpad)
        
        #> plotting!
        for i in range(min(numGals, 10)):
            lr = np.log10(r_arc[i])
            ax.plot(lr, np.log10(kappa_r[i]), lw=4, alpha=0.5, c=f'C{i}')
            if fit: ax.plot(lr, gamma[i]*lr + norm[i], ls=':', lw=2, c=f'C{i}', label=r'$\gamma=$'+f'{gamma[i]:.2f}')
        
        #> adjusting tick width
        ax.xaxis.set_major_locator(ticker.MultipleLocator(tick_width))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(tick_width))
        # ax.xaxis.set_major_locator(ticker.MultipleLocator(tick_width/2))
        # ax.yaxis.set_major_locator(ticker.MultipleLocator(tick_width/2))
        
        if fit: ax.legend(fontsize=fontsize)
        
        #> saving and closing
        if outFile is not None: 
            plt.savefig(fig_loc + outFile + '.png', dpi=dpi, bbox_inches='tight')
        plt.show()
    
    return r_arc, kappa_r, gamma, norm # arcsec, --, --, --


""" #> BATCH FROM FILE ===============
================================== """

#> calculates the 2d density profile from a batch of galaxies
def batchRadialProfs(folder, **kwargs):
    
    #> imports
    import glob
    
    #> kwargs
    plot = kwargs.get('plot', False)
    
    #> getting bprofiles from folder
    files = glob.glob(folder+'*bprofiles*.npy')
    if len(files) != 1:      # if not singlar bprofiles file
        if len(files) == 0: error.phrase(f'No bprofiles in {folder}')
        if len(files) > 1: error.phrase(f'Multiple bprofiles in {folder}')
    file = files[0] # reducing to one
    
    #> loading file
    bprofiles = np.load(file, allow_pickle=True)

    #> getting redshifts
    redshifts, R_effs = [], []
    for i, b in enumerate(bprofiles):
        redshifts.append([b['zl'], b['zs']])
        R_effs.append([b['hern'][0]['effrad']])
    redshifts = np.array(redshifts)
    R_effs = np.array(R_effs)
    
    #> calculating power-law slopes (analytic, circle sampling)
    _, _, gamma, _ = analytic_radialprof(bprofiles, **(kwargs | {'plot': False, 'fit': True}))
    slopes = gamma[:,None]
        
    #> plotting
    if plot:
        
        #> initializing plot
        fig, ax = plt.subplots(1,1, figsize=(6,6))
        ax.grid(ls=':', alpha=0.5)
        ax.set_xlabel(r'$\mathbf{\gamma}$', fontsize=fontsize, labelpad=labelpad)
        ax.hist(slopes)
        
        plt.show()
        
    print(slopes)
    print(np.mean(slopes))
    print(np.std(slopes))
    return


""" #> MASS ==========================
================================== """

#> returns mass within radius (default=einstein)
def mass_within(bprof, radius='ER', **kwargs):
    
    #> imports
    import profiles
    import newtlens
    
    #> unpacking kwargs
    nph     = kwargs.get('nph', 50)
    nph_ref = kwargs.get('nph_ref', 50)       # nph of bprof's pix_arc
    nph_ER  = kwargs.get('nph_ER', 50)        # nph for the einstein radius
    origin  = kwargs.get('origin', None)      # disk center [arcsec]
    if origin is None: origin = (bprof['hern'][0]['x0'], bprof['hern'][0]['y0'])
    
    #> scaling pix_arc with nph
    pix_arc = bprof['pix_arc'] * nph / nph_ref # pix/arcsec
    
    #> grid
    w = np.arange(-nph, nph, 1, dtype=float) / pix_arc
    xg, yg = np.meshgrid(w, w)
    
    #> shiffting
    xg += origin[0]
    yg += origin[1]
    rr = np.sqrt((xg - origin[0])**2 + (yg - origin[1])**2)
    
    #> einstein radius from a coarse grid
    if radius in ['ER']:
        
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
        ER = newtlens.ER_TCC(xc, yc, lamt) # arcsec
    
    #> given radius
    elif isinstance(radius, (int, float)): ER = float(radius)
    else: error.phrase('Please set radius="ER" or int/float value')
    
    #> summing kappa (only the points inside the disk)
    mask = rr <= ER
    _, _, axx, _, _, ayy = profiles.alpha_jac_points(xg[mask], yg[mask], bprof)
    ttl_kappa = np.sum(0.5*(axx + ayy))
    
    #> pixel area
    dA = (bprof['angDist'] / u.arc_rad / pix_arc)**2 # kpc^2
    
    #> converting to mass
    mass = ttl_kappa * dA * bprof['sigCrit'] # solMass
    
    if kwargs.get('return_ER', False): return mass, ER
    return mass

#> returns the subhalo mass fraction within a certain radius (default=einstein)
def subhalo_mass_frac(bprof, radius='ER', **kwargs):
    
    #> imports
    from params import GLOBAL_KEYS
    
    #> separates subhalos from mainlens
    main, sub = {}, {}
    for key in bprof.keys():
        
        #> adding general info
        if key in GLOBAL_KEYS:
            main[key] = bprof[key]
            sub[key]  = bprof[key]
        
        #> subhalos
        if key in ['tnfw']:
            sub[key] = bprof[key]
        else:
            main[key] = bprof[key]
            
    #> unpacking kwargs
    nph_ER = kwargs.get('nph_ER', 50)   # nph for the einstein radius
    
    #> einstein radius (coarse grid) + center of the full lens
    kwargs |= {'origin': (bprof['hern'][0]['x0'], bprof['hern'][0]['y0'])}
    if radius in ['ER']: _, ER = mass_within(bprof, radius='ER', return_ER=True, **(kwargs | {'nph': nph_ER}))
    else:                ER    = float(radius)
    
    #> getting two masses (same disk)
    sub_mass  = mass_within(sub , radius=ER, **kwargs)
    main_mass = mass_within(main, radius=ER, **kwargs)
    ttl_mass  = main_mass + sub_mass
    
    #> subhalo mass fraction
    shmf = sub_mass / main_mass
    
    return {'ttl':  np.log10(ttl_mass), 
            'main': np.log10(main_mass), 
            'sub':  np.log10(sub_mass), 
            'shmf': shmf}

""" #> MAIN ==========================
================================== """

#> main function
if __name__ == '__main__':
    
    #> name
    import os
    print('> '+os.path.basename(__file__))
    
    import generate
    import params
    import plot
    
    if False:
        bprof = params.bprofiles(1, ranges=params.toggleParams(generate.galProfiles(mult=[], ex=False)), 
                                 redshifts=np.array([[0.5, 1.0]]))[0]
        kappa = plot.lensMaps(bprof)['kappa']
        plot.kappa(bprof)
        
        grid_radialprof(kappa, bprof['hern'][0]['effrad'], bprof['pix_arc'], bprof['zl'], plot=True)
    
    folder = './data/+unsorted/26081312592309/'
    batchRadialProfs(folder, plot=True)
    
    # end
# thank