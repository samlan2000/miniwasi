import copy
import warnings

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from . import resampling as _siop      # module; 'resampling' is also an argument of MiniWasi

# Parameters of the model: NAP (Type I and II), CDOM and the 7 phytoplankton classes
PHYTO = [f"C_{i}" for i in range(7)]
PARAMS = ["C_x", "C_mie", "C_y", *PHYTO]
DEFAULT_BOUNDS = {"C_x": (0, 100), "C_mie": (0, 100), "C_y": (0, 10), **{c: (0, 50) for c in PHYTO}}

# Subsurface remote sensing reflectance r_rs = f_rs * wb (Albert and Mobley 2003, as in WASI):
#   f_rs = F_GEO_0 (1 + F_GEO_SUN / cos(sza_w)) (1 + F_GEO_VIEW / cos(vza_w)) * (1 + F_POLY_1 wb - F_POLY_2 wb^2 + F_POLY_3 wb^3)
F_GEO_0, F_GEO_SUN, F_GEO_VIEW = 0.0512, 0.1098, 0.4021
F_POLY_1, F_POLY_2, F_POLY_3 = 4.6659, 7.8387, 5.4571
T_REF = 20                      # reference temperature [deg C] of the water absorption spectrum
VZA_MIN = 0.0001                # [deg]; vza = 0 is replaced by this (Fresnel reflectance 0/0 at nadir)

# Intermediate results of forward() kept on the model (dropped before copying it to worker processes)
_FORWARD_ATTRS = ("a_cdom", "a_phy", "a_nap", "a_wc", "a", "bb_phy", "bb_nap", "bb_wc", "bb", "wb",
                  "f_rs_geometry", "f_rs_poly", "r_rs_below", "xi", "R_rs", "Kd")


class MiniWasi:
    """
    Vectorised WASI-type bio-optical model for optically deep water (WASI: Gege 2004, 2014), with a
    batched, bounded Levenberg-Marquardt inversion (invert) and analytic derivatives.

    Concentrations (arguments of forward and invert): C_0 ... C_6 phytoplankton classes [mg m-3]
    (C_0 mean phytoplankton of Lake Constance, C_1 cryptophyta, C_2 cyanobacteria (PE), C_3 diatoms,
    C_4 dinoflagellates, C_5 green algae, C_6 cyanobacteria (PC); files in resampling.py), C_x NAP Type I [g m-3],
    C_mie NAP Type II [g m-3], C_y CDOM absorption at 440 nm [m-1].

    Bands:
    wavelengths:      band centres [nm]; default 400, 401, ..., 900 nm
    FWHMs:            band widths [nm], one number or one per band; None: from the band spacing
    resampling:       "bandresampler" (default, as earlier miniwasi versions) or "wasi" (as WASI 7),
                      see resampling.py

    Conditions (scalars, or one value per spectrum; can be changed with set_conditions):
    T:                water temperature [deg C] (WASI T_W); default 20
    sza, vza:         sun zenith and viewing angle [deg]; defaults 30 and 0

    Model constants (WASI names in brackets):
    bb_phy_spec:      specific backscattering of phytoplankton at 526 nm [m2 mg-1] (bb*_ph); 0.001
    bb_nap_spec:      specific backscattering of NAP Type I [m2 g-1] (bb*_X); 0.0086
    bb_mie_spec:      specific backscattering of NAP Type II at 500 nm [m2 g-1] (bb*_Mie); 0.0042
    n:                exponent of the NAP Type II backscattering, (lambda/500)^n; -1
    a_nap_spec_440nm: specific absorption of NAP at 440 nm [m2 g-1] (a*_NAP(440)); 0.041
    s_cdom, s_nap:    spectral slopes of CDOM and NAP absorption [nm-1] (S, S_NAP); 0.014, 0.011
    a_cdom_norm_from_file: normalised CDOM absorption from the file Y_Gauss.aN instead of exp(-s_cdom (lambda - 440))
    b:                backscattering coefficient of pure water at 500 nm [m-1] (b_1 / 2 for fresh water); 0.00111
    sigma:            reflection factor of downwelling irradiance (sigma_Ed); 0.03
    sigma_Lu:         reflection factor of upwelling radiance (sigma_L^-): a number (0.02, as WASI), or
                      "fresnel" (Fresnel reflectance at the viewing angle, Eq. 2.24 of the WASI 7 manual)
    nw:               refractive index of water; 1.33
    Q:                ratio of upwelling irradiance to radiance [sr]; 5
    rho_u:            reflection factor for upwelling irradiance (rho_u); 0.54

    Above-water R_rs = xi * r_rs / (1 - rho_u * Q * r_rs) with xi = (1 - sigma)(1 - sigma_Lu) / nw^2 (as in WASI).
    """

    def __init__(self, wavelengths=None, FWHMs=1,
                 T=20, vza=0, sza=30,
                 bb_nap_spec=0.0086, bb_mie_spec=0.0042, a_nap_spec_440nm=0.041, bb_phy_spec=0.001,
                 s_cdom=0.014, s_nap=0.011, n=-1, b=0.00111, sigma_Lu=0.02, sigma=0.03, nw=1.33, Q=5,
                 rho_u=0.54, a_cdom_norm_from_file=False, resampling="bandresampler"):

        self.wavelengths = np.asarray(np.arange(400, 901) if wavelengths is None else wavelengths, dtype=float)
        self.resampling = resampling

        self.bb_nap_spec = bb_nap_spec      # specific backscattering of NAP Type I, C_x (WASI bb_X)
        self.bb_mie_spec = bb_mie_spec      # specific backscattering of NAP Type II, C_mie, at 500 nm (WASI bb_Mie)
        self.a_nap_spec_440nm = a_nap_spec_440nm
        self.bb_phy_spec = bb_phy_spec
        self.s_cdom = s_cdom
        self.s_nap = s_nap
        self.n = n
        self.b = b
        self.sigma = sigma
        self.nw = nw
        self.Q = Q
        self.rho_u = rho_u
        # Reflection factor for upwelling radiance at the water surface (WASI: sigma_Lu, sigma_L^-),
        # used in R_rs = (1 - sigma_Ed)(1 - sigma_Lu)/n_W^2 * ...:
        #   a number (scalar or one value per observation; WASI default: constant 0.02), or
        #   "fresnel": Fresnel reflectance at the viewing angle (Eq. 2.24 of the WASI7 manual),
        #              recomputed in set_conditions() whenever vza changes.
        # The user setting is kept separately from the value in use (self.sigma_Lu).
        if isinstance(sigma_Lu, str) and sigma_Lu != "fresnel":
            raise ValueError(f'sigma_Lu must be a number or "fresnel", not {sigma_Lu!r}.')
        self._sigma_Lu_setting = sigma_Lu

        # SIOPs and water data from the WASI7 files in miniwasi/data (see resampling.py),
        # resampled to the sensor bands; resampling="bandresampler" (default, mirrors earlier
        # miniwasi versions) or "wasi" (Gaussian band response as in WASI)
        # Normalized CDOM absorption (1 at 440 nm): file (Gaussian model) or exponential
        method = self.resampling
        self.a_cdom_norm = (_siop.resample(_siop.CDOM_NORM, self.wavelengths, FWHMs, method=method)
                         if a_cdom_norm_from_file
                         else np.exp(-self.s_cdom*(self.wavelengths-440)))

        # Normalized NAP absorption (1 at 440 nm)
        self.a_nap_norm = np.exp(-self.s_nap*(self.wavelengths-440))

        # Absorption of pure water at 20 degC
        self.a_w_res = _siop.resample(_siop.WATER, self.wavelengths, FWHMs, method=method)
        # Specific absorption of the 7 phytoplankton classes C_0 ... C_6 (resampling.py, PHYTO):
        # 6 WASI7 classes + CYANO_PC; shape (L, 7)
        self.a_phy_spec_res = _siop.resample_phyto(self.wavelengths, FWHMs, method=method)
        # Normalized backscattering of phytoplankton
        self.bb_phy_norm_res = _siop.resample(_siop.BB_PHY_NORM, self.wavelengths, FWHMs, method=method)
        # Temperature gradient of pure water absorption
        self.da_w_dT_res = _siop.resample(_siop.DAW_DT, self.wavelengths, FWHMs, method=method)

        # Backscattering of water: b is salinity-dependent
        self.bb_w = self.b * (self.wavelengths/500)**(-4.32)

        # Derivatives of a and bb with respect to each concentration.
        # The model is linear in all C_* at the IOP level, so these are constant spectra.
        a_nap_unit = self.a_nap_spec_440nm * self.a_nap_norm
        bb_phy_unit = self.bb_phy_spec * self.bb_phy_norm_res
        self.da_dC = {'C_x': a_nap_unit, 'C_mie': a_nap_unit, 'C_y': self.a_cdom_norm}
        self.dbb_dC = {'C_x': self.bb_nap_spec * np.ones(self.wavelengths.shape),
                       'C_mie': self.bb_mie_spec * (self.wavelengths / 500)**self.n,
                       'C_y': np.zeros(self.wavelengths.shape)}
        for i, name in enumerate(PHYTO):
            self.da_dC[name] = self.a_phy_spec_res[:, i]
            self.dbb_dC[name] = bb_phy_unit

        # Geometry- and temperature-dependent constants
        self.set_conditions(T=T, vza=vza, sza=sza)


    def set_conditions(self, T=None, vza=None, sza=None):
        """
        Set water temperature [degC], viewing angle and sun zenith angle [deg].
        Each may be a scalar or an array of shape (N,) (one value per observation).
        Arguments left as None keep their current value.
        """
        if T is not None:
            self.T = np.asarray(T, dtype=float)
        if vza is not None:
            vza = np.asarray(vza, dtype=float)
            self.vza = np.radians(np.where(vza != 0, vza, VZA_MIN))  # avoid 0/0 in the Fresnel reflectance
        if sza is not None:
            self.sza = np.radians(np.asarray(sza, dtype=float))

        # Viewing and sun zenith angle in water
        self.inwater_vza = np.arcsin(np.sin(self.vza)/self.nw)
        self.inwater_sza = np.arcsin(np.sin(self.sza)/self.nw)
        # Reflection factor for upwelling radiance at the air–water interface
        if isinstance(self._sigma_Lu_setting, str):     # "fresnel": Fresnel reflectance at the viewing angle
            num_sin = np.sin(self.vza - self.inwater_vza) ** 2
            den_sin = np.sin(self.vza + self.inwater_vza) ** 2
            num_tan = np.tan(self.vza - self.inwater_vza) ** 2
            den_tan = np.tan(self.vza + self.inwater_vza) ** 2
            self.sigma_Lu = 0.5 * (num_sin / den_sin + num_tan / den_tan) # ca. 0.02 (nadir)
        else:
            self.sigma_Lu = np.asarray(self._sigma_Lu_setting, dtype=float)

        sizes = {np.size(x) for x in (self.T, self.vza, self.sza, self.sigma_Lu)} - {1}
        if len(sizes) > 1:
            raise ValueError("T, vza, sza and sigma_Lu must be scalars or arrays of the same length.")
        self.n_obs = sizes.pop() if sizes else None   # None = shared by all spectra


    def defined_bands(self):
        """Boolean mask (L,) of the bands where all resampled SIOPs/water data are finite."""
        spectra = (self.a_w_res, self.a_phy_spec_res, self.bb_phy_norm_res, self.da_w_dT_res,
                   self.a_cdom_norm, self.a_nap_norm, self.bb_w)
        L = len(self.wavelengths)
        return np.all([np.all(np.isfinite(np.reshape(x, (L, -1))), axis=1) for x in spectra], axis=0)


    def band_subset(self, bands):
        """
        Copy of the model restricted to some bands (boolean mask or indices), without
        resampling the SIOPs again. invert() uses it to fit only the bands with weight > 0.
        """
        sub = copy.copy(self)
        for name in ('wavelengths', 'a_cdom_norm', 'a_nap_norm', 'a_w_res', 'a_phy_spec_res',
                     'bb_phy_norm_res', 'da_w_dT_res', 'bb_w'):
            setattr(sub, name, getattr(self, name)[bands])
        sub.da_dC = {k: v[bands] for k, v in self.da_dC.items()}
        sub.dbb_dC = {k: v[bands] for k, v in self.dbb_dC.items()}
        return sub


    def _per_obs(self, x, obs=None):
        """Prepare a condition for broadcasting against (..., L): scalars stay scalars,
        per-observation arrays become (N, 1), optionally restricted to the observations `obs`."""
        if np.ndim(x) == 0 or np.size(x) == 1:
            return np.asarray(x).reshape(())
        x = np.asarray(x) if obs is None else np.asarray(x)[obs]
        return x[:, None]


    def forward(self, C_x=0, C_mie=0, C_y=0, C_0=0, C_1=0, C_2=0, C_3=0, C_4=0, C_5=0, C_6=0, obs=None):
        """
        Above-water remote sensing reflectance R_rs [sr-1] for the given concentrations.
        Every C_* may be a scalar or an array of shape (N,). With scalars all outputs have
        shape (L,), otherwise (N, L), i.e. (number of spectra, number of bands).
        obs: only needed with per-observation conditions; indices of the observations
             (entries of T/vza/sza) that the N spectra belong to. Default: all of them.
        The IOPs (a, a_cdom, a_nap, a_phy, bb, bb_nap, bb_phy, ...) and intermediate results of the
        call are kept as attributes; _jacobian() uses them.
        """

        # Concentrations as columns so that they broadcast against wavelengths
        C_x, C_mie, C_y, C_0, C_1, C_2, C_3, C_4, C_5, C_6 = (
            np.asarray(C, dtype=float)[..., None] if np.ndim(C) > 0 else C
            for C in (C_x, C_mie, C_y, C_0, C_1, C_2, C_3, C_4, C_5, C_6))

        T = self._per_obs(self.T, obs)
        inwater_vza = self._per_obs(self.inwater_vza, obs)
        inwater_sza = self._per_obs(self.inwater_sza, obs)
        sigma_Lu = self._per_obs(self.sigma_Lu, obs)

        ####
        # Relate IOPs to LUTs
        ####

        ## ABSORPTION

        # CDOM component
        # C_y = a_cdom_440nm
        self.a_cdom = C_y * self.a_cdom_norm

        # Phytoplankton component
        self.a_phy = C_0*self.a_phy_spec_res[:,0] + C_1*self.a_phy_spec_res[:,1] + C_2*self.a_phy_spec_res[:,2] + C_3*self.a_phy_spec_res[:,3] + C_4*self.a_phy_spec_res[:,4] + C_5*self.a_phy_spec_res[:,5] + C_6*self.a_phy_spec_res[:,6]
        C_phy = C_0 + C_1 + C_2 + C_3 + C_4 + C_5 + C_6

        # NAP component
        # Normalized nap absorption coefficient
        C_nap = C_x + C_mie
        # WASI a_nap_spec_440nm: 0.055, manual: 0.041
        self.a_nap = C_nap * self.a_nap_spec_440nm * self.a_nap_norm

        # Bulk absorption
        self.a_wc = self.a_cdom + self.a_nap + self.a_phy
        self.a = self.a_w_res + (T - T_REF) * self.da_w_dT_res + self.a_wc

        ## BACKSCATTERING

        # Water: self.bb_w (constant, computed in __init__)

        # Phytoplankton - ONLY ONE ref spectrum
        self.bb_phy = C_phy * self.bb_phy_spec * self.bb_phy_norm_res

        # NAP
        # Type I (C_x): bb_nap_spec, spectrally flat (WASI bb_X = 0.0086, X.bN = 1);
        # Type II (C_mie): bb_mie_spec * (lambda/500)^n (WASI bb_Mie = 0.0042, Lambda_S = 500 nm)
        self.bb_nap = self.bb_nap_spec * C_x * np.ones(self.wavelengths.shape) + self.bb_mie_spec * C_mie * (self.wavelengths / 500)**self.n

        self.bb_wc = self.bb_phy + self.bb_nap
        # Bulk backscattering
        self.bb = self.bb_w + self.bb_wc

        ####
        # Relate IOPs to Rrs
        ####
        self.wb = (self.bb/(self.a+self.bb))

        # Account for anisotropy (polynomial in wb times a geometry factor)
        self.f_rs_geometry = F_GEO_0 * (1 + F_GEO_SUN/np.cos(inwater_sza)) * (1 + F_GEO_VIEW/np.cos(inwater_vza))
        self.f_rs_poly = 1 + F_POLY_1 * self.wb - F_POLY_2 * self.wb**2 + F_POLY_3 * self.wb**3
        f_rs = self.f_rs_geometry * self.f_rs_poly

        # below water
        self.r_rs_below = f_rs * self.wb

        # xi = (1 - sigma_Ed) * (1 - sigma_Lu) / nW**2 with sigma_Ed = 0.03, nW = 1.33 (WASI defaults);
        # 0.5374 for sigma_Lu = 0.02 (the constant used in WASI6)
        self.xi = (1-self.sigma)*(1-sigma_Lu)/self.nw**2

        self.R_rs = self.xi * (self.r_rs_below/(1-self.rho_u*self.Q*self.r_rs_below))

        # Diffuse attenuation coefficient of downwelling irradiance (not needed by the inversion; disabled)
        # self.Kd = 1.0546 * ((self.a + self.bb) / np.cos(inwater_sza))

        return self.R_rs


    def _jacobian(self, names):
        """
        Derivatives dR_rs/dC of the LAST forward() call for the parameters in `names` (uses the
        intermediate results that forward() keeps on the model, so call forward() first).
        Returns shape (L, p) for a single spectrum or (N, L, p).

        Chain rule through the model:
            dR_rs/dC = dR_rs/dr_rs * dr_rs/dwb * (dwb/da * da/dC + dwb/dbb * dbb/dC)
        """
        # chain rule turns the derivative of the whole chain into a product of simple local derivatives
        wb = self.wb
        r = self.r_rs_below

        # R_rs = xi * r / (1 - rho_u Q r)
        dRrs_dr = self.xi / (1 - self.rho_u*self.Q*r)**2
        # r = f_rs_geometry * f_rs_poly(wb) * wb
        df_rs_poly_dwb = F_POLY_1 - 2*F_POLY_2 * wb + 3*F_POLY_3 * wb**2
        dr_dwb = self.f_rs_geometry * (self.f_rs_poly + wb * df_rs_poly_dwb)
        # wb = bb / (a + bb)
        dwb_da = -self.bb / (self.a + self.bb)**2
        dwb_dbb = self.a / (self.a + self.bb)**2

        dRrs_da = dRrs_dr * dr_dwb * dwb_da
        dRrs_dbb = dRrs_dr * dr_dwb * dwb_dbb

        return np.stack([dRrs_da * self.da_dC[name] + dRrs_dbb * self.dbb_dC[name] for name in names], axis=-1)


    def invert(self, Rrs_measured, weights=None, vary=None,
               init=None, bounds=None, max_iter=200, tol=1e-12, n_jobs=1, block_size=2000,
               progress=True):
        """
        Use like this:
        result = model.invert(
                    Rrs_measured,
                    vary={'C_x': True, 'C_y': True},
                    init={'C_x': 5.0},
                    bounds={'C_y': (0, 1.0)}
                )

        Rrs_measured: one spectrum (L,) or many spectra (N, L), e.g. image pixels or a set of
                      in-situ spectra. All spectra share weights, vary, init and bounds.
        n_jobs, block_size: for many spectra, split them into blocks of block_size and fit
                      the blocks on n_jobs cores (-1 = all). Default: one process.
        progress:     show a tqdm progress bar (counts finished blocks; only shown when
                      there is more than one block, i.e. N > block_size).

        Returns a dict (floats for one spectrum, arrays of shape (N,) for many):
            result['params']   {name: value} for all 10 parameters (fixed ones at init),
                               so model.forward(**result['params']) gives the fitted IOPs/Rrs
            result['stderr']   {name: standard error} for the fitted parameters (NaN if the
                               parameter ended on a bound), and for the sums 'C_phy'
                               (C_0 + ... + C_6) and 'C_nap' (C_x + C_mie), from the full
                               covariance (fixed members and members on a bound count as
                               known; NaN if none is fitted and off its bound). All NaN if
                               no degrees of freedom are left (fitted bands <= free parameters).
            result['residual'] sqrt(mean over all bands of (w/mean(w)) * (R_rs_model - R_rs)^2),
                               the same definition as the residual band of ImageProcessor
            result['success']  True if converged within max_iter
                               Spectra the fit cannot handle numerically (non-finite model,
                               Jacobian or cost, e.g. "SVD did not converge") get NaN for
                               params, stderr and residual and success=False instead of
                               aborting the whole inversion.
            result['n_iter']   number of iterations
        """

        # spectra
        single = np.ndim(Rrs_measured) == 1
        Rrs_measured = np.atleast_2d(np.asarray(Rrs_measured, dtype=float))
        N, L = Rrs_measured.shape
        if self.n_obs is not None and self.n_obs != N:
            raise ValueError(f"{N} spectra but {self.n_obs} observations in T/vza/sza.")

        # spectral weighting (zero-weight bands are left out of the fit)
        if weights is None:
            weights = np.ones(L)
        weights = np.asarray(weights, dtype=float)
        weights = weights / np.mean(weights)
        fit_bands = weights > 0
        # bands outside the range of the SIOP/water data files are NaN after resampling
        # (e.g. b_phy_norm starts at 350 nm): leave them out of the fit like weight 0
        undefined = fit_bands & ~self.defined_bands()
        if undefined.any():
            warnings.warn("SIOPs undefined (outside the data files) at "
                          f"{', '.join(f'{w:g}' for w in self.wavelengths[undefined])} nm: "
                          "these bands are left out of the fit.")
            fit_bands &= ~undefined
        if not fit_bands.any():
            raise ValueError("No band left to fit (all weights 0 or SIOPs undefined).")
        if not np.all(np.isfinite(Rrs_measured[:, fit_bands])):
            raise ValueError("Rrs_measured contains non-finite values on bands with weight > 0.")

        # user overrides
        vary = vary or {}
        init = {**{name: 0.0 for name in PARAMS}, **(init or {})}
        bounds = {**DEFAULT_BOUNDS, **(bounds or {})}

        free = [name for name in PARAMS if vary.get(name, False)]
        if not free:
            raise ValueError("No parameter is set to vary.")
        fixed = {name: init[name] for name in PARAMS if name not in free}
        lower = np.array([bounds[name][0] for name in free], dtype=float)
        upper = np.array([bounds[name][1] for name in free], dtype=float)
        start = np.clip([init[name] for name in free], lower, upper)

        settings = dict(free=free, fixed=fixed, lower=lower, upper=upper, start=start,
                        weights=weights[fit_bands], max_iter=max_iter, tol=tol)
        fit_model = self.band_subset(fit_bands)
        Rrs_fit = Rrs_measured[:, fit_bands]

        # fit in blocks of block_size spectra (keeps the arrays small), on several cores if asked for
        obs = np.arange(N)
        starts = range(0, N, block_size)
        progress_bar = dict(total=len(starts), desc="Inversion", unit="block",
                            disable=not progress or len(starts) <= 1)
        if n_jobs == 1 or N <= block_size:
            blocks = [fit_model._levenberg_marquardt(Rrs_fit[s:s+block_size], obs[s:s+block_size], **settings)
                      for s in tqdm(starts, **progress_bar)]
        else:
            # drop the (possibly large) outputs of earlier forward() calls before the model
            # is copied to the worker processes
            for name in _FORWARD_ATTRS:
                fit_model.__dict__.pop(name, None)
            tasks = (delayed(fit_model._levenberg_marquardt)(Rrs_fit[s:s+block_size], obs[s:s+block_size], **settings)
                     for s in starts)
            # results come back in order as blocks finish, so the bar shows real progress
            results = Parallel(n_jobs=n_jobs, prefer="processes", return_as="generator")(tasks)
            blocks = list(tqdm(results, **progress_bar))
        theta, cost, n_iter, success, stderr = (np.concatenate(x) for x in zip(*blocks))

        # results
        params = {name: np.full(N, value, dtype=float) for name, value in fixed.items()}
        params.update({name: theta[:, k] for k, name in enumerate(free)})
        params = {name: params[name] for name in PARAMS}
        result = {
            'params': params,
            'stderr': {**{name: stderr[:, k] for k, name in enumerate(free)},
                       'C_phy': stderr[:, -2], 'C_nap': stderr[:, -1]},
            'residual': np.sqrt(cost / L),
            'success': success,
            'n_iter': n_iter,
        }
        if single:
            result = {key: ({k: v[0].item() for k, v in val.items()} if isinstance(val, dict) else val[0].item())
                      for key, val in result.items()}
        return result


    def _levenberg_marquardt(self, Rrs_measured, obs, free, fixed, lower, upper, start,
                             weights, max_iter, tol):
        """
        Bounded Levenberg-Marquardt, all spectra at once.

        For each spectrum, iterate
            (H + mu * diag(H)) * step = -g,     H = J^T W J,   g = J^T W res
        Accept the step if the weighted cost sum(w * res^2) decreases (then mu /= 3),
        otherwise reject it (mu *= 4). Bounds: the new values are clipped to [lower, upper],
        and a parameter sitting on a bound with the gradient pointing outward is held fixed
        for that step. A spectrum is done when the cost no longer decreases noticeably.
        """
        N, p = Rrs_measured.shape[0], len(free)
        identity = np.eye(p)

        def model(values, rows):
            """Residuals and Jacobian for the spectra `rows`."""
            C = {**fixed, **{name: values[:, k] for k, name in enumerate(free)}}
            Rrs = self.forward(**C, obs=obs[rows])
            return Rrs - Rrs_measured[rows], self._jacobian(free)

        values = np.tile(start, (N, 1))             # start values for every spectrum, (N, P)
        with np.errstate(all="ignore"):
            res, J = model(values, np.arange(N))    # residuals R_rs,model - R_rs,measured (N, L), Jacobian (N, L, P)
            cost = np.sum(weights * res**2, axis=1)
        mu = np.full(N, 1e-3)                       # one damping factor mu per spectrum
        active = self._finite_rows(cost, J)         # spectra still being fitted (non-finite start: reported as NaN)
        n_iter = np.zeros(N, dtype=int)

        for _ in range(max_iter):
            rows = np.flatnonzero(active)
            if rows.size == 0:
                break
            n_iter[rows] += 1

            # Normal equations
            WJ = J[rows] * weights[:, None]               # (n, L, P): W J with W = diag(w)
            H = np.einsum('nlp,nlq->npq', WJ, J[rows])    # (n, P, P): J^T W J
            g = np.einsum('nlp,nl->np', WJ, res[rows])    # (n, P): J^T W r

            # Hold parameters fixed that sit on a bound and want to go further out
            # (row/column k of H set to 0, H_kk = 1, g_k = 0  ->  Δp_k = 0)
            on_bound = ((values[rows] <= lower) & (g > 0)) | ((values[rows] >= upper) & (g < 0))
            if on_bound.any():
                free_mask = (~on_bound).astype(float)
                H = H * free_mask[:, :, None] * free_mask[:, None, :] + on_bound[:, :, None] * identity
                g = g * free_mask

            # Damped step, clipped to the bounds
            damping = mu[rows, None] * np.maximum(np.einsum('npp->np', H), 1e-30)    # (n, P): mu * H_kk
            step = self._safe_solve(H + damping[:, :, None] * identity, -g)          # (H + mu diag(H)) dp = -g
            new_values = np.clip(values[rows] + step, lower, upper)                  # p + dp, kept inside the bounds

            with np.errstate(all="ignore"):
                new_res, new_J = model(new_values, rows)
                new_cost = np.sum(weights * new_res**2, axis=1)

            # Accept improvements (only with a finite model and Jacobian), adapt damping, check convergence
            better = (new_cost < cost[rows]) & self._finite_rows(new_cost, new_J)
            converged = better & (cost[rows] - new_cost <= tol * cost[rows] + 1e-30)
            accepted = rows[better]
            values[accepted] = new_values[better]
            res[accepted], J[accepted], cost[accepted] = new_res[better], new_J[better], new_cost[better]
            mu[accepted] /= 3
            mu[rows[~better]] *= 4

            active[rows[converged]] = False
            active[rows[mu[rows] > 1e10]] = False   # no further decrease possible: at the minimum

        stderr = self._standard_errors(values, J, cost, weights, lower, upper, free)
        success = ~active

        # spectra that failed numerically: NaN instead of an error for the whole block
        failed = ~self._finite_rows(cost, J) | ~np.all(np.isfinite(values), axis=1)
        values[failed] = np.nan
        cost[failed] = np.nan
        stderr[failed] = np.nan
        success[failed] = False
        return values, cost, n_iter, success, stderr


    @staticmethod
    def _finite_rows(cost, J):
        """True for the spectra whose cost and Jacobian are finite."""
        return np.isfinite(cost) & np.all(np.isfinite(J), axis=tuple(range(1, J.ndim)))


    @staticmethod
    def _safe_solve(A, b):
        """Solve A[n] x[n] = b[n] for a stack of small systems. Rows with non-finite or
        singular A give NaN (the step is then rejected) instead of raising LinAlgError."""
        x = np.full(b.shape, np.nan)
        ok = np.all(np.isfinite(A), axis=(1, 2)) & np.all(np.isfinite(b), axis=1)
        if ok.any():
            try:
                x[ok] = np.linalg.solve(A[ok], b[ok][:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                for i in np.flatnonzero(ok):           # find the singular one(s)
                    try:
                        x[i] = np.linalg.solve(A[i], b[i])
                    except np.linalg.LinAlgError:
                        pass
        return x


    @staticmethod
    def _standard_errors(values, J, cost, weights, lower, upper, free):
        """
        Standard errors from the covariance Cov = s^2 (J^T W J)^-1 with
        s^2 = cost / (number of fitted bands - number of parameters not on a bound).
        Returns an array (N, P + 2): one column per fitted parameter (NaN if it ended on a bound),
        then the sums C_phy = C_0 + ... + C_6 and C_nap = C_x + C_mie, with
        var(sum) = 1^T Cov 1 over the fitted members of the sum that are not on a bound
        (members held fixed or on a bound count as known). NaN if no member is fitted and off
        its bound, and everywhere if no degrees of freedom are left.
        """
        n, p = values.shape
        on_bound = (values <= lower) | (values >= upper)
        free_mask = (~on_bound).astype(float)
        with np.errstate(all="ignore"):
            H = np.einsum('nlp,nlq->npq', J * weights[:, None], J)
        H = H * free_mask[:, :, None] * free_mask[:, None, :] + on_bound[:, :, None] * np.eye(p)
        dof = len(weights) - np.sum(~on_bound, axis=1)
        s2 = np.where(dof > 0, cost / np.maximum(dof, 1), np.nan)
        # pinv raises "SVD did not converge" for non-finite matrices: only invert finite ones
        Hinv = np.full((n, p, p), np.nan)
        ok = np.all(np.isfinite(H), axis=(1, 2))
        if ok.any():
            try:
                Hinv[ok] = np.linalg.pinv(H[ok])
            except np.linalg.LinAlgError:
                for i in np.flatnonzero(ok):
                    try:
                        Hinv[i] = np.linalg.pinv(H[i])
                    except np.linalg.LinAlgError:
                        pass
        cov = Hinv * s2[:, None, None]
        with np.errstate(invalid="ignore"):
            stderr = np.sqrt(np.einsum('npp->np', cov))
        stderr[on_bound] = np.nan
        sums = []
        for members in (PHYTO, ["C_x", "C_mie"]):
            m = np.array([name in members for name in free], dtype=float)[None, :] * free_mask   # (N, P)
            with np.errstate(invalid="ignore"):
                se = np.sqrt(np.einsum('np,npq,nq->n', m, cov, m))
            sums.append(np.where(m.sum(axis=1) > 0, se, np.nan))
        return np.column_stack([stderr] + sums)
