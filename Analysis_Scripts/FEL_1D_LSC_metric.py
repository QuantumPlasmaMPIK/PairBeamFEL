from __future__ import annotations
import logging
import numpy as np
import math
from scipy.special import jv, erfcx, roots_legendre
from scipy.integrate import quad_vec
from scipy.constants import epsilon_0, h, c, e, m_e, electron_volt
from scipy.constants import physical_constants

#########################################################################################################################################################
""" Physical constants """
I_A = 4.0 * np.pi * epsilon_0 * m_e * c**3 / e  # Alfven current in Amperes [17045.09]
#########################################################################################################################################################
""" Logger setup """

def setup_logger(name="app", enabled=True, level=logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.handlers.clear()      # you control handlers here
    logger.propagate = False

    if enabled:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        logger.addHandler(h)
        logger.setLevel(level)
    else:
        logger.addHandler(logging.NullHandler())
        logger.setLevel(logging.CRITICAL)

    return logger


#########################################################################################################################################################
"""Free-space, quasi-static on-axis field of a rigid round bunch.
SI units: single-axis transverse rms [m], signed charge [C], longitudinal
full length (uniform) or rms length (Gaussian) [m], field [V/m].
"""

FWHM_PER_RMS = 2*np.sqrt(2*np.log(2.0))
N_PROFILE_POINTS = 4001
_GL_X, _GL_W = roots_legendre(8)
_GL_X, _GL_W = (_GL_X+1)/2, _GL_W/2
_SQRT_PI = np.sqrt(np.pi)


def _gaussian_kernel_shape(x):
    """Stable 1 - sqrt(pi)*x*erfcx(x) for x >= 0.

    For large x this difference loses digits.  Ten asymptotic terms at x>=26
    have a truncation error far below double-precision roundoff.
    """
    x = np.asarray(x, dtype=float)
    result = np.empty_like(x)
    large = x >= 26.0
    xs = x[~large]
    result[~large] = 1.0 - _SQRT_PI * xs * erfcx(xs)
    t = 0.5 / x[large] / x[large]
    term = t.copy()
    series = term.copy()
    for n in range(1, 10):
        term *= -(2*n + 1) * t
        series += term
    result[large] = series
    return result


def slice_green_function(z_m, transverse_rms_m, gamma_z, *,
                         transverse_current_profile_uniform=False):
    """On-axis slice field per coulomb [V/(m C)]; z_m is the signed separation."""
    z = np.asarray(z_m, dtype=float)
    if transverse_current_profile_uniform:
        R = 2 * transverse_rms_m  # disk radius for a given single-axis rms
        t = gamma_z * np.abs(z) / R
        h = np.hypot(1., t)
        return np.sign(z) / (2*np.pi*epsilon_0*R**2 * h * (h+t))
    x = gamma_z * np.abs(z) / (np.sqrt(2.) * transverse_rms_m)
    return np.sign(z) * _gaussian_kernel_shape(x) / (4*np.pi*epsilon_0*transverse_rms_m**2)


def E_z_onaxis_at(z_m, transverse_rms_m, total_charge_C, gamma_z, *,
                  transverse_current_profile_uniform=False,
                  longitudinal_current_profile_uniform=True,
                  longitudinal_full_length_m=None, longitudinal_rms_m=None):
    """E_z [V/m] at centered coordinates [m]. Use negative charge for electrons.
    Use the full length for a uniform bunch or sigma_z for a Gaussian.
    """
    z = np.asarray(z_m, dtype=float)
    radius = 2*transverse_rms_m if transverse_current_profile_uniform else transverse_rms_m
    size = longitudinal_full_length_m if longitudinal_current_profile_uniform else longitudinal_rms_m
    if size is None or (longitudinal_full_length_m is not None and longitudinal_rms_m is not None):
        raise ValueError("Supply only the length corresponding to the longitudinal profile.")
    if size <= 0 or radius <= 0 or gamma_z < 1:
        raise ValueError("Beam sizes must be positive and gamma_z >= 1.")

    if longitudinal_current_profile_uniform:
        # Analytic integral of the slice field between the two bunch ends.
        a = (gamma_z/radius) * np.abs(np.abs(z) - size/2)
        b = (gamma_z/radius) * (np.abs(z) + size/2)
        fraction = np.minimum(2*np.abs(z)/size, 1.)
        scale = np.sign(z) * total_charge_C / (4*np.pi*epsilon_0*radius**2)
        if transverse_current_profile_uniform:
            ha, hb = np.hypot(1., a), np.hypot(1., b)
            return 2*scale*fraction * (1 + (a+b)/(ha+hb)) / (ha+a) / (hb+b)

        field = np.sqrt(np.pi/2) * radius/(gamma_z*size) * (erfcx(a/np.sqrt(2)) - erfcx(b/np.sqrt(2)))
        # Near the center, integrate the derivative to avoid subtracting nearly equal values.
        delta = (gamma_z/radius) * np.minimum(2*np.abs(z), size)
        close = delta <= 1e-3 * (np.sqrt(2.) + a)
        if np.any(close):
            nodes = a[close, None] + delta[close, None] * _GL_X
            field = np.asarray(field)
            field[close] = fraction[close] * (_gaussian_kernel_shape(nodes/np.sqrt(2)) @ _GL_W)
        return scale * field

    # Gaussian: pair opposite separations d*sigma_z and integrate the entire source.
    u = np.abs(z) / size
    aspect = gamma_z*size/radius
    points = [0.125/aspect, 1/aspect, 8/aspect, 1., 3., 6.]
    if np.any(u > 6):
        centers = np.unique(np.round(u[u > 6]/3)*3)
        points.extend((centers[:, None] + [-3., 0., 3.]).ravel())
    integral, _, info = quad_vec(
        lambda d: slice_green_function(d*size, transverse_rms_m, gamma_z,
                       transverse_current_profile_uniform=transverse_current_profile_uniform)
                  * np.exp(-0.5*(u-d)**2) * (-np.expm1(-2*u*d)),
        0., np.inf, points=points, epsrel=3e-11, norm="max", full_output=True,
        epsabs=2e-14/(4*np.pi*epsilon_0*max(radius, gamma_z*size)**2))
    if not info.success:
        raise ArithmeticError(info.message)
    return np.sign(z) * total_charge_C * integral / np.sqrt(2*np.pi)


def E_z_onaxis(transverse_rms_m, total_charge_C, gamma_z, *,
               transverse_current_profile_uniform=False,
               longitudinal_current_profile_uniform=True,
               longitudinal_full_length_m=None, longitudinal_rms_m=None,
               zeta=None, visualize_profile=False):
    """Return and optionally plot E_z [V/m] at zeta [m]. If omitted, use
    a uniform grid on [-L,L] or [-5 sigma_z,5 sigma_z].
    """
    if zeta is None:
        span = longitudinal_full_length_m if longitudinal_current_profile_uniform else 5*longitudinal_rms_m
        zeta = span * np.linspace(-1., 1., N_PROFILE_POINTS)
    field = E_z_onaxis_at(zeta, transverse_rms_m, total_charge_C, gamma_z,
        transverse_current_profile_uniform=transverse_current_profile_uniform,
        longitudinal_current_profile_uniform=longitudinal_current_profile_uniform,
        longitudinal_full_length_m=longitudinal_full_length_m, longitudinal_rms_m=longitudinal_rms_m)
    if visualize_profile:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
        ax.plot(zeta, field, lw=1.7)
        half_window = longitudinal_full_length_m/2 if longitudinal_current_profile_uniform else FWHM_PER_RMS*longitudinal_rms_m
        ax.axvspan(-half_window, half_window, color="0.7", alpha=0.25, label="LSC averaging window")
        ax.axhline(0, color="0.5", lw=0.7)
        ax.set(xlabel=r"Bunch-centered $\zeta$ [m]", ylabel=r"On-axis $E_z$ [V/m]")
        ax.ticklabel_format(axis="both", style="sci", scilimits=(-3, 3))
        ax.grid(alpha=0.2)
        ax.legend()
        plt.show()
    return field


#########################################################################################################################################################
""" Lineariezed eigenvalue problem solver for the FEL growth rate calculation
- plasma oscillation term and detuning are handled within the same scope.
- 3d Xie corrections added explicitly.
"""
# ==============================
# Xie 3d correction factors over 1d pierce parameter and beam parameters
# ==============================
def xie_3d_from_rho(
    lambda_u: float,
    lambda_r: float,
    rho_1d: float,
    sigma_r: float,          # rms transverse size (round beam)
    epsn: float,             # normalized emittance [m·rad]
    gamma: float,
    sigma_eta: float,        # rms relative energy spread (slice, if you prefer)
    beta_av: float | None = None
):
    """
    M. Xie 3D correction: Lg = Lg0(1+Λ), with Λ(Xd, Xε, Xγ).
    Returns (Lambda_xie, Lg0, Lg3d, rho_eff, rho_perp, diagnostics_dict).
    rho_eff includes energy spread; rho_perp excludes it.
    Reference: Eqs. (6.25)–(6.27) in FEL book.
    """
    # 1D power gain length (Eq. 6.25 uses Eq. 4.53 definition)
    Lg0 = lambda_u / (4 * np.pi * np.sqrt(3) * rho_1d)
    # geometric emittance
    eps = epsn / gamma
    # if no optics provided, infer a matched beta from sigma^2 = beta * eps
    if beta_av is None:
        beta_av = sigma_r**2 / eps
    # dimensionless Xie parameters (defined around Eq. 6.21; used in Eq. 6.26)
    Xd = Lg0 * lambda_r / (4 * np.pi * sigma_r**2)
    Xeps = Lg0 * 4 * np.pi * eps / (beta_av * lambda_r)
    Xg = Lg0 * 4 * np.pi * sigma_eta / lambda_u

    # fitted coefficients (Eq. 6.27)
    a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15,a16,a17,a18,a19 = (
        0.45,0.57,0.55,1.6,3.0,2.0,0.35,2.9,2.4,51,0.95,3.0,5.4,0.7,1.9,1140,2.2,2.9,3.2
    )
    # Λ parametrization (Eq. 6.26)
    Lambda_xie = (
        a1*Xd**a2
        + a3*Xeps**a4
        + a5*Xg**a6
        + a7*Xeps**a8 * Xg**a9
        + a10*Xd**a11 * Xg**a12
        + a13*Xd**a14 * Xeps**a15
        + a16*Xd**a17 * Xeps**a18 * Xg**a19
    )

    # 3D power gain length (Eq. 6.25)
    Lg3d = Lg0 * (1 + Lambda_xie)
    # "effective rho" consistent with the *definition* Lg ≡ λu/(4π√3 ρ_eff)
    rho_eff = rho_1d / (1 + Lambda_xie)

    # Transverse-only correction (Xg=0) for the kinetic solver.
    Lambda_perp = a1*Xd**a2 + a3*Xeps**a4 + a13*Xd**a14*Xeps**a15
    rho_perp = rho_1d / (1 + Lambda_perp)

    diag = dict(Lg0=Lg0, Lg3d=Lg3d, Xd=Xd, Xeps=Xeps, Xg=Xg, beta_av=beta_av, eps=eps)
    return Lambda_xie, Lg0, Lg3d, rho_eff, rho_perp, diag


# ==============================
# FEL dispersion relation
# Λ^3 + 2 i s Λ^2 + (β^2 - s^2) Λ - i = 0
# with:
#   Λ    = alpha / Gamma
#   s    = eta / rho
#   β    = k_p / Gamma
# ==============================
def gaussian_fel_response(lam, s, sigma):
    """Gaussian response <(lam+i*p)^(-2)>; mean p=s, RMS width sigma."""
    a = complex(lam) + 1j*s
    if sigma == 0:
        return 1/a**2
    w = a/(np.sqrt(2.0)*sigma)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        if abs(w) > 25.0 and w.real >= 0:
            # Avoid cancellation when approaching the cold limit.
            t = 1/(2*w*w)
            term = t
            series = term
            for n in range(1, 12):
                term *= -(2*n+1)*t
                series += term
            return series/sigma**2
        return (1-np.sqrt(np.pi)*w*erfcx(w))/sigma**2


def fel_eigenvalues(eta, rho, Gamma, kp=0.0, *, warm_beam=False, sigma_eta=0.0):
    """Return spatial amplitude eigenvalues alpha [1/m].

    eta: signed MEAN fractional detuning; sigma_eta: RMS fractional spread.
    Use rho=rho_perp and Gamma=2*ku*rho_perp for the effective transverse
    model; energy spread enters only the Gaussian response, not rho_perp.
    Cold/zero-spread calls return the original three cubic roots. Warm calls
    return resolved growing roots, sorted by real part, or an empty array.
    The resolution floor is Re(alpha/Gamma)>1e-8; the returned warm roots
    are not a complete kinetic spectrum. All energies share one radiation field.

    Seggebrock et al., PRSTAB 16, 070703 (2013), Eqs. (1)-(2),
    doi:10.1103/PhysRevSTAB.16.070703. The scalar transverse correction is
    an approximation to 3D effects, not a full 3D kinetic solution.
    """
    from scipy.optimize import root

    if rho <= 0 or Gamma <= 0 or sigma_eta < 0:
        raise ValueError('rho and Gamma must be positive; sigma_eta >= 0.')
    s, mu, sigma = eta/rho, kp/Gamma, sigma_eta/rho
    cold = np.roots([1.0, 2j*s, mu**2-s**2, -1j])
    if not warm_beam or sigma == 0:
        return cold*Gamma

    # lambda = (i - mu^2*lambda) * Gaussian response.
    def residual(lam):
        with np.errstate(all='ignore'):
            return lam-(1j-mu**2*lam)*gaussian_fel_response(lam,s,sigma)

    def fun(v):
        f = residual(complex(v[0],v[1]))
        return [f.real, f.imag]

    guesses = [complex(max(.03,z.real),z.imag) for z in cold]
    scale = 1/(1+sigma**2+mu**2)
    guesses += [complex(x,y) for x in [.03, .2, .8, scale]
                for y in [0., .5, -s, -s+sigma, -s-sigma]]
    found = []
    best_residual = np.inf

    def try_seed(guess):
        nonlocal best_residual
        result = root(fun,[guess.real,guess.imag],tol=2e-11)
        z = complex(*result.x)
        r = abs(residual(z))
        if np.isfinite(r):
            best_residual = min(best_residual,r)
        if (np.isfinite(z) and z.real > 1e-8 and
                r < 2e-9*max(1,abs(z)) and
                not any(abs(z-old)<1e-6*max(1,abs(z)) for old in found)):
            found.append(z)

    for guess in guesses:
        try_seed(guess)
    if not found:
        # Retry more broadly before reporting no resolved growing mode.
        span = max(2.,abs(mu)+3*sigma)
        for y in np.linspace(min(0,-s)-span,max(0,-s)+span,41):
            for x in [.005,.15,.7,scale]:
                try_seed(complex(x,y))
    if not found and best_residual > 1e-6:
        raise RuntimeError('Gaussian FEL root solver did not converge; inspect parameters.')
    found.sort(key=lambda z:z.real,reverse=True)
    return np.asarray(found,dtype=complex)*Gamma


# ---------- 1D Pierce parameter (Wolski-like, axisymmetric beam) ---------- #
def rho_1d(I, sigma_x, sigma_y, gamma, lam_u, K, JJ):
    # Dimensionless, includes current density via sigma_x*sigma_y
    num = (I / I_A) * (K**2 * JJ**2) * lam_u**2
    den =  64 * math.pi**2 * gamma**3 * sigma_x * sigma_y
    return (num / den)**(1.0 / 3.0)


#########################################################################################################################################################

######################  FEL Gain with Space Charge Metric ###########################
print_info = True
visualize_profile = False  # plot E_z on the same grid used for the LSC metric
warm_beam = True  # False: cold cubic; True: Gaussian slice spread is considered in kinetic dispersion relation
log = setup_logger(enabled=print_info)

#### Fixed beam / undulator parameters
E_GeV = 2   # in GeV
gamma = E_GeV * 1e3 / (physical_constants["electron mass energy equivalent in MeV"][0])    # relativistic Lorentz factor
sigma_x = sigma_y = 40e-6        # single-axis rms size [m]
normalized_emittance = 3e-1      # um-rad (mostly WEAK FOCUSING, check the corresponding beta function for a given setup)
bunch_energy_spread = 1e-3       # initial energy spread
lam_u = 0.03                     # undulator period [m]
K = 3.                           # undulator parameter
ku = 2 * math.pi / lam_u         # undulator wavenumber
# Scan Ranges
Q_vals = np.array([167e-12])#np.logspace(-10.4, -8.5, 100)#np.array([50e-12])      # total charge: in Coulombs
transverse_current_profile_uniform = False
longitudinal_current_profile_uniform = True
longitudinal_size_vals = np.array([2e-6])#np.logspace(-7, -5, 100)#np.array([10e-6])    # full bunch length [m]
# #######################


rho_grid = np.zeros((len(Q_vals), len(longitudinal_size_vals)))
P_sat3d_grid = np.zeros_like(rho_grid)
DC_grid = np.zeros_like(rho_grid) # spatial mean of |eta_coh / rho|, diagnostic only
Xi_grid = np.zeros_like(rho_grid)

# Gauss-Legendre quadrature for uniform spatial averaging.
# Sine mapping improves resolution near the bunch boundaries.
# Weights account only for spatial integration, not charge density.
x, w = roots_legendre(145)
z_half = (1 + np.sin(np.pi*x/2)) / 4
w_half = w * np.cos(np.pi*x/2)   # Jacobian; constant cancels in np.average
z_fraction = np.r_[-z_half[::-1], z_half]
dz_weights = np.r_[w_half[::-1], w_half]

for i, Q in enumerate(Q_vals):
    for j, size in enumerate(longitudinal_size_vals):
        log.info("%d, %d", i, j)

        # Particle e.o.m. stats
        transverse_oscillation_amplitude = K / (gamma * ku) * 1e6   # in um.
        log.info("transverse oscillation amplitude (in um): %.2f", transverse_oscillation_amplitude)

        # JJ factor for planar undulator
        xi = K**2 / (4 + 2 * K**2)
        JJ = float(jv(0, xi) - jv(1, xi))

        # Peak current and averaging width (the Gaussian source is unbounded).
        if longitudinal_current_profile_uniform:
            Lb = size
            I = abs(Q) * c / Lb
            I_profile = np.full_like(z_fraction, I)
        else:
            sigma_z = size
            Lb = 2 * FWHM_PER_RMS * sigma_z
            I = abs(Q) * c / (np.sqrt(2*np.pi) * sigma_z)
            I_profile = I * np.exp(-0.5 * (Lb * z_fraction / sigma_z)**2)
        log.info("Beam Current (kA) -> %.2f", I / 1e3)

        # Radiation wavelength
        Lambda_r = lam_u / (2 * gamma**2) * (1 + K**2 / 2)   # in meters
        log.info("Radiation wv. (nm), # of expected microbunches --> %.3f , %d", Lambda_r * 1e9, int(Lb / Lambda_r) )
        log.info("1st harmonic energy (eV) --> %.2f",   h * c / (Lambda_r * electron_volt))

        # 1D Pierce parameter
        rho_1d_val = rho_1d(I, sigma_x, sigma_y, gamma, lam_u, K, JJ)

        # --- Xie 3D correction (power gain length) ---
        sigma_r = np.sqrt(sigma_x * sigma_y)             # rms size (round-beam proxy)
        epsn = normalized_emittance * 1e-6               # [μm·rad] -> [m·rad]
        sigma_eta = bunch_energy_spread
        Lambda_xie, Lg0, Lg3d, rho_eff, rho_perp, xdiag = xie_3d_from_rho(
            lambda_u=lam_u,
            lambda_r=Lambda_r,
            rho_1d=rho_1d_val,
            sigma_r=sigma_r,
            epsn=epsn,
            gamma=gamma,
            sigma_eta=sigma_eta,
            beta_av=None                                # or set a fixed beta here if you prefer
        )
        log.info("Xie 3D correction --> Lambda, gain lengths (1d - 3d), pierce parameters (1d - 3d):\n %.3f  --  %.3f  --  %.3f  --  %.5f  --  %.5f",
                 Lambda_xie, Lg0, Lg3d, rho_1d_val, rho_eff)
        log.info("Xie correction parameters --> %.3f  --  %.3f  --  %.3f", xdiag["Xd"], xdiag["Xeps"], xdiag["Xg"])
        log.info("Matched beta (in meters) --> %.1f", xdiag["beta_av"])

        # Keep full-Xie rho_eff for the existing estimates and LSC metric.
        rho = rho_eff    ### otherwise, 1d FEL value --> rho_1d_val * Correction_Factor
        rho_grid[i, j] = rho

        # Beam power and 3D-corrected saturation power
        P_beam = gamma * m_e * c**2 * (I / e)
        P_sat3d_grid[i, j] = 1.6 * rho_1d_val * P_beam * (Lg0 / Lg3d)**2
        log.info("Saturation power (GW) --> %.2f", P_sat3d_grid[i, j] / 1e9)
        if rho <= 0:
            Xi_grid[i, j] = np.nan
            continue

        # 3D gain length and interaction length (~saturation length)
        Lg = Lg3d   ### otherwise, 1d approx.  lam_u / (4 * math.pi * math.sqrt(3) * rho)
        log.info("Gain length (m) --> %.2f", Lg)
        L_int = 18.0 * Lg   # demonstrative saturation distance
        log.info("Saturation length (m) --> %.2f", L_int)

        #### Longitudinal space-charge (LSC) field from the integrated slice kernel
        reduced_gamma = gamma / np.sqrt(1.0 + K**2 / 2.0)
        zeta = Lb * z_fraction  # laboratory coordinates [m], positive toward head
        profile = dict(transverse_current_profile_uniform=transverse_current_profile_uniform,
                       longitudinal_current_profile_uniform=longitudinal_current_profile_uniform,
                       longitudinal_full_length_m=Lb if longitudinal_current_profile_uniform else None,
                       longitudinal_rms_m=None if longitudinal_current_profile_uniform else sigma_z)
        E_z = E_z_onaxis(sigma_r, -abs(Q), reduced_gamma, zeta=zeta, visualize_profile=visualize_profile, **profile)

        # Signed coherent energy detuning over L_int
        eta_coh = -e * E_z * L_int / (gamma * m_e * c**2)
        p_DC = eta_coh / rho

        # On-axis density and local plasma term k_p / Gamma
        area = (4 if transverse_current_profile_uniform else 2) * math.pi * sigma_r**2
        n_e = I_profile / (e * c * area)
        kp_profile = np.sqrt(n_e * e**2 / (epsilon_0 * m_e * c**2 * gamma * reduced_gamma**2))
        Gamma = 2.0 * ku * rho
        mu = kp_profile / Gamma

        # Form the metric locally, then integrate over the spatial window.
        Lambda_LSC = np.hypot(p_DC, mu)
        Xi = np.average(Lambda_LSC, weights=dz_weights)
        Xi_grid[i, j] = Xi
        DC_grid[i, j] = np.average(np.abs(p_DC), weights=dz_weights)
        log.info("LSC spatial means (|DC|, AC, total) --> %.6f, %.6f, %.6f",
                 DC_grid[i, j], np.average(mu, weights=dz_weights), Xi)

        # Eigenmodes: transverse-only coupling; spread enters the Gaussian once.
        Gamma_perp = 2.0 * ku * rho_perp
        # Sample the actual +Lb/4 slice (the central node of the positive half).
        idx = np.argmin(np.abs(zeta - Lb/4))
        eta_total, kp = eta_coh[idx], kp_profile[idx]
        roots = fel_eigenvalues(eta_total, rho_perp, Gamma_perp, kp=kp,
                               warm_beam=warm_beam, sigma_eta=sigma_eta)
        a_with_LSC = roots[np.argmax(roots.real)] if roots.size else None
        roots = fel_eigenvalues(0.0, rho_perp, Gamma_perp, kp=0.0,
                               warm_beam=warm_beam, sigma_eta=sigma_eta)
        a_wo_LSC = roots[np.argmax(roots.real)] if roots.size else None
        # Zero denotes no resolved positive growth, not an invented eigenvalue.
        g_with_LSC = max(0.0, a_with_LSC.real) if a_with_LSC is not None else 0.0
        g_wo_LSC = max(0.0, a_wo_LSC.real) if a_wo_LSC is not None else 0.0
        log.info("Eigenvalue problem growing modes (+Lb/4) --> %.5f, %.5f, %.5f, %.5f, %.5f", rho_perp, sigma_eta, eta_total, g_wo_LSC, g_with_LSC)

        # number of spikes from the cooperation_length / bunch_length
        cooperation_length = Lambda_r / (4*np.pi*rho)
        log.info("Coop. length (um), window length (um) --> %.6f, %.6f", cooperation_length*1e6,  Lb*1e6)
        log.info("Expected # of SASE spikes at saturation --> %d", max(1, int(np.rint(Lb / (2 * math.pi * cooperation_length)))) )


#########################################################################################################################################################
"""
SETUPS used in the manuscript:


UV ellipsoidal:
#### Fixed beam / undulator parameters
E_GeV = 0.35   # in GeV
gamma = E_GeV * 1e3 / (physical_constants["electron mass energy equivalent in MeV"][0])    # relativistic Lorentz factor
sigma_x = sigma_y = 63e-6        # single-axis rms size [m]
normalized_emittance = 1e-1      # um-rad (mostly WEAK FOCUSING, check the corresponding beta function for a given setup)
bunch_energy_spread = 1e-3       # initial energy spread
lam_u = 0.031                     # undulator period [m]
K = 1.5                           # undulator parameter
ku = 2 * math.pi / lam_u         # undulator wavenumber
# Scan Ranges
Q_vals = np.array([400e-12])#np.logspace(-10.4, -8.5, 100)#np.array([50e-12])      # total charge: in Coulombs
transverse_current_profile_uniform = False
longitudinal_current_profile_uniform = True
longitudinal_size_vals = np.array([100e-6])#np.logspace(-7, -5, 100)#np.array([10e-6])    # full bunch length [m]


UV pancake:
#### Fixed beam / undulator parameters
E_GeV = 0.35   # in GeV
gamma = E_GeV * 1e3 / (physical_constants["electron mass energy equivalent in MeV"][0])    # relativistic Lorentz factor
sigma_x = sigma_y = 200e-6        # single-axis rms size [m]
normalized_emittance = 1e-1      # um-rad (mostly WEAK FOCUSING, check the corresponding beta function for a given setup)
bunch_energy_spread = 1e-3       # initial energy spread
lam_u = 0.031                     # undulator period [m]
K = 1.5                           # undulator parameter
ku = 2 * math.pi / lam_u         # undulator wavenumber
# Scan Ranges
Q_vals = np.array([400e-12])#np.logspace(-10.4, -8.5, 100)#np.array([50e-12])      # total charge: in Coulombs
transverse_current_profile_uniform = False
longitudinal_current_profile_uniform = True
longitudinal_size_vals = np.array([10e-6])#np.logspace(-7, -5, 100)#np.array([10e-6])    # full bunch length [m]


X-ray 25 kA:
E_GeV = 2   # in GeV
gamma = E_GeV * 1e3 / (physical_constants["electron mass energy equivalent in MeV"][0])    # relativistic Lorentz factor
sigma_x = sigma_y = 40e-6        # single-axis rms size [m]
normalized_emittance = 3e-1      # um-rad (mostly WEAK FOCUSING, check the corresponding beta function for a given setup)
bunch_energy_spread = 1e-3       # initial energy spread
lam_u = 0.03                     # undulator period [m]
K = 3.                           # undulator parameter
ku = 2 * math.pi / lam_u         # undulator wavenumber
# Scan Ranges
Q_vals = np.array([167e-12])#np.logspace(-10.4, -8.5, 100)#np.array([50e-12])      # total charge: in Coulombs
transverse_current_profile_uniform = False
longitudinal_current_profile_uniform = True
longitudinal_size_vals = np.array([2e-6])#np.logspace(-7, -5, 100)#np.array([10e-6])    # full bunch length [m]


X-ray 100 kA:
E_GeV = 2   # in GeV
gamma = E_GeV * 1e3 / (physical_constants["electron mass energy equivalent in MeV"][0])    # relativistic Lorentz factor
sigma_x = sigma_y = 40e-6        # single-axis rms size [m]
normalized_emittance = 3e-1      # um-rad (mostly WEAK FOCUSING, check the corresponding beta function for a given setup)
bunch_energy_spread = 1e-3       # initial energy spread
lam_u = 0.03                     # undulator period [m]
K = 3.                           # undulator parameter
ku = 2 * math.pi / lam_u         # undulator wavenumber
# Scan Ranges
Q_vals = np.array([334e-12])#np.logspace(-10.4, -8.5, 100)#np.array([50e-12])      # total charge: in Coulombs
transverse_current_profile_uniform = False
longitudinal_current_profile_uniform = True
longitudinal_size_vals = np.array([1e-6])#np.logspace(-7, -5, 100)#np.array([10e-6])    # full bunch length [m]


Hard X-ray 20 kA:
#### Fixed beam / undulator parameters
E_GeV = 17   # in GeV
gamma = E_GeV * 1e3 / (physical_constants["electron mass energy equivalent in MeV"][0])    # relativistic Lorentz factor
sigma_x = sigma_y = 15e-6        # single-axis rms size [m]
normalized_emittance = 1e-1      # um-rad (mostly WEAK FOCUSING, check the corresponding beta function for a given setup)
bunch_energy_spread = 1e-4       # initial energy spread
lam_u = 0.04                     # undulator period [m]
K = 2.                           # undulator parameter
ku = 2 * math.pi / lam_u         # undulator wavenumber
# Scan Ranges
Q_vals = np.array([4e-12])#np.logspace(-10.4, -8.5, 100)#np.array([50e-12])      # total charge: in Coulombs
transverse_current_profile_uniform = False
longitudinal_current_profile_uniform = True
longitudinal_size_vals = np.array([60e-9])#np.logspace(-7, -5, 100)#np.array([10e-6])    # full bunch length [m]


Hard X-ray 1 MA:
#### Fixed beam / undulator parameters
E_GeV = 17   # in GeV
gamma = E_GeV * 1e3 / (physical_constants["electron mass energy equivalent in MeV"][0])    # relativistic Lorentz factor
sigma_x = sigma_y = 15e-6        # single-axis rms size [m]
normalized_emittance = 1e-1      # um-rad (mostly WEAK FOCUSING, check the corresponding beta function for a given setup)
bunch_energy_spread = 1e-4       # initial energy spread
lam_u = 0.04                     # undulator period [m]
K = 2.                           # undulator parameter
ku = 2 * math.pi / lam_u         # undulator wavenumber
# Scan Ranges
Q_vals = np.array([34e-12])#np.logspace(-10.4, -8.5, 100)#np.array([50e-12])      # total charge: in Coulombs
transverse_current_profile_uniform = False
longitudinal_current_profile_uniform = True
longitudinal_size_vals = np.array([10e-9])#np.logspace(-7, -5, 100)#np.array([10e-6])    # full bunch length [m]


Gamma prospective (assumed 5 pC per slice, 2 nm FWHM):
E_GeV = 48   # in GeV
gamma = E_GeV * 1e3 / (physical_constants["electron mass energy equivalent in MeV"][0])    # relativistic Lorentz factor
sigma_x = sigma_y = 6e-6        # single-axis rms size [m]
normalized_emittance = 1e-1      # um-rad (mostly WEAK FOCUSING, check the corresponding beta function for a given setup)
bunch_energy_spread = 3e-4       # initial energy spread
lam_u = 0.03                     # undulator period [m]
K = 2.5                           # undulator parameter
ku = 2 * math.pi / lam_u         # undulator wavenumber
# Scan Ranges
Q_vals = np.array([5e-12])#np.logspace(-10.4, -8.5, 100)#np.array([50e-12])      # total charge: in Coulombs
transverse_current_profile_uniform = False
longitudinal_current_profile_uniform = False
longitudinal_size_vals = np.array([2e-9 / FWHM_PER_RMS])  # Gaussian rms [m], assuming 2 nm FWHM per slice

"""
