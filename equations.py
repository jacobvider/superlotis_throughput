import numpy as np
import astropy.units as u
from astropy.constants import h, c
from astropy.stats import sigma_clip as astropy_sigma_clip, mad_std
from data.filters.ref_curves import load_filter_transmission


def _spectral_stack(data, wavelength_grid=None):
    """
    Return spectra on one common wavelength grid.

    Parameters
    ----------
    data : array-like
        One spectrum with shape (n_wave, >=2), or repeated spectra
        with shape (n_repeat, n_wave, >=2).

        Column 0 = wavelength
        Column 1 = detector signal

    wavelength_grid : array-like, optional
        Grid to interpolate onto. If omitted, the wavelength grid
        of the first spectrum is used.

    Returns
    -------
    wavelength_grid : ndarray
        Common wavelength grid.

    stack : ndarray
        Signal array with shape (n_repeat, n_wave).

    Notes
    -----
    Repeated laboratory scans are not assumed to have perfectly
    identical wavelength samples. Each scan is interpolated onto
    one common wavelength grid before being combined.
    """
    arr = np.asarray(data, dtype=float)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[-1] < 2:
        raise ValueError('spectral data must have shape (n_wave, >=2) or (n_repeat, n_wave, >=2)')
    if wavelength_grid is None:
        wavelength_grid = np.asarray(arr[0, :, 0], dtype=float)
    else:
        wavelength_grid = np.asarray(wavelength_grid, dtype=float)
    stack = np.full((arr.shape[0], wavelength_grid.size), np.nan, dtype=float)
    for i, scan in enumerate(arr):
        wv = np.asarray(scan[:, 0], dtype=float)
        signal = np.asarray(scan[:, 1], dtype=float)
        good = np.isfinite(wv) & np.isfinite(signal)
        if np.count_nonzero(good) < 2:
            continue
        wv = wv[good]
        signal = signal[good]
        order = np.argsort(wv)
        wv = wv[order]
        signal = signal[order]
        unique_wv, inverse = np.unique(wv, return_inverse=True)
        if unique_wv.size != wv.size:
            sums = np.bincount(inverse, weights=signal)
            counts = np.bincount(inverse)
            signal = sums / counts
            wv = unique_wv
        stack[i] = np.interp(wavelength_grid, wv, signal, left=np.nan, right=np.nan)
    return (wavelength_grid, stack)


def restrict_spectral_range(data, wavelength_range=None):
    """
    Restrict raw spectral measurements before averaging or transmission
    calculation.

    Parameters
    ----------
    data : array-like
        One spectrum with shape (n_wave, >=2), or repeated spectra with
        shape (n_repeat, n_wave, >=2). Column 0 must be wavelength.
    wavelength_range : (float, float), optional
        Inclusive wavelength interval in the native wavelength units of
        ``data``. If omitted, the data are returned unchanged.

    Returns
    -------
    filtered : ndarray
        Input spectra restricted to the requested wavelength interval.

    Notes
    -----
    This function is intended for physically motivated wavelength cuts
    made before calculating transmission. It should not be used to force
    the measured transmission curve to match a comparison/reference
    filter.
    """
    arr = np.asarray(data, dtype=float)

    if wavelength_range is None:
        return arr.copy()

    if arr.ndim == 2:
        arr3 = arr[None, ...]
        squeeze = True
    elif arr.ndim == 3:
        arr3 = arr
        squeeze = False
    else:
        raise ValueError(
            "spectral data must have shape (n_wave, >=2) or "
            "(n_repeat, n_wave, >=2)"
        )

    if arr3.shape[-1] < 2:
        raise ValueError("spectral data must contain wavelength and signal columns")

    lo, hi = map(float, wavelength_range)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        raise ValueError("wavelength_range must contain finite values with min < max")

    # Use the first scan to define the common wavelength selection.
    wavelength = np.asarray(arr3[0, :, 0], dtype=float)
    keep = np.isfinite(wavelength) & (wavelength >= lo) & (wavelength <= hi)

    if np.count_nonzero(keep) < 2:
        raise ValueError("wavelength_range retains fewer than two spectral samples")

    filtered = arr3[:, keep, :].copy()

    return filtered[0] if squeeze else filtered


def _robust_mean_sem(values, sigma=4.0, maxiters=3):
    """
    Robust mean and uncertainty on the mean along repeat axis 0.

    Outliers are rejected independently at each wavelength using
    Astropy sigma clipping with a median center and MAD-based
    scatter estimate.

    Returns
    -------
    mean : ndarray
        Mean of retained measurements.

    sem : ndarray
        Standard error of the retained measurements.

    n : ndarray
        Number of retained samples at each wavelength.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError('values must have shape (n_repeat, n_wavelength)')
    masked = astropy_sigma_clip(values, sigma=sigma, maxiters=maxiters, axis=0, cenfunc='median', stdfunc=mad_std, masked=True, copy=True)
    work = masked.filled(np.nan)
    n = np.sum(np.isfinite(work), axis=0)
    mean = np.nanmean(work, axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        std = np.nanstd(work, axis=0, ddof=1)
        sem = std / np.sqrt(n)
    sem[n < 2] = np.nan
    return (mean, sem, n)

def avg_list(spectra, darks, filter_size=None, *, sigma_clip=4.0, maxiters=3):
    """
    Combine repeated spectra after dark subtraction.

    Procedure
    ---------
    1. Put all scans onto the same wavelength grid.
    2. Robustly combine light and dark measurements separately.
    3. Subtract the mean dark signal.
    4. Propagate the uncertainty on each mean.

    Notes
    -----
    ``filter_size`` is retained only for backwards compatibility.
    It is deliberately not used to smooth the science curve.
    """
    wavelength, spectrum_stack = _spectral_stack(spectra)
    _, dark_stack = _spectral_stack(darks, wavelength_grid=wavelength)
    average_spectrum, sem_spectrum, _ = _robust_mean_sem(spectrum_stack, sigma=sigma_clip, maxiters=maxiters)
    average_dark, sem_dark, _ = _robust_mean_sem(dark_stack, sigma=sigma_clip, maxiters=maxiters)
    average = average_spectrum - average_dark
    average_std = np.sqrt(sem_spectrum ** 2 + sem_dark ** 2)
    return (average, average_std)

def detector_count_rate(data, dark_data, exptime, filter_size=None, *, sigma_clip=4.0, maxiters=3):
    """
    Calculate robust dark-subtracted laboratory count rate.
    """
    if exptime is None or exptime <= 0:
        raise ValueError('exptime must be positive')
    average, std = avg_list(data, dark_data, filter_size, sigma_clip=sigma_clip, maxiters=maxiters)
    rate = average / exptime
    rate_std = std / exptime
    return (rate, rate_std)

def transmission(filter_rate, reference_rate, filter_rate_std, reference_rate_std, *, reference_snr_min=5.0, reference_floor_fraction=0.01):
    """
    Calculate filter transmission and propagated uncertainty.

    Transmission is

        T = filter_rate / reference_rate

    Reference-quality cuts are applied before the ratio is evaluated.
    A wavelength point is used only where the reference measurement:
        - is finite,
        - is positive,
        - exceeds a selected fraction of its peak,
        - has finite uncertainty,
        - has sufficient S/N.

    This prevents low-signal reference measurements from generating
    unstable transmission values.
    """
    filter_rate = np.asarray(filter_rate, dtype=float)
    reference_rate = np.asarray(reference_rate, dtype=float)
    filter_rate_std = np.asarray(filter_rate_std, dtype=float)
    reference_rate_std = np.asarray(reference_rate_std, dtype=float)

    with np.errstate(divide='ignore', invalid='ignore'):
        reference_snr = reference_rate / reference_rate_std

    positive_reference = reference_rate[
        np.isfinite(reference_rate) & (reference_rate > 0)
    ]

    if positive_reference.size:
        reference_floor = (
            reference_floor_fraction * np.nanmax(positive_reference)
        )
    else:
        reference_floor = np.inf

    valid = (
        np.isfinite(filter_rate)
        & np.isfinite(reference_rate)
        & np.isfinite(filter_rate_std)
        & np.isfinite(reference_rate_std)
        & np.isfinite(reference_snr)
        & (reference_rate > reference_floor)
        & (reference_snr >= reference_snr_min)
    )

    trans = np.full(reference_rate.shape, np.nan, dtype=float)
    trans_std = np.full(reference_rate.shape, np.nan, dtype=float)

    with np.errstate(divide='ignore', invalid='ignore'):
        trans[valid] = filter_rate[valid] / reference_rate[valid]

        trans_std[valid] = np.sqrt(
            (filter_rate_std[valid] / reference_rate[valid]) ** 2
            + (
                filter_rate[valid]
                * reference_rate_std[valid]
                / reference_rate[valid] ** 2
            ) ** 2
        )

    return (trans, trans_std)

def combine_transmission_curves(curves, *, wavelength_grid=None, min_std=1e-12):
    """
    Inverse-variance combine independent transmission measurements.

    Parameters
    ----------
    curves : iterable
        Iterable of

            (wavelength, transmission, transmission_std)

    wavelength_grid : optional
        Output wavelength grid. Defaults to the first curve.

    min_std : float
        Minimum accepted uncertainty.

    Returns
    -------
    wavelength : Quantity or ndarray
    transmission : ndarray
    transmission_std : ndarray
    """
    curves = list(curves)
    if not curves:
        raise ValueError('curves must contain at least one transmission curve')
    first_wv = curves[0][0]
    unit = getattr(first_wv, 'unit', None)

    def _wv_values(wv):
        if hasattr(wv, 'to_value'):
            if unit is not None:
                return np.asarray(wv.to_value(unit), dtype=float)
            return np.asarray(wv.value, dtype=float)
        return np.asarray(wv, dtype=float)
    if wavelength_grid is None:
        grid = _wv_values(first_wv)
    else:
        grid = _wv_values(wavelength_grid)
    trans_stack = []
    std_stack = []
    for wv, trans, std in curves:
        x = _wv_values(wv)
        y = np.asarray(trans, dtype=float)
        s = np.asarray(std, dtype=float)
        good = np.isfinite(x) & np.isfinite(y) & np.isfinite(s) & (s > min_std)
        if np.count_nonzero(good) < 2:
            trans_stack.append(np.full(grid.size, np.nan))
            std_stack.append(np.full(grid.size, np.nan))
            continue
        order = np.argsort(x[good])
        xg = x[good][order]
        yg = y[good][order]
        sg = s[good][order]
        trans_stack.append(np.interp(grid, xg, yg, left=np.nan, right=np.nan))
        std_stack.append(np.interp(grid, xg, sg, left=np.nan, right=np.nan))
    trans_stack = np.asarray(trans_stack)
    std_stack = np.asarray(std_stack)
    valid = np.isfinite(trans_stack) & np.isfinite(std_stack) & (std_stack > min_std)
    weights = np.where(valid, 1.0 / std_stack ** 2, 0.0)
    weight_sum = np.sum(weights, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        weighted_trans = np.sum(weights * np.where(valid, trans_stack, 0.0), axis=0) / weight_sum
        weighted_std = np.sqrt(1.0 / weight_sum)
    weighted_trans[weight_sum == 0] = np.nan
    weighted_std[weight_sum == 0] = np.nan
    if unit is not None:
        grid = grid * unit
    return (grid, weighted_trans, weighted_std)

def trans_calc(dtype, *, filter_data=None, ref_data=None, filter_dark_data=None, ref_dark_data=None, filter_exptime=None, ref_exptime=None, xml_input=None, sigma_clip=4.0, maxiters=3, reference_snr_min=5.0, reference_floor_fraction=0.01, wavelength_range=None):
    """
    Calculate or load a filter transmission curve.

    For laboratory data, repeated spectra are robustly combined,
    dark-subtracted, divided by the reference measurement, and
    supplied with propagated uncertainty.

    For XML/reference curves, transmission_std is returned as None.
    """
    if dtype == 'lab':
        # Restrict the raw filter, reference, and dark spectra before
        # robust averaging, dark subtraction, or transmission division.
        filter_data = restrict_spectral_range(
            filter_data,
            wavelength_range=wavelength_range,
        )
        ref_data = restrict_spectral_range(
            ref_data,
            wavelength_range=wavelength_range,
        )
        filter_dark_data = restrict_spectral_range(
            filter_dark_data,
            wavelength_range=wavelength_range,
        )
        ref_dark_data = restrict_spectral_range(
            ref_dark_data,
            wavelength_range=wavelength_range,
        )

        filter_arr = np.asarray(filter_data, dtype=float)

        if filter_arr.ndim == 2:
            wavelength = filter_arr[:, 0] * u.nm
        elif filter_arr.ndim == 3:
            wavelength = filter_arr[0, :, 0] * u.nm
        else:
            raise ValueError('filter_data has an unsupported shape')

        filter_rate, filter_rate_std = detector_count_rate(
            filter_data,
            filter_dark_data,
            filter_exptime,
            sigma_clip=sigma_clip,
            maxiters=maxiters,
        )

        reference_rate, reference_rate_std = detector_count_rate(
            ref_data,
            ref_dark_data,
            ref_exptime,
            sigma_clip=sigma_clip,
            maxiters=maxiters,
        )

        if filter_rate.shape != reference_rate.shape:
            raise ValueError(
                "filter and reference spectra do not have matching "
                "wavelength-grid lengths after pre-filtering"
            )

        trans, trans_std = transmission(
            filter_rate,
            reference_rate,
            filter_rate_std,
            reference_rate_std,
            reference_snr_min=reference_snr_min,
            reference_floor_fraction=reference_floor_fraction,
        )

        return (wavelength, trans, trans_std)
    if dtype == 'xml':
        wavelength, trans = load_filter_transmission(xml_input, wavelength_unit=u.AA)
        return (wavelength, trans, None)
    raise ValueError("dtype must be either 'lab' or 'xml'")

def trans_calc_combined(measurements, *, wavelength_grid=None, sigma_clip=4.0, maxiters=3, reference_snr_min=5.0, reference_floor_fraction=0.01):
    """
    Process and inverse-variance combine multiple lab transmissions.
    """
    curves = []
    required = ('filter_data', 'ref_data', 'filter_dark_data', 'ref_dark_data', 'filter_exptime', 'ref_exptime')
    for measurement in measurements:
        missing = [key for key in required if key not in measurement]
        if missing:
            raise ValueError('measurement is missing required key(s): ' + ', '.join(missing))
        curve = trans_calc('lab', filter_data=measurement['filter_data'], ref_data=measurement['ref_data'], filter_dark_data=measurement['filter_dark_data'], ref_dark_data=measurement['ref_dark_data'], filter_exptime=measurement['filter_exptime'], ref_exptime=measurement['ref_exptime'], sigma_clip=sigma_clip, maxiters=maxiters, reference_snr_min=reference_snr_min, reference_floor_fraction=reference_floor_fraction)
        curves.append(curve)
    return combine_transmission_curves(curves, wavelength_grid=wavelength_grid)

def evaluate_curve(wavelengths, curve_wv, curve_values):
    """
    Interpolate a response curve onto a wavelength grid.

    Both wavelength arrays must be Astropy Quantities.
    The curve wavelengths are converted to the units of the
    requested wavelength grid before interpolation.
    """
    wavelengths = u.Quantity(wavelengths)
    curve_wv = u.Quantity(curve_wv).to(wavelengths.unit)

    return np.interp(
        wavelengths.value,
        curve_wv.value,
        np.asarray(curve_values, dtype=float)
    )

def telescope_transmission(wavelengths, ccd_wv, ccd_qe, primary_wv, primary_reflectivity, secondary_wv, secondary_reflectivity):
    """Calculate telescope + detector transmission."""

    qe = evaluate_curve(wavelengths, ccd_wv, ccd_qe)
    print(qe)
    r1 = evaluate_curve(wavelengths, primary_wv, primary_reflectivity)
    print(r1)
    r2 = evaluate_curve(wavelengths, secondary_wv, secondary_reflectivity)
    print(r2)

    return r1 * r2 * qe

def geometric_collecting_area(primary_diameter=60 * u.cm, secondary_diameter=24 * u.cm):
    """
    Geometric collecting area of the obstructed aperture.
    """
    primary_diameter = u.Quantity(primary_diameter)
    secondary_diameter = u.Quantity(secondary_diameter)
    area = (np.pi / 4) * ((primary_diameter ** 2) - (secondary_diameter ** 2))
    return area.to(u.cm ** 2)

def effective_area(wavelengths, filter_wv, filter_trans, telescope_trans, *, primary_diameter=60*u.cm, secondary_diameter=24*u.cm, filter_trans_std=None):
    """Calculate above-atmosphere effective area."""

    collecting_area = geometric_collecting_area(primary_diameter, secondary_diameter)
    filter_on_grid = evaluate_curve(wavelengths, filter_wv, filter_trans)

    a_eff = collecting_area * filter_on_grid * telescope_trans

    a_eff_std = None
    if filter_trans_std is not None:
        filter_std_on_grid = evaluate_curve(wavelengths, filter_wv, filter_trans_std)
        a_eff_std = collecting_area * telescope_trans * filter_std_on_grid

    return a_eff, a_eff_std, filter_on_grid

def ground_effective_area(wavelengths, a_eff, atmo_wv, atmo_trans, *, a_eff_std=None):
    """Apply atmospheric transmission to an effective-area curve."""

    atmosphere = evaluate_curve(wavelengths, atmo_wv, atmo_trans)

    a_eff_ground = a_eff * atmosphere
    a_eff_ground_std = None if a_eff_std is None else a_eff_std * atmosphere

    return a_eff_ground, a_eff_ground_std, atmosphere

def throughput(wavelengths, filter_wv, filter_trans, ccd_wv, ccd_qe, primary_wv, primary_reflectivity, secondary_wv, secondary_reflectivity, atmo_wv, atmo_trans):
    """
    Calculate dimensionless ground-level system throughput.

    T_system(lambda)
        = T_filter
        * R_primary
        * R_secondary
        * QE
        * T_atmosphere
    """
    telescope_trans = telescope_transmission(wavelengths=wavelengths, ccd_wv=ccd_wv, ccd_qe=ccd_qe, primary_wv=primary_wv, primary_reflectivity=primary_reflectivity, secondary_wv=secondary_wv, secondary_reflectivity=secondary_reflectivity)
    filter_on_grid = evaluate_curve(wavelengths, filter_wv, filter_trans)
    atmosphere = evaluate_curve(wavelengths, atmo_wv, atmo_trans)
    system_throughput = filter_on_grid * telescope_trans * atmosphere
    return (wavelengths, system_throughput)

def source_count_rate(wavelengths, flux_lambda, throughput, collecting_area):
    """
    Calculate predicted detected photoelectron rate.

    For a photon-counting detector,

        C = integral[
                F_lambda(lambda)
                * lambda / (h c)
                * A_geom
                * T_system(lambda)
                d lambda
            ]

    which is equivalent to integrating the source photon flux
    against the system effective area.

    Parameters
    ----------
    wavelengths : Quantity
        Wavelength grid.

    flux_lambda : Quantity
        Spectral flux density, convertible to

            erg / (s cm^2 Angstrom)

    throughput : array-like
        Dimensionless system throughput sampled on ``wavelengths``.

    collecting_area : Quantity
        Geometric collecting area.

    Returns
    -------
    rate : Quantity
        Predicted detected rate in 1/s.
    """
    lam = u.Quantity(wavelengths).to(u.AA)
    F_lambda = u.Quantity(flux_lambda).to(u.erg / (u.s * u.cm ** 2 * u.AA))
    area = u.Quantity(collecting_area).to(u.cm ** 2)
    throughput = np.asarray(throughput, dtype=float)
    if lam.shape != F_lambda.shape:
        raise ValueError('wavelengths and flux_lambda must have the same shape')
    if lam.shape != throughput.shape:
        raise ValueError('wavelengths and throughput must have the same shape')
    photon_energy = (h * c / lam).to(u.erg)
    photon_flux_density = F_lambda / photon_energy
    detected_rate_density = photon_flux_density * area * throughput
    rate = np.trapezoid(detected_rate_density.value, x=lam.value) * detected_rate_density.unit * u.AA
    return rate.to(1 / u.s)

def source_count_rate_from_effective_area(wavelengths, flux_lambda, effective_area_curve):
    """
    Calculate source count rate directly from an effective-area curve.

    C = integral[
            F_lambda(lambda)
            * lambda / (h c)
            * A_eff(lambda)
            d lambda
        ]

    This is mathematically equivalent to ``source_count_rate`` but
    is often the cleaner form for publication because effective area
    already includes collecting area and throughput.
    """
    lam = u.Quantity(wavelengths).to(u.AA)
    F_lambda = u.Quantity(flux_lambda).to(u.erg / (u.s * u.cm ** 2 * u.AA))
    a_eff = u.Quantity(effective_area_curve).to(u.cm ** 2)
    if lam.shape != F_lambda.shape or lam.shape != a_eff.shape:
        raise ValueError('wavelengths, flux_lambda, and effective_area_curve must have the same shape')
    photon_energy = (h * c / lam).to(u.erg)
    photon_flux_density = F_lambda / photon_energy
    detected_rate_density = photon_flux_density * a_eff
    rate = np.trapezoid(detected_rate_density.value, x=lam.value) * detected_rate_density.unit * u.AA
    return rate.to(1 / u.s)

# def photometric_count_rate(source_wavelengths, flux_lambda, collecting_area, filter_dtype, *, filter_data=None, ref_data=None, filter_dark_data=None, ref_dark_data=None, filter_exptime=None, ref_exptime=None, xml_input=None, ccd_wv=None, ccd_qe=None, primary_wv=None, primary_reflectivity=None, secondary_wv=None, secondary_reflectivity=None, atmo_wv=None, atmo_trans=None):
#     """
#     Calculate predicted source count rate from the full response model.
#     """
#     filter_wv, filter_trans, _ = trans_calc(filter_dtype, filter_data=filter_data, ref_data=ref_data, filter_dark_data=filter_dark_data, ref_dark_data=ref_dark_data, filter_exptime=filter_exptime, ref_exptime=ref_exptime, xml_input=xml_input)
#     wavelengths, system_throughput = throughput(wavelengths=source_wavelengths, filter_wv=filter_wv, filter_trans=filter_trans, ccd_wv=ccd_wv, ccd_qe=ccd_qe, primary_wv=primary_wv, primary_reflectivity=primary_reflectivity, secondary_wv=secondary_wv, secondary_reflectivity=secondary_reflectivity, atmo_wv=atmo_wv, atmo_trans=atmo_trans)
#     return source_count_rate(wavelengths=wavelengths, flux_lambda=flux_lambda, throughput=system_throughput, collecting_area=collecting_area)

# def source_electrons(count_rate, exptime):
#     """
#     Number of detected source electrons in one exposure.
#     """
#     if isinstance(count_rate, u.Quantity):
#         rate = count_rate.to_value(1 / u.s)
#     else:
#         rate = np.asarray(count_rate, dtype=float)
#     if isinstance(exptime, u.Quantity):
#         t = exptime.to_value(u.s)
#     else:
#         t = float(exptime)
#     if t <= 0:
#         raise ValueError('exptime must be positive')
#     if np.any(rate < 0):
#         raise ValueError('count_rate cannot be negative')
#     return rate * t

def _noise_rate_value(value, name):
    """
    Convert a rate-like input to a numerical value in 1/s.

    Pixel-normalized quantities should be supplied numerically
    in e-/s/pixel, because the pixel count is handled separately.
    """
    if isinstance(value, u.Quantity):
        try:
            return value.to_value(1 / u.s)
        except u.UnitConversionError:
            raise u.UnitConversionError(f'{name} must be convertible to 1/s, or supplied numerically in e-/s/pixel.')
    return float(value)

def signal_to_noise(count_rate, exptime, n_pix, sky_rate_per_pix, *, dark_current=0.0001, read_noise=3.5, n_reads=1):
    """
    CCD signal-to-noise ratio for aperture photometry.

    Uses

        SNR = N_source / sqrt(
            N_source
            + N_sky
            + N_dark
            + N_read
        )

    with

        N_source = C_source * t

        N_sky = n_pix * C_sky * t

        N_dark = n_pix * C_dark * t

        N_read = n_pix * n_reads * RN^2

    Parameters
    ----------
    count_rate : float or Quantity
        Detected source rate in e-/s.

    exptime : float or Quantity
        Exposure time.

    n_pix : float
        Number of pixels in the photometric aperture.

    sky_rate_per_pix : float or Quantity
        Sky-background rate in e-/s/pixel.

        If a Quantity is supplied, use units convertible to 1/s;
        the per-pixel normalization is represented by ``n_pix``.

    dark_current : float or Quantity, optional
        Dark current in e-/s/pixel.

    read_noise : float, optional
        Read noise in e-/pixel/read.

    n_reads : int, optional
        Number of statistically independent detector reads
        contributing to the exposure.

    Returns
    -------
    snr : float or ndarray
        Signal-to-noise ratio.
    """
    if isinstance(exptime, u.Quantity):
        t = exptime.to_value(u.s)
    else:
        t = float(exptime)
    if isinstance(count_rate, u.Quantity):
        source_rate = count_rate.to_value(1 / u.s)
    else:
        source_rate = np.asarray(count_rate, dtype=float)
    sky_rate = _noise_rate_value(sky_rate_per_pix, 'sky_rate_per_pix')
    dark_rate = _noise_rate_value(dark_current, 'dark_current')
    n_pix = float(n_pix)
    n_reads = int(n_reads)
    read_noise = float(read_noise)
    if t <= 0:
        raise ValueError('exptime must be positive')
    if n_pix <= 0:
        raise ValueError('n_pix must be positive')
    if n_reads <= 0:
        raise ValueError('n_reads must be positive')
    if np.any(source_rate < 0):
        raise ValueError('count_rate cannot be negative')
    if sky_rate < 0 or dark_rate < 0 or read_noise < 0:
        raise ValueError('noise terms cannot be negative')
    source_counts = source_rate * t
    background_variance = n_pix * (sky_rate * t + dark_rate * t + n_reads * read_noise ** 2)
    total_variance = source_counts + background_variance
    with np.errstate(divide='ignore', invalid='ignore'):
        snr = source_counts / np.sqrt(total_variance)
    return snr

def limiting_count_rate(exptime, n_pix, sky_rate_per_pix, *, dark_current=0.0001, read_noise=3.5, n_reads=1, snr_threshold=5.0):
    """
    Solve analytically for the source count rate required to reach
    a specified CCD signal-to-noise ratio.

    Starting from

        q = N / sqrt(N + B)

    where

        N = source electrons

        B = n_pix * (
                C_sky * t
                + C_dark * t
                + n_reads * RN^2
            )

    the positive solution is

        N_lim = 0.5 * [
            q^2
            + sqrt(q^4 + 4 q^2 B)
        ]

    and

        C_lim = N_lim / t.

    Returns
    -------
    count_rate_lim : Quantity
        Required source count rate in 1/s.
    """
    if isinstance(exptime, u.Quantity):
        t = exptime.to_value(u.s)
    else:
        t = float(exptime)
    sky_rate = _noise_rate_value(sky_rate_per_pix, 'sky_rate_per_pix')
    dark_rate = _noise_rate_value(dark_current, 'dark_current')
    n_pix = float(n_pix)
    n_reads = int(n_reads)
    read_noise = float(read_noise)
    q = float(snr_threshold)
    if t <= 0:
        raise ValueError('exptime must be positive')
    if n_pix <= 0:
        raise ValueError('n_pix must be positive')
    if n_reads <= 0:
        raise ValueError('n_reads must be positive')
    if q <= 0:
        raise ValueError('snr_threshold must be positive')
    if sky_rate < 0 or dark_rate < 0 or read_noise < 0:
        raise ValueError('noise terms cannot be negative')
    background_variance = n_pix * (sky_rate * t + dark_rate * t + n_reads * read_noise ** 2)
    source_counts_lim = 0.5 * (q ** 2 + np.sqrt(q ** 4 + 4.0 * q ** 2 * background_variance))
    count_rate_lim = source_counts_lim / t
    return count_rate_lim / u.s

def magnitude_from_count_rate_ratio(reference_magnitude, reference_count_rate, target_count_rate):
    """
    Convert a count-rate ratio into a magnitude.

    For two spectra with the same spectral shape but different
    overall normalizations,

        m_target - m_ref
            = -2.5 log10(
                C_target / C_ref)

    therefore

        m_target
            = m_ref- 2.5 log10(
                    C_target / C_ref
                ).

    No explicit photometric zeropoint is calculated.

    Important
    ---------
    The reference and target are assumed to have the same SED shape.
    The target is therefore a scaled version of the reference SED.

    If ``reference_magnitude`` is a Swift/UVOT-u magnitude, the
    returned magnitude is a predicted UVOT-u-equivalent magnitude
    for a source with that same SED shape.
    """
    if isinstance(reference_count_rate, u.Quantity):
        ref_rate = reference_count_rate.to_value(1 / u.s)
    else:
        ref_rate = np.asarray(reference_count_rate, dtype=float)
    if isinstance(target_count_rate, u.Quantity):
        target_rate = target_count_rate.to_value(1 / u.s)
    else:
        target_rate = np.asarray(target_count_rate, dtype=float)
    if np.any(ref_rate <= 0):
        raise ValueError('reference_count_rate must be positive')
    if np.any(target_rate <= 0):
        raise ValueError('target_count_rate must be positive')
    return np.asarray(reference_magnitude, dtype=float) - 2.5 * np.log10(target_rate / ref_rate)

def limiting_magnitude_from_reference(reference_magnitude, reference_count_rate, exptime, n_pix, sky_rate_per_pix, *, dark_current=0.0001, read_noise=3.5, n_reads=1, snr_threshold=5.0):
    """
    Calculate a limiting magnitude without a synthetic zeropoint.

    Procedure
    ---------
    1. Determine the source count rate required to reach the requested S/N using the CCD noise equation.

    2. Compare that limiting count rate with the predicted Super-LOTIS count rate of a reference SED whose magnitude is known.

    3. Use m_lim = m_ref - 2.5 log10(C_lim / C_ref).

    Returns
    -------
    limiting_magnitude : float or ndarray
    limiting_count_rate : Quantity
    snr_check : float or ndarray
        S/N obtained by feeding the limiting count rate back into
        ``signal_to_noise``. This should agree with snr_threshold
        to numerical precision.
    """
    count_rate_lim = limiting_count_rate(exptime=exptime, n_pix=n_pix, sky_rate_per_pix=sky_rate_per_pix, dark_current=dark_current, read_noise=read_noise, n_reads=n_reads, snr_threshold=snr_threshold)
    mag_lim = magnitude_from_count_rate_ratio(reference_magnitude=reference_magnitude, reference_count_rate=reference_count_rate, target_count_rate=count_rate_lim)
    snr_check = signal_to_noise(count_rate=count_rate_lim, exptime=exptime, n_pix=n_pix, sky_rate_per_pix=sky_rate_per_pix, dark_current=dark_current, read_noise=read_noise, n_reads=n_reads)
    return (mag_lim, count_rate_lim, snr_check)

def superlotis_limiting_magnitude(source_wavelengths, flux_lambda, reference_magnitude, filter_dtype, *, filter_data=None, ref_data=None, filter_dark_data=None, ref_dark_data=None, filter_exptime=None, ref_exptime=None, xml_input=None, ccd_wv=None, ccd_qe=None, primary_wv=None, primary_reflectivity=None, secondary_wv=None, secondary_reflectivity=None, atmo_wv=None, atmo_trans=None, primary_diameter=60 * u.cm, secondary_diameter=24 * u.cm, exptime=300 * u.s, n_pix=None, sky_rate_per_pix=None, dark_current=0.0001, read_noise=3.5, n_reads=1, snr_threshold=5.0):
    """
    Predict the Super-LOTIS limiting magnitude directly from a
    reference SED without calculating a synthetic zeropoint.

    The input ``flux_lambda`` must correspond to the same absolute
    source represented by ``reference_magnitude``.

    Example
    -------
    ``flux_lambda``:
        CALSPEC spectrum of a calibration star.

    ``reference_magnitude``:
        That same star's Swift/UVOT-u magnitude.

    Calculation
    -----------
    reference SED
        -> Super-LOTIS ground effective area
        -> predicted reference count rate

    CCD noise model
        -> limiting Super-LOTIS count rate

    count-rate ratio
        -> limiting magnitude in the reference magnitude system

    Important
    ---------
    Because Super-LOTIS U and Swift/UVOT u do not have identical
    spectral response curves, the resulting limiting magnitude is
    SED-dependent. For the paper, this should be evaluated for more
    than one representative reference SED if the passband mismatch
    is significant.
    """
    if n_pix is None:
        raise ValueError('n_pix is required for a limiting-magnitude calculation')
    if sky_rate_per_pix is None:
        raise ValueError('sky_rate_per_pix is required for a limiting-magnitude calculation')
    wavelengths_q = u.Quantity(source_wavelengths)
    wavelength_unit = wavelengths_q.unit
    wavelengths = wavelengths_q.to_value(wavelength_unit)

    def _curve_wavelength_values(curve_wv):
        curve_q = u.Quantity(curve_wv)
        return curve_q.to_value(wavelength_unit)
    filter_wv, filter_trans, filter_trans_std = trans_calc(filter_dtype, filter_data=filter_data, ref_data=ref_data, filter_dark_data=filter_dark_data, ref_dark_data=ref_dark_data, filter_exptime=filter_exptime, ref_exptime=ref_exptime, xml_input=xml_input)
    filter_wv_values = _curve_wavelength_values(filter_wv)
    ccd_wv_values = _curve_wavelength_values(ccd_wv)
    primary_wv_values = _curve_wavelength_values(primary_wv)
    secondary_wv_values = _curve_wavelength_values(secondary_wv)
    atmo_wv_values = _curve_wavelength_values(atmo_wv)
    telescope_trans = telescope_transmission(wavelengths=wavelengths, ccd_wv=ccd_wv_values, ccd_qe=ccd_qe, primary_wv=primary_wv_values, primary_reflectivity=primary_reflectivity, secondary_wv=secondary_wv_values, secondary_reflectivity=secondary_reflectivity)
    collecting_area = geometric_collecting_area(primary_diameter=primary_diameter, secondary_diameter=secondary_diameter)
    a_eff, a_eff_std, filter_on_grid = effective_area(wavelengths=wavelengths, filter_wv=filter_wv_values, filter_trans=filter_trans, telescope_trans=telescope_trans, primary_diameter=primary_diameter, secondary_diameter=secondary_diameter, filter_trans_std=filter_trans_std)
    a_eff_ground, a_eff_ground_std, atmosphere_on_grid = ground_effective_area(wavelengths=wavelengths, a_eff=a_eff, atmo_wv=atmo_wv_values, atmo_trans=atmo_trans, a_eff_std=a_eff_std)
    reference_count_rate = source_count_rate_from_effective_area(wavelengths=wavelengths_q, flux_lambda=flux_lambda, effective_area_curve=a_eff_ground)
    count_rate_lim = limiting_count_rate(exptime=exptime, n_pix=n_pix, sky_rate_per_pix=sky_rate_per_pix, dark_current=dark_current, read_noise=read_noise, n_reads=n_reads, snr_threshold=snr_threshold)
    magnitude_lim = magnitude_from_count_rate_ratio(reference_magnitude=reference_magnitude, reference_count_rate=reference_count_rate, target_count_rate=count_rate_lim)
    snr_check = signal_to_noise(count_rate=count_rate_lim, exptime=exptime, n_pix=n_pix, sky_rate_per_pix=sky_rate_per_pix, dark_current=dark_current, read_noise=read_noise, n_reads=n_reads)
    system_throughput = (a_eff_ground / collecting_area).to_value(u.dimensionless_unscaled)
    return {'wavelengths': wavelengths_q, 'collecting_area': collecting_area, 'filter_transmission': filter_on_grid, 'telescope_transmission': telescope_trans, 'atmospheric_transmission': atmosphere_on_grid, 'effective_area': a_eff, 'effective_area_std': a_eff_std, 'ground_effective_area': a_eff_ground, 'ground_effective_area_std': a_eff_ground_std, 'system_throughput': system_throughput, 'reference_magnitude': reference_magnitude, 'reference_count_rate': reference_count_rate, 'limiting_count_rate': count_rate_lim, 'limiting_magnitude': magnitude_lim, 'snr_threshold': snr_threshold, 'snr_check': snr_check, 'exptime': u.Quantity(exptime, u.s), 'n_pix': n_pix, 'sky_rate_per_pix': sky_rate_per_pix, 'dark_current': dark_current, 'read_noise': read_noise, 'n_reads': n_reads}
