"""
Shared setup for plots_final_split.ipynb.

This module contains:
- imports
- global constants
- helper functions
- shared data loading
- shared response/effective-area calculations
- source/count-rate calculations reused by multiple plots

The notebook contains the plotting cells only.

The module expects the same local project dependencies as the original
notebooks, including the `data` package, `equations.py`, DESI files,
atmospheric-extinction files, and SN spectrum files.
"""

# Imports
from pathlib import Path
import importlib
import os
import zipfile

import fitsio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import astropy.units as u
from astropy.constants import h, c
from astropy.io import fits
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from astroquery.svo_fps import SvoFps

import data.ccd
import data.mirror
import data.sn1a_lightcurves
from data.filters.lab_data import filters, refs, darks
from data.filters.ref_curves import wv as ref_wv, trans as ref_trans
import equations as e

importlib.reload(e)

# ============================================================================
# Global configuration, helper functions, and shared calculations
# ============================================================================
# All wavelength grids in this notebook use nm unless explicitly stated.
# Spectral flux densities used in response folding are erg s^-1 cm^-2 nm^-1.

MODEL_WAVELENGTH = np.linspace(300, 700) * u.nm
wv = MODEL_WAVELENGTH
wv_nm = wv.to_value(u.nm)

AIRMASS = 1.0
airmass = AIRMASS
PIXEL_SCALE_ARCSEC = 0.5
SEEING_FWHM_ARCSEC = 2.0
pixel_scale = PIXEL_SCALE_ARCSEC
seeing_fwhm = SEEING_FWHM_ARCSEC

PRIMARY_DIAMETER = 60 * u.cm
SECONDARY_DIAMETER = 24 * u.cm
DARK_CURRENT_SOPHIA = 1e-4
READ_NOISE_SOPHIA = 3.5
SNR_THRESHOLD = 5.0

FLUX_DENSITY_UNIT = u.erg / (u.s * u.cm**2 * u.nm)
flux_unit = FLUX_DENSITY_UNIT

def extinction_to_transmission(wavelength, extinction, airmass=1.0):
    wavelength = np.asarray(wavelength, dtype=float)
    extinction = np.asarray(extinction, dtype=float)

    if np.nanmedian(wavelength) > 2000:
        wavelength = wavelength / 10.0

    return wavelength, 10**(-0.4 * extinction * airmass)

def normalize_to_reference(wavelength, transmission, ref_wavelength, ref_transmission, fit_range=(300, 700)):
    ref_on_grid = np.interp(wavelength, ref_wavelength, ref_transmission, left=np.nan, right=np.nan)

    valid = (
        np.isfinite(wavelength)
        & np.isfinite(transmission)
        & np.isfinite(ref_on_grid)
        & (wavelength >= fit_range[0])
        & (wavelength <= fit_range[1])
        & (transmission > 0)
    )

    scale = np.nanmedian(ref_on_grid[valid] / transmission[valid])

    return transmission * scale, scale

# ============================================================
# Helper: only compare data where the reference filter
# actually has meaningful transmission
# ============================================================

def comparison_mask(wv, trans, std, reference,
                    reference_threshold=0.01):
    """
    Keep finite measured points only where the comparison
    filter has non-negligible transmission.
    """
    return (
        np.isfinite(wv)
        & np.isfinite(trans)
        & np.isfinite(std)
        & np.isfinite(reference)
        & (reference > reference_threshold)
    )

# Empirical Swift/UVOT U calibration (radii are arcseconds; no Angstroms).
# UVOT Digest aperture corrections, U filter (m_5arcsec - m_R):
# https://swift.gsfc.nasa.gov/analysis/uvot_digest/apercor.html
# Breeveld et al. 2010, MNRAS 406, 1687, Table 4: 12,306 U images,
# median background 1.62 counts/s in 5 arcsec (314 unbinned detector pixels).
# https://academic.oup.com/mnras/article/406/3/1687/977261
# CALDB PSF calibration: https://swift.gsfc.nasa.gov/caldb/docs/uvot/uvot_caldb_psf_02.pdf


UVOT_U_REFERENCE_RADIUS_ARCSEC = 5.0
UVOT_U_PIXEL_SCALE_ARCSEC = 0.502  # approximate native unbinned pixel scale
UVOT_U_RADIUS_TAB_ARCSEC = np.array([2., 2.5, 3., 3.5, 4., 4.5, 5.])
UVOT_U_APCORR_MAG = np.array([-0.329, -0.169, -0.103, -0.059, -0.034, -0.014, 0.])
# A negative m(5) - m(r) yields a smaller rate inside r than inside 5 arcsec.
UVOT_U_REEF5_TAB = 10.0 ** (UVOT_U_APCORR_MAG / 2.5)
UVOT_U_BACKGROUND_5ARCSEC_CPS = {'low': 0.79, 'median': 1.62, 'high': 3.10}
UVOT_U_BACKGROUND_PIXELS_5ARCSEC = 314.0
UVOT_U_BACKGROUND_CPS_PIXEL = {
    key: val / UVOT_U_BACKGROUND_PIXELS_5ARCSEC
    for key, val in UVOT_U_BACKGROUND_5ARCSEC_CPS.items()
}
# The empirical background includes detector dark counts; don't add them again.
# UVOT is photon counting; read noise is negligible in this simplified model.


def _load_local_uvot_u_reef():
    """Use a genuine CALDB U-band REEF if installed, otherwise return None.

    FITS HDUs have columns RADIUS [arcsec], REEF [relative 5-arcsec rate].
    A CALDB file is never downloaded automatically by this notebook.
    """
    candidates = []
    explicit = os.environ.get('UVOT_U_REEF_FITS', '').strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())
    if os.environ.get('CALDB'):
        candidates.extend(sorted((Path(os.environ['CALDB']) / 'data/swift/uvota/cpf/psf').glob('swureef*.fits*'), reverse=True))
    candidates.extend(sorted(Path('data/uvot_caldb').glob('swureef*.fits*'), reverse=True))
    for path in candidates:
        if not path.is_file():
            continue
        try:
            with fits.open(path) as hdus:
                for hdu in hdus[1:]:
                    if hdu.data is None or not hasattr(hdu.data, 'names'):
                        continue
                    cols = {col.upper() for col in hdu.data.names}
                    band = str(hdu.header.get('FILTER', '')).strip().upper()
                    if band != 'U' or not {'RADIUS', 'REEF'} <= cols:
                        continue
                    r = np.asarray(hdu.data['RADIUS'], float).ravel()
                    y = np.asarray(hdu.data['REEF'], float).ravel()
                    valid = np.isfinite(r) & np.isfinite(y) & (r >= 0)
                    r, y = r[valid], y[valid]
                    order = np.argsort(r)
                    r, y = r[order], y[order]
                    r, first = np.unique(r, return_index=True)
                    y = y[first]
                    if len(r) < 5 or r.min() > 2 or r.max() < 5:
                        continue
                    reference = np.interp(5., r, y)
                    if not np.isfinite(reference) or reference <= 0:
                        continue
                    return r, y / reference, str(path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f'Warning: could not read UVOT U CALDB REEF at {path}: {exc}')
    return None


_uvot_reef_file = _load_local_uvot_u_reef()
if _uvot_reef_file is None:
    UVOT_U_REEF_SOURCE = 'published UVOT U aperture-correction table'
    # Only 2--5 arcsec are directly constrained by this published table.
    # Below 2 arcsec, smooth monotone interpolation to EEF(0)=0 is a
    # visualization/model approximation, NOT measured UVOT calibration data.
    _uvot_reef_r = np.r_[0., UVOT_U_RADIUS_TAB_ARCSEC]
    _uvot_reef_f = np.r_[0., UVOT_U_REEF5_TAB]
else:
    _uvot_reef_r, _uvot_reef_f, UVOT_U_REEF_SOURCE = _uvot_reef_file

_uvot_reef_interpolator = PchipInterpolator(_uvot_reef_r, _uvot_reef_f, extrapolate=False)

def uvot_u_aperture_fraction(radius_arcsec):
    """UVOT U count rate in radius r divided by count rate in 5-arcsec aperture.

    Published-table mode is measured at r=2..5 arcsec, modeled for r<2.
    No extrapolation past the largest valid calibration radius is allowed.
    """
    radius = np.asarray(radius_arcsec, dtype=float)
    result = np.asarray(_uvot_reef_interpolator(radius), dtype=float)
    result = np.where(radius <= 0, 0., result)
    result = np.where((radius >= 0) & np.isfinite(result), np.maximum(result, 0.), np.nan)
    return float(result) if np.ndim(radius_arcsec) == 0 else result

print('UVOT U aperture source:', UVOT_U_REEF_SOURCE)
print('UVOT U fraction at 2 arcsec relative to 5 arcsec:',
      f'{uvot_u_aperture_fraction(2.):.4f}')
print('UVOT U median background:',
      f'{UVOT_U_BACKGROUND_CPS_PIXEL["median"]:.6g} counts/s/pixel')

def uvot_u_fraction_relative_to_5arcsec(radius_arcsec):
    """Empirical UVOT U enclosed-count fraction, explicitly normalized at 5 arcsec."""
    radius = np.asarray(radius_arcsec, dtype=float)
    reference = float(uvot_u_aperture_fraction(UVOT_U_REFERENCE_RADIUS_ARCSEC))
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("UVOT 5-arcsec aperture fraction must be positive.")
    return np.asarray(uvot_u_aperture_fraction(radius), dtype=float) / reference


def aperture_count_rate(total_or_reference_rate, enclosed_fraction):
    """Count rate inside a circular aperture."""
    return np.asarray(total_or_reference_rate, dtype=float) * np.asarray(enclosed_fraction, dtype=float)


# ---------------------------------------------------------------------------
# Published Swift/UVOT U-band photometry used as an empirical reference
# ---------------------------------------------------------------------------
# Chakradhari et al. (2019), MNRAS 487, 1886-1904, Sec. 2.1.1 / Table 5:
# SN 2009ig UVOT photometry used a 5-arcsec source aperture. The brightest
# reported U-band point has u = 13.200 +/- 0.028 mag. Using ZP_U = 18.34,
# C = 10**((ZP - m)/2.5) gives 113.76 counts/s, with 2.93 counts/s uncertainty.
# Paper: https://academic.oup.com/mnras/article/487/2/1886/5491297
#
# Keep this EMPIRICAL measurement separate from source_count_rates below,
# which are SYNTHETIC rates obtained by folding normalized SN spectra through
# model effective-area curves.

def count_rate_from_magnitude(magnitude, zeropoint):
    """Convert a magnitude to count rate using m = ZP - 2.5 log10(C)."""
    magnitude = np.asarray(magnitude, dtype=float)
    return 10.0 ** ((float(zeropoint) - magnitude) / 2.5)


def count_rate_uncertainty_from_magnitude(count_rate, magnitude_uncertainty):
    """Propagate a magnitude uncertainty into count-rate uncertainty."""
    count_rate = np.asarray(count_rate, dtype=float)
    magnitude_uncertainty = np.asarray(magnitude_uncertainty, dtype=float)
    return (np.log(10.0) / 2.5) * count_rate * magnitude_uncertainty


PUBLISHED_UVOT_U_PHOTOMETRY = {
    "SN 2009ig": {
        "filter": "Swift/UVOT U",
        "effective_wavelength_angstrom": 3465.0,
        "reference_aperture_radius_arcsec": 5.0,
        "magnitude": 13.200,
        "magnitude_uncertainty": 0.028,
        "zeropoint": 18.34,
        "reference": "Chakradhari et al. 2019, MNRAS 487, 1886-1904",
        "url": "https://academic.oup.com/mnras/article/487/2/1886/5491297",
    },
}

for _source_name, _measurement in PUBLISHED_UVOT_U_PHOTOMETRY.items():
    _rate = float(count_rate_from_magnitude(
        _measurement["magnitude"], _measurement["zeropoint"]
    ))
    _rate_unc = float(count_rate_uncertainty_from_magnitude(
        _rate, _measurement["magnitude_uncertainty"]
    ))
    _measurement["count_rate_cps"] = _rate
    _measurement["count_rate_uncertainty_cps"] = _rate_unc

SN2009IG_UVOT_U = PUBLISHED_UVOT_U_PHOTOMETRY["SN 2009ig"]
SN2009IG_UVOT_U_COUNT_RATE = SN2009IG_UVOT_U["count_rate_cps"]
SN2009IG_UVOT_U_COUNT_RATE_UNCERTAINTY = SN2009IG_UVOT_U["count_rate_uncertainty_cps"]


def published_uvot_u_count_rate_at_radius(source_name, radius_arcsec):
    """Scale a published 5-arcsec UVOT U rate to another calibrated radius."""
    measurement = PUBLISHED_UVOT_U_PHOTOMETRY[source_name]
    if not np.isclose(
        measurement["reference_aperture_radius_arcsec"],
        UVOT_U_REFERENCE_RADIUS_ARCSEC,
    ):
        raise ValueError(
            "Published UVOT U measurement is not referenced to the 5-arcsec aperture."
        )
    return aperture_count_rate(
        measurement["count_rate_cps"],
        uvot_u_fraction_relative_to_5arcsec(radius_arcsec),
    )


def published_uvot_u_count_rate_uncertainty_at_radius(source_name, radius_arcsec):
    """Scale the published UVOT U count-rate uncertainty to aperture radius."""
    measurement = PUBLISHED_UVOT_U_PHOTOMETRY[source_name]
    return aperture_count_rate(
        measurement["count_rate_uncertainty_cps"],
        uvot_u_fraction_relative_to_5arcsec(radius_arcsec),
    )

# --- Atmospheric extinction curves ---
apo_wv, apo_ext = np.loadtxt("data/atmo_extinction/apo.dat", unpack=True)
kpno_wv, kpno_ext = np.loadtxt("data/atmo_extinction/kpnoextinct.dat", unpack=True)
lapalma_wv, lapalma_ext = np.loadtxt("data/atmo_extinction/lapalma.dat", unpack=True)
mko_wv, mko_ext = np.loadtxt("data/atmo_extinction/mko.dat", unpack=True)
mtham_wv, mtham_ext = np.loadtxt("data/atmo_extinction/mtham.dat", unpack=True)

apo_wv, apo_trans = extinction_to_transmission(apo_wv, apo_ext, airmass)
kpno_wv, kpno_trans = extinction_to_transmission(kpno_wv, kpno_ext, airmass)
lapalma_wv, lapalma_trans = extinction_to_transmission(lapalma_wv, lapalma_ext, airmass)
mko_wv, mko_trans = extinction_to_transmission(mko_wv, mko_ext, airmass)
mtham_wv, mtham_trans = extinction_to_transmission(mtham_wv, mtham_ext, airmass)

apo_norm = apo_trans.copy()
kpno_norm, kpno_scale = normalize_to_reference(kpno_wv, kpno_trans, apo_wv, apo_trans)
lapalma_norm, lapalma_scale = normalize_to_reference(lapalma_wv, lapalma_trans, apo_wv, apo_trans)
mko_norm, mko_scale = normalize_to_reference(mko_wv, mko_trans, apo_wv, apo_trans)
mtham_norm, mtham_scale = normalize_to_reference(mtham_wv, mtham_trans, apo_wv, apo_trans)

aperture_radius = seeing_fwhm
r_pix = aperture_radius / pixel_scale
n_pix = np.pi * r_pix**2

b_wv, b_trans, b_trans_std = e.trans_calc(
    "lab",
    filter_data=filters["b"]["30s"],
    ref_data=refs["b"]["30s"],
    filter_dark_data=darks["30s"],
    ref_dark_data=darks["30s"],
    filter_exptime=30,
    ref_exptime=30,
    sigma_clip=50.0,
    reference_snr_min=90.0,
    reference_floor_fraction=0.1
)

b_nm = b_wv.to_value(u.nm)

uvot_b = SvoFps.get_transmission_data("Swift/UVOT.B_fil")
uvot_b_wv = u.Quantity(uvot_b["Wavelength"]).to_value(u.nm)
uvot_b_trans = np.asarray(uvot_b["Transmission"], dtype=float)

idx = np.argsort(uvot_b_wv)
uvot_b_wv, uvot_b_trans = uvot_b_wv[idx], uvot_b_trans[idx]

uvot_b_on_lab = np.interp(b_nm, uvot_b_wv, uvot_b_trans, left=np.nan, right=np.nan)

b_mask = comparison_mask(
    b_nm, b_trans, b_trans_std, uvot_b_on_lab,
    reference_threshold=0.01
)

b_wv_clean = b_nm[b_mask]
b_trans_clean = b_trans[b_mask]
b_std_clean = b_trans_std[b_mask]
b_offset_clean = uvot_b_on_lab[b_mask] - b_trans_clean



v_weighted_wv, v_weighted_trans, v_weighted_std = e.trans_calc_combined(
    [
        {
            "filter_data": filters["v"]["15s"],
            "ref_data": refs["v"]["15s"],
            "filter_dark_data": darks["15s"],
            "ref_dark_data": darks["15s"],
            "filter_exptime": 15,
            "ref_exptime": 15,
            "sigma_clip":3.0,
            "reference_snr_min":30.0,
            "reference_floor_fraction":0.02
        },
        {
            "filter_data": filters["v"]["60s"],
            "ref_data": refs["v"]["60s"],
            "filter_dark_data": darks["60s"],
            "ref_dark_data": darks["60s"],
            "filter_exptime": 60,
            "ref_exptime": 60,
            "sigma_clip":30.0,
            "reference_snr_min":50.0,
            "reference_floor_fraction":0.1
        },
    ]
)

# Swift/UVOT V
uvot_v_fil = SvoFps.get_transmission_data("Swift/UVOT.V_fil")
uvot_v_wv = u.Quantity(uvot_v_fil["Wavelength"]).to_value(u.nm)
uvot_v_trans = np.asarray(uvot_v_fil["Transmission"], dtype=float)

sort_idx = np.argsort(uvot_v_wv)
uvot_v_wv, uvot_v_trans = uvot_v_wv[sort_idx], uvot_v_trans[sort_idx]

uvot_v_reference = np.interp(
    v_weighted_wv.to_value(u.nm),
    uvot_v_wv,
    uvot_v_trans,
    left=np.nan,
    right=np.nan
)

v_offset = uvot_v_reference - v_weighted_trans

v_mask = (
    np.isfinite(v_weighted_trans)
    & np.isfinite(v_weighted_std)
    & np.isfinite(v_offset)
)

v_wv_clean = v_weighted_wv[v_mask].to_value(u.nm)
v_trans_clean = v_weighted_trans[v_mask]
v_std_clean = v_weighted_std[v_mask]
v_offset_clean = v_offset[v_mask]



r_wv, r_trans, r_trans_std = e.trans_calc(
    "lab",
    filter_data=filters["r"]["30s"],
    ref_data=refs["r"]["30s"],
    filter_dark_data=darks["30s"],
    ref_dark_data=darks["30s"],
    filter_exptime=30,
    ref_exptime=30,
    sigma_clip=20.0,
    reference_snr_min=30.0,
    reference_floor_fraction=0.1
)

# SDSS r reference
sloan_r = SvoFps.get_transmission_data("SLOAN/SDSS.rprime_filter")
sloan_r_wv = u.Quantity(sloan_r["Wavelength"]).to_value(u.nm)
sloan_r_trans = np.asarray(sloan_r["Transmission"], dtype=float)

sort_idx = np.argsort(sloan_r_wv)
sloan_r_wv, sloan_r_trans = sloan_r_wv[sort_idx], sloan_r_trans[sort_idx]

sloan_r_reference = np.interp(
    r_wv.to_value(u.nm),
    sloan_r_wv,
    sloan_r_trans,
    left=np.nan,
    right=np.nan
)

r_offset = sloan_r_reference - r_trans

r_mask = (
    np.isfinite(r_wv.value)
    & np.isfinite(r_trans)
    & np.isfinite(r_trans_std)
    & np.isfinite(r_offset)
)

r_wv_clean = r_wv[r_mask].to_value(u.nm)
r_trans_clean = r_trans[r_mask]
r_std_clean = r_trans_std[r_mask]
r_offset_clean = r_offset[r_mask]

uvot_u_fil = SvoFps.get_transmission_data("Swift/UVOT.U_fil")

uvot_wv = u.Quantity(uvot_u_fil["Wavelength"]).to_value(u.nm)
uvot_trans = np.asarray(uvot_u_fil["Transmission"], dtype=float)

sort_idx = np.argsort(uvot_wv)
uvot_wv = uvot_wv[sort_idx]
uvot_trans = uvot_trans[sort_idx]

knight_wv, knight_trans, knight_trans_std = e.trans_calc(
    "lab",
    filter_data=filters["knight"]["30s"],
    ref_data=refs["knight"]["30s"],
    filter_dark_data=darks["30s"],
    ref_dark_data=darks["30s"],
    filter_exptime=30,
    ref_exptime=30,
)

chroma_wv, chroma_trans, chroma_trans_std = e.trans_calc(
    "lab",
    filter_data=filters["chroma"]["30s"],
    ref_data=refs["chroma"]["30s"],
    filter_dark_data=darks["30s"],
    ref_dark_data=darks["30s"],
    filter_exptime=30,
    ref_exptime=30,
)

uvot_on_knight = np.interp(np.asarray(knight_wv),np.asarray(ref_wv["Swift.UVOT.U_fil"]),np.asarray(ref_trans["Swift.UVOT.U_fil"]),left=np.nan,right=np.nan)
uvot_on_chroma = np.interp(np.asarray(chroma_wv),np.asarray(ref_wv["Swift.UVOT.U_fil"]),np.asarray(ref_trans["Swift.UVOT.U_fil"]),left=np.nan,right=np.nan)

knight_offset = uvot_on_knight - knight_trans
chroma_offset = uvot_on_chroma - chroma_trans

knight_ref_avg, knight_ref_std = e.avg_list(refs["knight"]["30s"], darks["30s"], 120)
chroma_ref_avg, chroma_ref_std = e.avg_list(refs["chroma"]["30s"], darks["30s"], 120)

knight_filter_avg, knight_filter_std = e.avg_list(filters["knight"]["30s"], darks["30s"], 40)
chroma_filter_avg, chroma_filter_std = e.avg_list(filters["chroma"]["30s"], darks["30s"], 40)

# Remove non-finite Knight measurements
knight_mask = (
    np.isfinite(knight_wv.value)
    & np.isfinite(knight_trans)
    & np.isfinite(knight_trans_std)
    & np.isfinite(knight_offset)
)

knight_wv_clean = knight_wv[knight_mask]
knight_trans_clean = knight_trans[knight_mask]
knight_trans_std_clean = knight_trans_std[knight_mask]
knight_offset_clean = knight_offset[knight_mask]

chroma_mask = (
    np.isfinite(chroma_wv.value)
    & np.isfinite(chroma_trans)
    & np.isfinite(chroma_trans_std)
    & np.isfinite(chroma_offset)
)

chroma_wv_clean = chroma_wv[chroma_mask]
chroma_trans_clean = chroma_trans[chroma_mask]
chroma_trans_std_clean = chroma_trans_std[chroma_mask]
chroma_offset_clean = chroma_offset[chroma_mask]

uvot_on_knight = np.interp(knight_wv_clean.to_value(u.nm), uvot_wv, uvot_trans, left=np.nan, right=np.nan)
uvot_on_chroma = np.interp(chroma_wv_clean.to_value(u.nm), uvot_wv, uvot_trans, left=np.nan, right=np.nan)

knight_offset_clean = uvot_on_knight - knight_trans_clean
chroma_offset_clean = uvot_on_chroma - chroma_trans_clean

telescope_trans_BUV = e.telescope_transmission(
    wavelengths=wv,
    ccd_wv=u.Quantity(data.ccd.wv["BUV"], u.nm),
    ccd_qe=data.ccd.qe["SOPHIA"]["BUV"],
    primary_wv=u.Quantity(data.mirror.wv["NIST"], u.nm),
    primary_reflectivity=data.mirror.trans["NIST"],
    secondary_wv=u.Quantity(data.mirror.wv["NIST"], u.nm),
    secondary_reflectivity=data.mirror.trans["NIST"],
)
# Effective area of Super-LOTIS vs Swift/UVOT

# Knight
eff_knight_BUV, eff_knight_BUV_std, knight_BUV_on_grid = e.effective_area(
    wv, knight_wv_clean, knight_trans_clean, telescope_trans_BUV,
    primary_diameter=60*u.cm, secondary_diameter=24*u.cm,
    filter_trans_std=knight_trans_std_clean
)

# Chroma
eff_chroma_BUV, eff_chroma_BUV_std, chroma_BUV_on_grid = e.effective_area(
    wv, chroma_wv_clean, chroma_trans_clean, telescope_trans_BUV,
    primary_diameter=60*u.cm, secondary_diameter=24*u.cm,
    filter_trans_std=chroma_trans_std_clean
)
chroma_wv_clean

eff_knight_BUV_g2_kpno, eff_knight_BUV_std_g2_kpno, atmo_knight_g2_kpno = e.ground_effective_area(
    wv, eff_knight_BUV, u.Quantity(kpno_wv, u.nm), kpno_trans,
    a_eff_std=eff_knight_BUV_std
)
eff_knight_BUV_g2_apo, eff_knight_BUV_std_g2_apo, atmo_knight_g2_apo = e.ground_effective_area(
    wv, eff_knight_BUV, u.Quantity(apo_wv, u.nm), apo_trans,
    a_eff_std=eff_knight_BUV_std
)

eff_knight_BUV_g2_lapalma, eff_knight_BUV_std_g2_lapalma, atmo_knight_g2_lapalma = e.ground_effective_area(
    wv, eff_knight_BUV, u.Quantity(lapalma_wv, u.nm), lapalma_trans,
    a_eff_std=eff_knight_BUV_std
)

eff_knight_BUV_g2_mtham, eff_knight_BUV_std_g2_mtham, atmo_knight_g2_mtham = e.ground_effective_area(
    wv, eff_knight_BUV, u.Quantity(mtham_wv, u.nm), mtham_trans,
    a_eff_std=eff_knight_BUV_std
)

eff_knight_BUV_g2_mko, eff_knight_BUV_std_g2_mko, atmo_knight_g2_mko = e.ground_effective_area(
    wv, eff_knight_BUV, u.Quantity(mko_wv, u.nm), mko_trans,
    a_eff_std=eff_knight_BUV_std
)

eff_chroma_BUV_g2_kpno, eff_chroma_BUV_std_g2_kpno, atmo_chroma_g2_kpno = e.ground_effective_area(
    wv, eff_chroma_BUV, u.Quantity(kpno_wv, u.nm), kpno_trans,
    a_eff_std=eff_chroma_BUV_std
)

eff_chroma_BUV_g2_apo, eff_chroma_BUV_std_g2_apo, atmo_chroma_g2_apo = e.ground_effective_area(
    wv, eff_chroma_BUV, u.Quantity(apo_wv, u.nm), apo_trans,
    a_eff_std=eff_chroma_BUV_std
)

eff_chroma_BUV_g2_lapalma, eff_chroma_BUV_std_g2_lapalma, atmo_chroma_g2_lapalma = e.ground_effective_area(
    wv, eff_chroma_BUV, u.Quantity(lapalma_wv, u.nm), lapalma_trans,
    a_eff_std=eff_chroma_BUV_std
)

eff_chroma_BUV_g2_mtham, eff_chroma_BUV_std_g2_mtham, atmo_chroma_g2_mtham = e.ground_effective_area(
    wv, eff_chroma_BUV, u.Quantity(mtham_wv, u.nm), mtham_trans,
    a_eff_std=eff_chroma_BUV_std
)

eff_chroma_BUV_g2_mko, eff_chroma_BUV_std_g2_mko, atmo_chroma_g2_mko = e.ground_effective_area(
    wv, eff_chroma_BUV, u.Quantity(mko_wv, u.nm), mko_trans,
    a_eff_std=eff_chroma_BUV_std
)

# Swift/UVOT effective area
uvot_u = SvoFps.get_transmission_data("Swift/UVOT.U")
uvot_eff_wv = u.Quantity(uvot_u["Wavelength"]).to_value(u.nm)
uvot_eff_area = np.asarray(uvot_u["Transmission"], dtype=float)

sort_idx = np.argsort(uvot_eff_wv)
uvot_eff_wv, uvot_eff_area = uvot_eff_wv[sort_idx], uvot_eff_area[sort_idx]

# Super-LOTIS instrument + Swift/UVOT U filter
eff_uvotfilter_BUV, eff_uvotfilter_BUV_std, uvot_BUV_on_grid = e.effective_area(
    wv, u.Quantity(uvot_wv, u.nm), uvot_trans, telescope_trans_BUV,
    primary_diameter=60*u.cm, secondary_diameter=24*u.cm, filter_trans_std=None
)


eff_uvotfilter_BUV_g, eff_uvotfilter_BUV_std_g, kpno_on_grid = e.ground_effective_area(
    wv,
    eff_uvotfilter_BUV,
    u.Quantity(kpno_wv, u.nm),
    kpno_trans,
    a_eff_std=eff_uvotfilter_BUV_std
)

# ------------------------------------------------------------
# 1. Load the DESI sky spectra and metadata.
# ------------------------------------------------------------
filename = Path("data") / "sky_background" / "sky_spectra_vac_v1.fits"

with fitsio.FITS(str(filename)) as fits:
    # DESI FITS wavelengths are recorded in Angstrom: convert on input to nm.
    wavelength = np.asarray(fits["WAVELENGTH"].read(), dtype=float) / 10.0
    # FLUX is stored in units of 1e-17 erg s^-1 cm^-2 Angstrom^-1 arcsec^-2.
    # Keep the raw array to avoid copying a very large FITS table;
    # multiply by 1e-16 wherever per-nm physical units are required.
    flux = fits["FLUX"].read()
    metadata = fits["METADATA"].read()

# Native byte order for compatibility with pandas.
metadata_fixed = metadata.astype(metadata.dtype.newbyteorder("="))
metadata_df = pd.DataFrame(metadata_fixed)

# --- SN 1992A spectrum on the shared nm grid ---
sn1992a_key = "sn1992a-19920124.214-hst"
sn1992a_wv = u.Quantity(data.sn1a_lightcurves.wv[sn1992a_key]).to(u.nm)
sn1992a_flux = u.Quantity(data.sn1a_lightcurves.flux[sn1992a_key]).to(flux_unit)

_sn1992a_flux_values = sn1992a_flux.to_value(flux_unit)
_sn1992a_valid = (
    np.isfinite(sn1992a_wv.to_value(u.nm))
    & np.isfinite(_sn1992a_flux_values)
    & (_sn1992a_flux_values > 0)
)
if np.count_nonzero(_sn1992a_valid) < 2:
    raise ValueError("SN1992A spectrum has fewer than two finite positive samples.")

_sn1992a_wv_valid = sn1992a_wv[_sn1992a_valid]
_sn1992a_flux_valid = _sn1992a_flux_values[_sn1992a_valid]
_sn1992a_order = np.argsort(_sn1992a_wv_valid.to_value(u.nm))
sn1992a_wv_sorted = _sn1992a_wv_valid[_sn1992a_order]
sn1992a_flux_sorted = _sn1992a_flux_valid[_sn1992a_order]
sn1992a_flux_on_grid = (
    np.interp(
        wv.to_value(u.nm),
        sn1992a_wv_sorted.to_value(u.nm),
        sn1992a_flux_sorted,
        left=0.0,
        right=0.0,
    )
    * flux_unit
)

# ============================================================================
# Requested comparison calculations (no photometric zeropoint)
# ============================================================================
# Effective areas for the measured B, V, and R filters (not Swift/UVOT curves).
eff_b_BUV, eff_b_BUV_std, b_BUV_on_grid = e.effective_area(
    wv, u.Quantity(b_wv_clean, u.nm), b_trans_clean, telescope_trans_BUV,
    primary_diameter=60*u.cm, secondary_diameter=24*u.cm,
    filter_trans_std=b_std_clean,
)
eff_v_BUV, eff_v_BUV_std, v_BUV_on_grid = e.effective_area(
    wv, u.Quantity(v_wv_clean, u.nm), v_trans_clean, telescope_trans_BUV,
    primary_diameter=60*u.cm, secondary_diameter=24*u.cm,
    filter_trans_std=v_std_clean,
)
eff_r_BUV, eff_r_BUV_std, r_BUV_on_grid = e.effective_area(
    wv, u.Quantity(r_wv_clean, u.nm), r_trans_clean, telescope_trans_BUV,
    primary_diameter=60*u.cm, secondary_diameter=24*u.cm,
    filter_trans_std=r_std_clean,
)
eff_b_BUV_g2_kpno, eff_b_BUV_std_g2_kpno, atmo_b_g2_kpno = e.ground_effective_area(
    wv, eff_b_BUV, u.Quantity(kpno_wv, u.nm), kpno_trans, a_eff_std=eff_b_BUV_std)
eff_v_BUV_g2_kpno, eff_v_BUV_std_g2_kpno, atmo_v_g2_kpno = e.ground_effective_area(
    wv, eff_v_BUV, u.Quantity(kpno_wv, u.nm), kpno_trans, a_eff_std=eff_v_BUV_std)
eff_r_BUV_g2_kpno, eff_r_BUV_std_g2_kpno, atmo_r_g2_kpno = e.ground_effective_area(
    wv, eff_r_BUV, u.Quantity(kpno_wv, u.nm), kpno_trans, a_eff_std=eff_r_BUV_std)

# Fold the SN1992A spectrum through every response. The UVOT-space curve is
# interpolated onto wv so all integrals have matching shapes.
uvot_eff_area_on_wv = (
    np.interp(wv.to_value(u.nm), uvot_eff_wv, uvot_eff_area, left=0.0, right=0.0)
    * u.cm**2
)
def _physical_effective_area(response):
    # Negative measured tails are retained in the raw response plots, but
    # cannot represent a negative photon detection probability. Clip only for
    # source-rate integrations.
    return np.maximum(u.Quantity(response).to_value(u.cm**2), 0.0) * u.cm**2

sn_response_curves = {
    "Chroma U": _physical_effective_area(eff_chroma_BUV_g2_kpno),
    "Knight U": _physical_effective_area(eff_knight_BUV_g2_kpno),
    "UVOT U + Super-LOTIS ground": _physical_effective_area(eff_uvotfilter_BUV_g),
    "Swift/UVOT U (space)": _physical_effective_area(uvot_eff_area_on_wv),
    "B": _physical_effective_area(eff_b_BUV_g2_kpno),
    "V": _physical_effective_area(eff_v_BUV_g2_kpno),
    "R": _physical_effective_area(eff_r_BUV_g2_kpno),
}
sn_count_rates = {}
for _name, _response in sn_response_curves.items():
    sn_count_rates[_name] = e.source_count_rate_from_effective_area(
        wv, sn1992a_flux_on_grid, _response).to_value(1/u.s)

# Propagate measured filter-transmission uncertainty into the folded
# source count rate. QE, mirror reflectivity, and any response without a
# supplied uncertainty are treated as fixed.
sn_response_std_curves = {
    "Chroma U": _physical_effective_area(eff_chroma_BUV_std_g2_kpno),
    "Knight U": _physical_effective_area(eff_knight_BUV_std_g2_kpno),
    "UVOT U + Super-LOTIS ground": None,
    "Swift/UVOT U (space)": None,
    "B": _physical_effective_area(eff_b_BUV_std_g2_kpno),
    "V": _physical_effective_area(eff_v_BUV_std_g2_kpno),
    "R": _physical_effective_area(eff_r_BUV_std_g2_kpno),
}
sn_count_rate_std = {}
for _name, _std_response in sn_response_std_curves.items():
    if _std_response is None:
        sn_count_rate_std[_name] = 0.0
    else:
        sn_count_rate_std[_name] = e.source_count_rate_from_effective_area(
            wv, sn1992a_flux_on_grid, _std_response).to_value(1/u.s)
count_rate_chroma = sn_count_rates["Chroma U"] / u.s
count_rate_knight = sn_count_rates["Knight U"] / u.s
count_rate_uvot_ground = sn_count_rates["UVOT U + Super-LOTIS ground"] / u.s
count_rate_uvot_space = sn_count_rates["Swift/UVOT U (space)"] / u.s

# Use an SN-shaped integrated flux normalization, not a photometric zeropoint.
sn_flux_unit = u.erg/(u.s*u.cm**2*u.nm)
sn_flux_integral = (np.trapezoid(
    sn1992a_flux_on_grid.to_value(sn_flux_unit), x=wv.to_value(u.nm)
) * sn_flux_unit * u.nm).to(u.erg/(u.s*u.cm**2))
sn_flux_integral_value = sn_flux_integral.to_value(u.erg/(u.s*u.cm**2))

# Super-LOTIS geometry and a Gaussian PSF aperture correction.
# Reuse pixel_scale=0.5 arcsec/pixel defined in the existing setup cell.
pixel_area = (pixel_scale*u.arcsec)**2
seeing_fwhm = 2.0
aperture_radius_default = seeing_fwhm
n_pix_default = np.pi*(aperture_radius_default/pixel_scale)**2
def encircled_fraction_gaussian(aperture_radius_arcsec, seeing_fwhm_arcsec=seeing_fwhm):
    _r = np.asarray(aperture_radius_arcsec, dtype=float)
    return 1.0 - np.exp(-4.0*np.log(2.0)*(_r/seeing_fwhm_arcsec)**2)
aperture_fraction_default = float(encircled_fraction_gaussian(aperture_radius_default))

# DESI native FLUX is 10^-17 erg s^-1 cm^-2 Angstrom^-1 arcsec^-2.
# Conversion to per nm is a factor of 10: 1e-16 in physical flux units.
#
# IMPORTANT: Do not convert/sort the entire DESI FLUX matrix to float64.
# That would make another ~545 MiB array for (7781, 9176) observations.
# Keep the original FITS flux array, extract only the wavelengths that
# overlap each filter, and process small groups of observations.
desi_sky_wv = np.asarray(wavelength, dtype=np.float64)  # already nm
# Sorting the 1-D wavelength grid is cheap; sorting the 2-D flux is not.
desi_sky_order = np.argsort(desi_sky_wv)
desi_sky_wv = desi_sky_wv[desi_sky_order]
pixel_area_value = pixel_area.to_value(u.arcsec**2)

DESI_BATCH_ROWS = 128  # lower to 32 or 64 if memory is especially limited


def desi_sky_rates_for_effective_area(effective_area_curve):
    """Calculate DESI sky electrons/s/pixel without a full flux-matrix copy.

    Uses the same trapezoidal photon-counting integral as the original
    implementation. NaN-containing spectra in the filter's wavelength
    overlap remain NaN (they are excluded from the subsequent statistics).
    """
    _response_wv = wv.to_value(u.nm)
    _response_area = u.Quantity(effective_area_curve).to_value(u.cm**2)
    _order = np.argsort(_response_wv)
    _response_wv = _response_wv[_order]
    _response_area = np.nan_to_num(
        _response_area[_order], nan=0.0, posinf=0.0, neginf=0.0
    )
    _response_area = np.maximum(_response_area, 0.0)

    _lo = max(desi_sky_wv[0], _response_wv[0])
    _hi = min(desi_sky_wv[-1], _response_wv[-1])
    if _lo >= _hi:
        raise ValueError('DESI spectrum and effective area do not overlap.')

    _mask = (desi_sky_wv >= _lo) & (desi_sky_wv <= _hi)
    _wv = desi_sky_wv[_mask]
    if len(_wv) < 2:
        raise ValueError('Fewer than two DESI wavelengths overlap the response.')
    # Positions in the UNSORTED FLUX array corresponding to sorted _wv.
    _flux_columns = desi_sky_order[_mask]

    _area = np.interp(_wv, _response_wv, _response_area)
    _photon_energy = (h * c / (_wv * u.nm)).to_value(u.erg)

    # Precompute weights for trapezoidal integration. For each spectrum,
    # sum(FLUX_raw * weights) is identical to trapezoid(FLUX_raw * area /
    # photon_energy, x=wavelength_nm), including the A -> nm conversion.
    _steps = np.diff(_wv)
    _trapezoid_weights = np.empty_like(_wv)
    _trapezoid_weights[0] = 0.5 * _steps[0]
    _trapezoid_weights[-1] = 0.5 * _steps[-1]
    _trapezoid_weights[1:-1] = 0.5 * (_steps[:-1] + _steps[1:])
    _kernel = (
        1e-16 * pixel_area_value * _area / _photon_energy
        * _trapezoid_weights
    )

    _n_obs = flux.shape[0]
    if len(metadata_df) != _n_obs:
        raise ValueError('DESI FLUX rows and METADATA rows do not match.')
    _rates = np.full(_n_obs, np.nan, dtype=np.float64)
    for _start in range(0, _n_obs, DESI_BATCH_ROWS):
        _stop = min(_start + DESI_BATCH_ROWS, _n_obs)
        # Only this small batch (and only relevant wavelength columns) is
        # copied; the full 2-D matrix is never duplicated in float64.
        _block = np.asarray(flux[_start:_stop, :])[:, _flux_columns]
        _valid = np.all(np.isfinite(_block), axis=1)
        if np.any(_valid):
            _batch_rates = np.full(_stop - _start, np.nan)
            _batch_rates[_valid] = (
                np.asarray(_block[_valid], dtype=np.float64) @ _kernel
            )
            _rates[_start:_stop] = _batch_rates
    return _rates, _lo, _hi


# DESI gives the ground sky. It is not used as a space-UVOT background.
sky_response_curves = {
    "Chroma U": eff_chroma_BUV_g2_kpno,
    "Knight U": eff_knight_BUV_g2_kpno,
    "UVOT U + Super-LOTIS ground": eff_uvotfilter_BUV_g,
    "B": eff_b_BUV_g2_kpno, "V": eff_v_BUV_g2_kpno, "R": eff_r_BUV_g2_kpno,
}
sky_rates_by_filter, sky_rate_mean_by_filter, sky_rate_std_by_filter = {}, {}, {}
desi_overlap_by_filter = {}
for _name, _response in sky_response_curves.items():
    _rates, _lo, _hi = desi_sky_rates_for_effective_area(_response)
    sky_rates_by_filter[_name] = _rates
    sky_rate_mean_by_filter[_name] = float(np.nanmean(_rates))
    sky_rate_std_by_filter[_name] = float(np.nanstd(_rates, ddof=1))
    desi_overlap_by_filter[_name] = (_lo, _hi)
    _safe = _name.replace(" ", "_").replace("+", "plus").replace("/", "_")
    metadata_df[f"DESI_sky_rate_{_safe}"] = _rates

noise_model = {
    "Chroma U": dict(sky=sky_rate_mean_by_filter["Chroma U"], dark=0.0001, read=3.5, n_reads=1),
    "Knight U": dict(sky=sky_rate_mean_by_filter["Knight U"], dark=0.0001, read=3.5, n_reads=1),
    "UVOT U + Super-LOTIS ground": dict(sky=sky_rate_mean_by_filter["UVOT U + Super-LOTIS ground"], dark=0.0001, read=3.5, n_reads=1),
    "Swift/UVOT U (space)": dict(sky=UVOT_U_BACKGROUND_CPS_PIXEL["median"], dark=0.0, read=0.0, n_reads=1),
    "B": dict(sky=sky_rate_mean_by_filter["B"], dark=0.0001, read=3.5, n_reads=1),
    "V": dict(sky=sky_rate_mean_by_filter["V"], dark=0.0001, read=3.5, n_reads=1),
    "R": dict(sky=sky_rate_mean_by_filter["R"], dark=0.0001, read=3.5, n_reads=1),
}
exptimes_plot = np.geomspace(10.0, 3600.0, 120)*u.s
aperture_radii_plot = np.linspace(0.25, 5.0, 120)*u.arcsec
exptime_for_aperture = 300.0*u.s

def sensitivity_for_exposure_time(filter_name, exptimes=exptimes_plot):
    _m=noise_model[filter_name]; _rate=sn_count_rates[filter_name]
    _fraction=(float(uvot_u_aperture_fraction(aperture_radius_default))
               if filter_name=="Swift/UVOT U (space)" else aperture_fraction_default)
    _t=u.Quantity(exptimes).to_value(u.s)
    _lim=np.array([e.limiting_count_rate(
        exptime=float(_time), n_pix=n_pix_default, sky_rate_per_pix=_m["sky"],
        dark_current=_m["dark"], read_noise=_m["read"], n_reads=_m["n_reads"], snr_threshold=5.0
    ).to_value(1/u.s) for _time in _t])
    _sky_std=sky_rate_std_by_filter.get(filter_name, 0.0)
    if filter_name == "Swift/UVOT U (space)":
        # Breeveld et al. (2010): measured 10th and 90th percentile U backgrounds.
        _sky_low = UVOT_U_BACKGROUND_CPS_PIXEL["low"]
        _sky_high = UVOT_U_BACKGROUND_CPS_PIXEL["high"]
    else:
        _sky_low=max(0.0, _m["sky"]-_sky_std)
        _sky_high=_m["sky"]+_sky_std
    _lim_low=np.array([e.limiting_count_rate(
        exptime=float(_time), n_pix=n_pix_default, sky_rate_per_pix=_sky_low,
        dark_current=_m["dark"], read_noise=_m["read"], n_reads=_m["n_reads"], snr_threshold=5.0
    ).to_value(1/u.s) for _time in _t])
    _lim_high=np.array([e.limiting_count_rate(
        exptime=float(_time), n_pix=n_pix_default, sky_rate_per_pix=_sky_high,
        dark_current=_m["dark"], read_noise=_m["read"], n_reads=_m["n_reads"], snr_threshold=5.0
    ).to_value(1/u.s) for _time in _t])
    return dict(exptime_s=_t, limiting_rate=_lim, limiting_counts=_lim*_t,
                limiting_rate_low=_lim_low, limiting_rate_high=_lim_high,
                flux_norm=(_lim/(_fraction*_rate))*sn_flux_integral_value)

def sensitivity_for_aperture(filter_name, aperture_radii=aperture_radii_plot):
    _m=noise_model[filter_name]; _rate=sn_count_rates[filter_name]
    _r=u.Quantity(aperture_radii).to_value(u.arcsec)
    _space=filter_name=="Swift/UVOT U (space)"
    _frac=uvot_u_aperture_fraction(_r) if _space else encircled_fraction_gaussian(_r)
    _npix=(np.pi*(_r/UVOT_U_PIXEL_SCALE_ARCSEC)**2 if _space
           else np.pi*(_r/pixel_scale)**2)
    _t=exptime_for_aperture.to_value(u.s)
    _lim=np.array([e.limiting_count_rate(
        exptime=_t, n_pix=float(_n), sky_rate_per_pix=_m["sky"],
        dark_current=_m["dark"], read_noise=_m["read"], n_reads=_m["n_reads"], snr_threshold=5.0
    ).to_value(1/u.s) for _n in _npix])
    _sky_std=sky_rate_std_by_filter.get(filter_name, 0.0)
    if filter_name == "Swift/UVOT U (space)":
        # Breeveld et al. (2010): measured 10th and 90th percentile U backgrounds.
        _sky_low = UVOT_U_BACKGROUND_CPS_PIXEL["low"]
        _sky_high = UVOT_U_BACKGROUND_CPS_PIXEL["high"]
    else:
        _sky_low=max(0.0, _m["sky"]-_sky_std)
        _sky_high=_m["sky"]+_sky_std
    _lim_low=np.array([e.limiting_count_rate(
        exptime=_t, n_pix=float(_n), sky_rate_per_pix=_sky_low,
        dark_current=_m["dark"], read_noise=_m["read"], n_reads=_m["n_reads"], snr_threshold=5.0
    ).to_value(1/u.s) for _n in _npix])
    _lim_high=np.array([e.limiting_count_rate(
        exptime=_t, n_pix=float(_n), sky_rate_per_pix=_sky_high,
        dark_current=_m["dark"], read_noise=_m["read"], n_reads=_m["n_reads"], snr_threshold=5.0
    ).to_value(1/u.s) for _n in _npix])
    return dict(aperture_arcsec=_r, n_pix=_npix, aperture_fraction=_frac,
                limiting_rate=_lim, limiting_counts=_lim*_t,
                limiting_rate_low=_lim_low, limiting_rate_high=_lim_high,
                flux_norm=(_lim/(_frac*_rate))*sn_flux_integral_value)

u_filter_names=["Chroma U","Knight U","UVOT U + Super-LOTIS ground","Swift/UVOT U (space)"]
u_filter_names_no_uvot_ground=["Chroma U","Knight U","Swift/UVOT U (space)"]
optical_filter_names=["B","V","R"]
sensitivity_exptime={_n:sensitivity_for_exposure_time(_n) for _n in u_filter_names+optical_filter_names}
sensitivity_aperture={_n:sensitivity_for_aperture(_n) for _n in u_filter_names+optical_filter_names}

# Convert the limiting count rates into spectral flux density.
# For a fixed SN1992A SED, the limiting source is a scalar multiple of
# that spectrum. F_lambda is therefore evaluated at an explicitly stated
# reference wavelength rather than obtained from a photometric zeropoint.
flux_density_unit = u.erg / (u.s * u.cm**2 * u.nm)

def sn1992a_flux_density_at(wavelength):
    """Return SN1992A F_lambda at one reference wavelength."""
    wavelength = u.Quantity(wavelength)
    value = np.interp(
        wavelength.to_value(u.nm),
        wv.to_value(u.nm),
        sn1992a_flux_on_grid.to_value(flux_density_unit),
    )
    return value * flux_density_unit

def sn1992a_bandpass_flux_density(filter_name):
    """Return a positive photon-weighted SN1992A F_lambda for a band."""
    _response = np.maximum(
        u.Quantity(sn_response_curves[filter_name]).to_value(u.cm**2),
        0.0,
    )
    _wavelength = wv.to_value(u.nm)
    _flux = np.maximum(
        sn1992a_flux_on_grid.to_value(flux_density_unit),
        0.0,
    )
    # The extra wavelength factor follows the photon-counting integrand.
    _weight = _response * _wavelength
    _good = np.isfinite(_weight) & np.isfinite(_flux) & (_weight > 0)
    if np.count_nonzero(_good) < 2:
        raise ValueError(f"No positive response for {filter_name}.")
    _denominator = np.trapezoid(_weight[_good], x=_wavelength[_good])
    if _denominator <= 0:
        raise ValueError(f"No usable response for {filter_name}.")
    _numerator = np.trapezoid(
        _flux[_good] * _weight[_good],
        x=_wavelength[_good],
    )
    return (_numerator / _denominator) * flux_density_unit

def limiting_flux_density_from_curve(
    sensitivity_curve,
    filter_name,
    aperture_fraction,
    reference_wavelength=None,
):
    """Convert a limiting count-rate curve to limiting F_lambda."""
    scale_factor = sensitivity_curve["limiting_rate"] / (
        aperture_fraction * sn_count_rates[filter_name]
    )
    if reference_wavelength is None:
        reference_flux_density = sn1992a_bandpass_flux_density(filter_name)
    else:
        reference_flux_density = sn1992a_flux_density_at(reference_wavelength)
        if (
            not np.isfinite(reference_flux_density.value)
            or reference_flux_density.value <= 0
        ):
            reference_flux_density = sn1992a_bandpass_flux_density(filter_name)
    return scale_factor * reference_flux_density.to_value(flux_density_unit)

def limiting_flux_density_bounds(
    sensitivity_curve,
    filter_name,
    aperture_fraction,
    reference_wavelength=None,
):
    """Return lower/upper 1-sigma flux-density limits."""
    if reference_wavelength is None:
        _reference_flux_density = sn1992a_bandpass_flux_density(filter_name)
    else:
        _reference_flux_density = sn1992a_flux_density_at(reference_wavelength)
        if (
            not np.isfinite(_reference_flux_density.value)
            or _reference_flux_density.value <= 0
        ):
            _reference_flux_density = sn1992a_bandpass_flux_density(filter_name)
    _ref_flux = _reference_flux_density.to_value(flux_density_unit)
    _rate = sn_count_rates[filter_name]
    _rate_std = sn_count_rate_std.get(filter_name, 0.0)
    _rate_low = max(_rate-_rate_std, np.finfo(float).tiny)
    _rate_high = _rate+_rate_std
    _fraction = np.asarray(aperture_fraction, dtype=float)
    _lim_low = np.asarray(
        sensitivity_curve.get("limiting_rate_low", sensitivity_curve["limiting_rate"]),
        dtype=float,
    )
    _lim_high = np.asarray(
        sensitivity_curve.get("limiting_rate_high", sensitivity_curve["limiting_rate"]),
        dtype=float,
    )
    # Low flux limit combines low sky noise with high throughput; the
    # upper limit combines high sky noise with low throughput.
    _low = _lim_low* _ref_flux / (_fraction*_rate_high)
    _high = _lim_high* _ref_flux / (_fraction*_rate_low)
    return _low, _high

# A common U-band reference wavelength makes the U curves directly comparable.
u_reference_wavelength = 350 * u.nm

u_flux_density_exptime = {}
u_flux_density_aperture = {}
for _name in u_filter_names:
    _exptime_fraction = (
        float(uvot_u_aperture_fraction(aperture_radius_default))
        if _name == "Swift/UVOT U (space)" else aperture_fraction_default
    )
    u_flux_density_exptime[_name] = limiting_flux_density_from_curve(
        sensitivity_exptime[_name],
        _name,
        _exptime_fraction,
        u_reference_wavelength,
    )
    u_flux_density_aperture[_name] = limiting_flux_density_from_curve(
        sensitivity_aperture[_name],
        _name,
        sensitivity_aperture[_name]["aperture_fraction"],
        u_reference_wavelength,
    )

u_flux_density_exptime_low = {}
u_flux_density_exptime_high = {}
u_flux_density_aperture_low = {}
u_flux_density_aperture_high = {}
for _name in u_filter_names:
    _exptime_fraction = (
        float(uvot_u_aperture_fraction(aperture_radius_default))
        if _name == "Swift/UVOT U (space)" else aperture_fraction_default
    )
    u_flux_density_exptime_low[_name], u_flux_density_exptime_high[_name] = limiting_flux_density_bounds(
        sensitivity_exptime[_name], _name, _exptime_fraction, u_reference_wavelength
    )
    (u_flux_density_aperture_low[_name], u_flux_density_aperture_high[_name]) = limiting_flux_density_bounds(
        sensitivity_aperture[_name], _name, sensitivity_aperture[_name]["aperture_fraction"],
        u_reference_wavelength
    )

# For B/V/R, use conventional filter reference wavelengths and state them in
# the plot title. Each curve is still based on the same SN1992A SED.
optical_reference_wavelengths = {
    "B": 440 * u.nm,
    "V": 550 * u.nm,
    "R": 650 * u.nm,
}
optical_flux_density_exptime = {}
optical_flux_density_aperture = {}
for _name in optical_filter_names:
    # Use a positive photon-weighted bandpass F_lambda for B/V/R.
    optical_flux_density_exptime[_name] = limiting_flux_density_from_curve(
        sensitivity_exptime[_name],
        _name,
        aperture_fraction_default,
        None,
    )
    optical_flux_density_aperture[_name] = limiting_flux_density_from_curve(
        sensitivity_aperture[_name],
        _name,
        sensitivity_aperture[_name]["aperture_fraction"],
        None,
    )

optical_flux_density_exptime_low = {}
optical_flux_density_exptime_high = {}
optical_flux_density_aperture_low = {}
optical_flux_density_aperture_high = {}
for _name in optical_filter_names:
    optical_flux_density_exptime_low[_name], optical_flux_density_exptime_high[_name] = limiting_flux_density_bounds(
        sensitivity_exptime[_name], _name, aperture_fraction_default, None
    )
    (optical_flux_density_aperture_low[_name], optical_flux_density_aperture_high[_name]) = limiting_flux_density_bounds(
        sensitivity_aperture[_name], _name, sensitivity_aperture[_name]["aperture_fraction"], None
    )

# Relative five-sigma limiting magnitudes for the reference-figure style plot.
# The SN1992A-shaped reference source is assigned m_ref = 0.0. This is a
# count-rate-ratio magnitude, not a synthetic photometric zeropoint.
magnitude_exptimes = np.geomspace(0.1, 3600.0, 160) * u.s
sensitivity_magnitude_exptime = {
    _name: sensitivity_for_exposure_time(_name, magnitude_exptimes)
    for _name in u_filter_names
}
relative_limiting_magnitude_exptime = {}
for _name in u_filter_names:
    _fraction = (
        float(uvot_u_aperture_fraction(aperture_radius_default))
        if _name == "Swift/UVOT U (space)" else aperture_fraction_default
    )
    _reference_rate = _fraction * sn_count_rates[_name]
    relative_limiting_magnitude_exptime[_name] = e.magnitude_from_count_rate_ratio(
        reference_magnitude=0.0,
        reference_count_rate=_reference_rate,
        target_count_rate=sensitivity_magnitude_exptime[_name]["limiting_rate"],
    )

relative_limiting_magnitude_exptime_low = {}
relative_limiting_magnitude_exptime_high = {}
for _name in u_filter_names:
    _fraction = (
        float(uvot_u_aperture_fraction(aperture_radius_default))
        if _name == "Swift/UVOT U (space)" else aperture_fraction_default
    )
    _rate = sn_count_rates[_name]
    _rate_std = sn_count_rate_std.get(_name, 0.0)
    _reference_rate_low = _fraction*max(_rate-_rate_std, np.finfo(float).tiny)
    _reference_rate_high = _fraction*(_rate+_rate_std)
    _curve = sensitivity_magnitude_exptime[_name]
    # Larger limiting count rate means a brighter (smaller-magnitude)
    # limit, so the bounds reverse when converted to magnitudes.
    relative_limiting_magnitude_exptime_low[_name] = e.magnitude_from_count_rate_ratio(
        reference_magnitude=0.0, reference_count_rate=_reference_rate_low,
        target_count_rate=_curve["limiting_rate_high"]
    )
    relative_limiting_magnitude_exptime_high[_name] = e.magnitude_from_count_rate_ratio(
        reference_magnitude=0.0, reference_count_rate=_reference_rate_high,
        target_count_rate=_curve["limiting_rate_low"]
    )

# Relative magnitudes use only count-rate ratios; UVOT U space is m=0.
relative_magnitude_vs_aperture={"Swift/UVOT U (space)":np.zeros_like(aperture_radii_plot.to_value(u.arcsec))}
for _name in ["Chroma U","Knight U","UVOT U + Super-LOTIS ground"]:
    _target=sn_count_rates[_name]*sensitivity_aperture[_name]["aperture_fraction"]
    relative_magnitude_vs_aperture[_name]=e.magnitude_from_count_rate_ratio(
        reference_magnitude=0.0, reference_count_rate=sn_count_rates["Swift/UVOT U (space)"], target_count_rate=_target)
relative_magnitude_vs_aperture_low = {}
relative_magnitude_vs_aperture_high = {}
for _name in ["Chroma U","Knight U","UVOT U + Super-LOTIS ground"]:
    _rate = sn_count_rates[_name]
    _std = sn_count_rate_std.get(_name, 0.0)
    _fraction = sensitivity_aperture[_name]["aperture_fraction"]
    _target_low = max(_rate-_std, np.finfo(float).tiny)*_fraction
    _target_high = (_rate+_std)*_fraction
    relative_magnitude_vs_aperture_low[_name] = e.magnitude_from_count_rate_ratio(
        reference_magnitude=0.0, reference_count_rate=sn_count_rates["Swift/UVOT U (space)"],
        target_count_rate=_target_high
    )
    relative_magnitude_vs_aperture_high[_name] = e.magnitude_from_count_rate_ratio(
        reference_magnitude=0.0, reference_count_rate=sn_count_rates["Swift/UVOT U (space)"],
        target_count_rate=_target_low
    )

background_exptime=exptime_for_aperture
background_counts_vs_exptime={_n:sky_rate_mean_by_filter[_n]*n_pix_default*exptimes_plot.to_value(u.s) for _n in sky_response_curves}
background_counts_vs_aperture={_n:sky_rate_mean_by_filter[_n]*(np.pi*(aperture_radii_plot.to_value(u.arcsec)/pixel_scale)**2)*background_exptime.to_value(u.s) for _n in sky_response_curves}
background_counts_vs_exptime_low={_n:max(0.0,sky_rate_mean_by_filter[_n]-sky_rate_std_by_filter[_n])*n_pix_default*exptimes_plot.to_value(u.s) for _n in sky_response_curves}
background_counts_vs_exptime_high={_n:(sky_rate_mean_by_filter[_n]+sky_rate_std_by_filter[_n])*n_pix_default*exptimes_plot.to_value(u.s) for _n in sky_response_curves}
_aperture_npix=np.pi*(aperture_radii_plot.to_value(u.arcsec)/pixel_scale)**2
background_counts_vs_aperture_low={_n:max(0.0,sky_rate_mean_by_filter[_n]-sky_rate_std_by_filter[_n])*_aperture_npix*background_exptime.to_value(u.s) for _n in sky_response_curves}
background_counts_vs_aperture_high={_n:(sky_rate_mean_by_filter[_n]+sky_rate_std_by_filter[_n])*_aperture_npix*background_exptime.to_value(u.s) for _n in sky_response_curves}

print("\nSN1992A count rates (electrons/s):")
for _n,_rate in sn_count_rates.items(): print(f"  {_n}: {_rate:.6g} +/- {sn_count_rate_std.get(_n, 0.0):.6g}")
print("\nDESI mean sky rates (electrons/s/pixel):")
for _n in sky_response_curves: print(f"  {_n}: {sky_rate_mean_by_filter[_n]:.6g} +/- {sky_rate_std_by_filter[_n]:.6g}")
print(f"\nPixel scale: {pixel_scale:.6f} arcsec/pixel; default aperture n_pix={n_pix_default:.3f}; fraction={aperture_fraction_default:.4f}")

# Aperture-growth model for the additional STIS-style figure.
# The top panel is the expected SN1992A source count rate inside a
# circular aperture. The lower panel is the 1-sigma count-rate RMS
# implied by the same Poisson/read-noise model used for the S/N plots.
growth_exptime = exptime_for_aperture
growth_radius_pixels = np.linspace(0.25, 5.0 / pixel_scale, 180)  # cover empirical UVOT data through 5 arcsec
growth_radius_arcsec = growth_radius_pixels * pixel_scale
growth_filter_names = ["Chroma U", "Knight U"]
growth_count_rate_by_filter = {}
growth_rms_by_filter = {}
for _name in growth_filter_names:
    _model = noise_model[_name]
    _captured_rate = sn_count_rates[_name] * encircled_fraction_gaussian(growth_radius_arcsec)
    _response_std_rate = sn_count_rate_std.get(_name, 0.0) * encircled_fraction_gaussian(growth_radius_arcsec)
    _n_pix = np.pi * growth_radius_pixels**2
    _rms = []
    for _rate, _npix in zip(_captured_rate, _n_pix):
        _snr = e.signal_to_noise(
            _rate, growth_exptime, float(_npix), _model["sky"],
            dark_current=_model["dark"], read_noise=_model["read"],
            n_reads=_model["n_reads"],
        )
        _noise_rms = _rate / _snr if _snr > 0 else np.nan
        _response_rms = _response_std_rate[len(_rms)]
        _rms.append(np.hypot(_noise_rms, _response_rms))
    growth_count_rate_by_filter[_name] = _captured_rate
    growth_rms_by_filter[_name] = np.asarray(_rms, dtype=float)
growth_errorbar_indices = np.arange(4, len(growth_radius_pixels), 12)

# ============================================================================
# Parallel source replay: SN1992A, SN2011by, and SN2011fe
# ============================================================================
# The original SN1992A cells/figures remain unchanged.  This cell runs the
# same source cleaning, response folding, S/N limits, and aperture calculations
# for the two additional spectra.

source_key_candidates = {
    "sn1992a": ("sn1992a-19920124.214-hst",),
    "sn2011by": ("sn2011by-hst+lick", "sn2011by-hst+lick.flm"),
    "sn2011fe": ("sn2011fe-hst.flm", "sn2011fe-hst"),
}
source_display_names = {
    "sn1992a": "SN1992A",
    "sn2011by": "SN2011by",
    "sn2011fe": "SN2011fe",
}
source_names = list(source_key_candidates)


def _load_source_spectrum(_source):
    _last_error = None
    for _key in source_key_candidates[_source]:
        try:
            _wv_q = u.Quantity(data.sn1a_lightcurves.wv[_key])
            _flux_q = u.Quantity(data.sn1a_lightcurves.flux[_key])
            if _wv_q.unit == u.dimensionless_unscaled:
                _wv_q = _wv_q.value * u.nm
            if _flux_q.unit == u.dimensionless_unscaled:
                _flux_q = _flux_q.value * flux_unit
            else:
                _flux_q = _flux_q.to(flux_unit)
            return _key, _wv_q.to(u.nm), _flux_q
        except (KeyError, IndexError, AttributeError, TypeError, u.UnitConversionError) as _exc:
            _last_error = _exc
    raise KeyError(
        f"No spectrum found for {_source!r}; tried "
        f"{source_key_candidates[_source]!r}."
    ) from _last_error


def _source_on_model_grid(_source):
    _key, _source_wv, _source_flux = _load_source_spectrum(_source)
    _wv_value = _source_wv.to_value(u.nm)
    _flux_value = _source_flux.to_value(flux_unit)
    _valid = (
        np.isfinite(_wv_value)
        & np.isfinite(_flux_value)
        & (_flux_value > 0)
    )
    if np.count_nonzero(_valid) < 2:
        raise ValueError(f"{_source} has fewer than two finite positive samples.")
    _wv_value = _wv_value[_valid]
    _flux_value = _flux_value[_valid]
    _order = np.argsort(_wv_value)
    _wv_value = _wv_value[_order]
    _flux_value = _flux_value[_order]
    _wv_value, _unique = np.unique(_wv_value, return_index=True)
    _flux_value = _flux_value[_unique]
    _model_flux = np.interp(
        wv.to_value(u.nm), _wv_value, _flux_value, left=0.0, right=0.0
    )
    return _key, _model_flux * flux_unit


source_selected_keys = {}
source_flux_on_grid = {}
for _source in source_names:
    source_selected_keys[_source], source_flux_on_grid[_source] = (
        _source_on_model_grid(_source)
    )

# Reuse the effective-area and uncertainty dictionaries constructed for the
# SN1992A calculation.  No photometric zeropoint is introduced.
source_count_rates = {_s: {} for _s in source_names}
source_count_rate_std = {_s: {} for _s in source_names}
for _source in source_names:
    for _name, _response in sn_response_curves.items():
        source_count_rates[_source][_name] = (
            e.source_count_rate_from_effective_area(
                wv, source_flux_on_grid[_source], _response
            ).to_value(1 / u.s)
        )
        _std_response = sn_response_std_curves.get(_name)
        source_count_rate_std[_source][_name] = 0.0 if _std_response is None else (
            e.source_count_rate_from_effective_area(
                wv, source_flux_on_grid[_source], _std_response
            ).to_value(1 / u.s)
        )

print("\nSelected SN spectral keys:")
for _source in source_names:
    print(f"  {source_display_names[_source]}: {source_selected_keys[_source]}")
print("\nSource count rates (electrons/s):")
for _source in source_names:
    print(f"{source_display_names[_source]}:")
    for _name in sn_response_curves:
        print(
            f"  {_name}: {source_count_rates[_source][_name]:.6g} "
            f"+/- {source_count_rate_std[_source][_name]:.6g}"
        )


# Check for missing source/filter signal before constructing sensitivity plots.
# In the current run, SN1992A's V-band source rate is zero even though the
# propagated FILTER uncertainty produces a positive +/- value.  That is NOT
# a V-band detection, and it cannot yield a physical 5-sigma flux limit.
# This report identifies whether the source SED, effective area, or their
# wavelength overlap needs attention.  No flux is extrapolated into gaps.
unsupported_source_filters = []
for _source in source_names:
    for _name in sn_response_curves:
        _source_rate = source_count_rates[_source][_name]
        if np.isfinite(_source_rate) and _source_rate > 0:
            continue
        unsupported_source_filters.append((_source, _name))
        _wave = wv.to_value(u.nm)
        _sed = source_flux_on_grid[_source].to_value(flux_unit)
        _area = u.Quantity(sn_response_curves[_name]).to_value(u.cm**2)
        _sed_ok = np.isfinite(_sed) & (_sed > 0)
        _area_ok = np.isfinite(_area) & (_area > 0)
        _both = _sed_ok & _area_ok

        def _support_range(_mask):
            return (
                f"{np.min(_wave[_mask]):.1f}–{np.max(_wave[_mask]):.1f} nm"
                if np.any(_mask) else "none"
            )

        print(
            f"WARNING: {source_display_names[_source]} / {_name}: "
            f"rate={_source_rate:.6g} electrons/s. "
            "The 5-sigma flux-limit arrays for this pair will be NaN."
        )
        print(
            f"  Positive SED wavelengths: {_support_range(_sed_ok)}; "
            f"positive response wavelengths: {_support_range(_area_ok)}; "
            f"shared positive samples: {np.count_nonzero(_both)} "
            f"({_support_range(_both)})."
        )



def _source_bandpass_flux(_source, _filter_name):
    _area = np.maximum(
        u.Quantity(sn_response_curves[_filter_name]).to_value(u.cm**2), 0.0
    )
    _flux = np.maximum(
        source_flux_on_grid[_source].to_value(flux_density_unit), 0.0
    )
    _wave = wv.to_value(u.nm)
    _weight = _area * _wave
    _good = np.isfinite(_weight) & np.isfinite(_flux) & (_weight > 0)
    if np.count_nonzero(_good) < 2:
        raise ValueError(f"No positive {_filter_name}/{_source} overlap.")
    _den = np.trapezoid(_weight[_good], x=_wave[_good])
    _num = np.trapezoid(_flux[_good] * _weight[_good], x=_wave[_good])
    if _den <= 0 or _num <= 0:
        raise ValueError(f"Non-positive bandpass flux for {_filter_name}/{_source}.")
    return (_num / _den) * flux_density_unit


def _source_reference_flux(_source, _filter_name, _reference_wavelength=None):
    if _reference_wavelength is None:
        return _source_bandpass_flux(_source, _filter_name)
    _value = np.interp(
        u.Quantity(_reference_wavelength).to_value(u.nm),
        wv.to_value(u.nm),
        source_flux_on_grid[_source].to_value(flux_density_unit),
        left=0.0, right=0.0,
    )
    return (
        _value * flux_density_unit
        if np.isfinite(_value) and _value > 0
        else _source_bandpass_flux(_source, _filter_name)
    )


def _source_flux_limit(_source, _curve, _filter_name, _fraction, _reference_wavelength=None):
    """5-sigma flux density, or NaN if this SN has no usable band rate.

    Never attempt a bandpass flux estimate for a source/filter with zero
    detected signal. Otherwise, _source_bandpass_flux would raise before
    the zero-rate guard could run (the SN1992A/V problem).
    """
    _rate = source_count_rates[_source][_filter_name]
    _fraction = np.asarray(_fraction, dtype=float)
    _limit = np.asarray(_curve["limiting_rate"], dtype=float)
    if not np.isfinite(_rate) or _rate <= 0:
        return np.full(np.broadcast_shapes(_fraction.shape, _limit.shape), np.nan)

    _reference = _source_reference_flux(
        _source, _filter_name, _reference_wavelength
    ).to_value(flux_density_unit)
    return _limit * _reference / (_fraction * _rate)


def _source_flux_limit_bounds(
    _source, _curve, _filter_name, _fraction, _reference_wavelength=None
):
    """Lower/upper flux limits; both are NaN for an unsupported band."""
    _rate = source_count_rates[_source][_filter_name]
    _std = source_count_rate_std[_source].get(_filter_name, 0.0)
    _fraction = np.asarray(_fraction, dtype=float)
    _low_limit = np.asarray(
        _curve.get("limiting_rate_low", _curve["limiting_rate"]), dtype=float
    )
    _high_limit = np.asarray(
        _curve.get("limiting_rate_high", _curve["limiting_rate"]), dtype=float
    )
    if not np.isfinite(_rate) or _rate <= 0:
        _nan = np.full(np.broadcast_shapes(
            _fraction.shape, _low_limit.shape, _high_limit.shape
        ), np.nan)
        return _nan.copy(), _nan.copy()

    _reference = _source_reference_flux(
        _source, _filter_name, _reference_wavelength
    ).to_value(flux_density_unit)
    # Uncertainty cannot turn a zero detection into a valid flux limit.
    _low_rate = max(_rate - _std, np.finfo(float).tiny)
    _high_rate = max(_rate + _std, np.finfo(float).tiny)
    return (
        _low_limit * _reference / (_fraction * _high_rate),
        _high_limit * _reference / (_fraction * _low_rate),
    )


# Limiting-flux arrays for each source, filter, exposure-time/aperture curve.
source_u_flux_exptime = {_s: {} for _s in source_names}
source_u_flux_exptime_low = {_s: {} for _s in source_names}
source_u_flux_exptime_high = {_s: {} for _s in source_names}
source_u_flux_aperture = {_s: {} for _s in source_names}
source_u_flux_aperture_low = {_s: {} for _s in source_names}
source_u_flux_aperture_high = {_s: {} for _s in source_names}
source_optical_flux_exptime = {_s: {} for _s in source_names}
source_optical_flux_exptime_low = {_s: {} for _s in source_names}
source_optical_flux_exptime_high = {_s: {} for _s in source_names}
source_optical_flux_aperture = {_s: {} for _s in source_names}
source_optical_flux_aperture_low = {_s: {} for _s in source_names}
source_optical_flux_aperture_high = {_s: {} for _s in source_names}

for _source in source_names:
    for _name in u_filter_names:
        _fraction = float(uvot_u_aperture_fraction(aperture_radius_default)) if _name == "Swift/UVOT U (space)" else aperture_fraction_default
        source_u_flux_exptime[_source][_name] = _source_flux_limit(
            _source, sensitivity_exptime[_name], _name, _fraction, u_reference_wavelength
        )
        (
            source_u_flux_exptime_low[_source][_name],
            source_u_flux_exptime_high[_source][_name],
        ) = _source_flux_limit_bounds(
            _source, sensitivity_exptime[_name], _name, _fraction, u_reference_wavelength
        )
        _ap_fraction = sensitivity_aperture[_name]["aperture_fraction"]
        source_u_flux_aperture[_source][_name] = _source_flux_limit(
            _source, sensitivity_aperture[_name], _name, _ap_fraction, u_reference_wavelength
        )
        (
            source_u_flux_aperture_low[_source][_name],
            source_u_flux_aperture_high[_source][_name],
        ) = _source_flux_limit_bounds(
            _source, sensitivity_aperture[_name], _name, _ap_fraction, u_reference_wavelength
        )

    for _name in optical_filter_names:
        source_optical_flux_exptime[_source][_name] = _source_flux_limit(
            _source, sensitivity_exptime[_name], _name, aperture_fraction_default
        )
        (
            source_optical_flux_exptime_low[_source][_name],
            source_optical_flux_exptime_high[_source][_name],
        ) = _source_flux_limit_bounds(
            _source, sensitivity_exptime[_name], _name, aperture_fraction_default
        )
        _ap_fraction = sensitivity_aperture[_name]["aperture_fraction"]
        source_optical_flux_aperture[_source][_name] = _source_flux_limit(
            _source, sensitivity_aperture[_name], _name, _ap_fraction
        )
        (
            source_optical_flux_aperture_low[_source][_name],
            source_optical_flux_aperture_high[_source][_name],
        ) = _source_flux_limit_bounds(
            _source, sensitivity_aperture[_name], _name, _ap_fraction
        )


# Zeropoint-free relative limiting magnitudes.
source_relative_magnitude_exptime = {_s: {} for _s in source_names}
source_relative_magnitude_exptime_low = {_s: {} for _s in source_names}
source_relative_magnitude_exptime_high = {_s: {} for _s in source_names}
for _source in source_names:
    for _name in u_filter_names:
        _fraction = float(uvot_u_aperture_fraction(aperture_radius_default)) if _name == "Swift/UVOT U (space)" else aperture_fraction_default
        _rate = source_count_rates[_source][_name]
        _std = source_count_rate_std[_source].get(_name, 0.0)
        _curve = sensitivity_magnitude_exptime[_name]
        source_relative_magnitude_exptime[_source][_name] = e.magnitude_from_count_rate_ratio(
            0.0, _fraction * _rate, _curve["limiting_rate"]
        )
        source_relative_magnitude_exptime_low[_source][_name] = e.magnitude_from_count_rate_ratio(
            0.0, _fraction * max(_rate - _std, np.finfo(float).tiny),
            _curve["limiting_rate_high"]
        )
        source_relative_magnitude_exptime_high[_source][_name] = e.magnitude_from_count_rate_ratio(
            0.0, _fraction * max(_rate + _std, np.finfo(float).tiny),
            _curve["limiting_rate_low"]
        )

source_relative_magnitude_aperture = {_s: {} for _s in source_names}
source_relative_magnitude_aperture_low = {_s: {} for _s in source_names}
source_relative_magnitude_aperture_high = {_s: {} for _s in source_names}
for _source in source_names:
    _space_rate = max(
        source_count_rates[_source]["Swift/UVOT U (space)"], np.finfo(float).tiny
    )
    source_relative_magnitude_aperture[_source]["Swift/UVOT U (space)"] = (
        np.zeros_like(aperture_radii_plot.to_value(u.arcsec))
    )
    for _name in ["Chroma U", "Knight U", "UVOT U + Super-LOTIS ground"]:
        _rate = source_count_rates[_source][_name]
        _std = source_count_rate_std[_source].get(_name, 0.0)
        _fraction = sensitivity_aperture[_name]["aperture_fraction"]
        _target = _rate * _fraction
        source_relative_magnitude_aperture[_source][_name] = (
            e.magnitude_from_count_rate_ratio(0.0, _space_rate, _target)
        )
        source_relative_magnitude_aperture_low[_source][_name] = (
            e.magnitude_from_count_rate_ratio(
                0.0, _space_rate, max(_rate + _std, np.finfo(float).tiny) * _fraction
            )
        )
        source_relative_magnitude_aperture_high[_source][_name] = (
            e.magnitude_from_count_rate_ratio(
                0.0, _space_rate, max(_rate - _std, np.finfo(float).tiny) * _fraction
            )
        )


# Aperture growth; preserve the earlier six-pixel x-axis maximum.
source_growth_count_rate = {_s: {} for _s in source_names}
source_growth_uncertainty = {_s: {} for _s in source_names}
for _source in source_names:
    for _name in growth_filter_names:
        _model = noise_model[_name]
        _fraction = encircled_fraction_gaussian(growth_radius_arcsec)
        _rate = source_count_rates[_source][_name] * _fraction
        _response_std_rate = source_count_rate_std[_source].get(_name, 0.0) * _fraction
        _rms = []
        for _index, (_captured_rate, _npix) in enumerate(
            zip(_rate, np.pi * growth_radius_pixels**2)
        ):
            _snr = e.signal_to_noise(
                _captured_rate, growth_exptime, float(_npix), _model["sky"],
                dark_current=_model["dark"], read_noise=_model["read"],
                n_reads=_model["n_reads"],
            )
            _noise_rms = (
                _captured_rate / _snr
                if np.isfinite(_snr) and _snr > 0 else np.nan
            )
            _rms.append(np.hypot(_noise_rms, _response_std_rate[_index]))
        source_growth_count_rate[_source][_name] = _rate
        source_growth_uncertainty[_source][_name] = np.asarray(_rms, dtype=float)


source_filter_colors = {
    "Chroma U": "C0", "Knight U": "C1",
    "UVOT U + Super-LOTIS ground": "C2",
    "Swift/UVOT U (space)": "black", "B": "C0", "V": "C1", "R": "C2",
}


def _finish_source_axes(_axes, xscale=None, yscale=None):
    for _axis in np.atleast_1d(_axes):
        if xscale is not None:
            _axis.set_xscale(xscale)
        if yscale is not None:
            _axis.set_yscale(yscale)
        _axis.tick_params(which="both", direction="in", top=True, right=True)
        _axis.grid(True, alpha=0.22)


def _plot_source_flux(_kind, _filters, _title, _xlabel, _logx=True):
    _values = {
        "u_exptime": (source_u_flux_exptime, source_u_flux_exptime_low,
                      source_u_flux_exptime_high, sensitivity_exptime, "exptime_s"),
        "u_aperture": (source_u_flux_aperture, source_u_flux_aperture_low,
                       source_u_flux_aperture_high, sensitivity_aperture, "aperture_arcsec"),
        "optical_exptime": (source_optical_flux_exptime, source_optical_flux_exptime_low,
                            source_optical_flux_exptime_high, sensitivity_exptime, "exptime_s"),
        "optical_aperture": (source_optical_flux_aperture, source_optical_flux_aperture_low,
                             source_optical_flux_aperture_high, sensitivity_aperture, "aperture_arcsec"),
    }
    _main, _low, _high, _curves, _xkey = _values[_kind]
    fig, _axes = plt.subplots(len(source_names), 1, figsize=(8, 10), sharex=True)
    _axes = np.atleast_1d(_axes)
    for _axis, _source in zip(_axes, source_names):
        for _name in _filters:
            _x = _curves[_name][_xkey]
            _axis.plot(_x, _main[_source][_name], label=_name)
            _axis.fill_between(
                _x, _low[_source][_name], _high[_source][_name], alpha=0.16, linewidth=0
            )
        _axis.set_ylabel(r"$5\sigma$ $F_\lambda$")
        _axis.set_title(source_display_names[_source])
    _axes[-1].set_xlabel(_xlabel)
    _finish_source_axes(_axes, "log" if _logx else None, "log")
    _axes[0].legend(fontsize=8, frameon=False, ncol=2)
    fig.suptitle(_title, y=0.995)
    fig.tight_layout()
    plt.show()

# --- Direct Chroma vs Swift/UVOT circular-aperture count-rate curves ---
# Use radii >= 2 arcsec because the default UVOT table is empirical only from 2--5 arcsec.
aperture_compare_radii_arcsec = np.linspace(2.0, 6.0, 200)
aperture_compare_fraction = {
    "Chroma U": encircled_fraction_gaussian(aperture_compare_radii_arcsec, seeing_fwhm),
    "Swift/UVOT U (space)": uvot_u_fraction_relative_to_5arcsec(aperture_compare_radii_arcsec),
}
aperture_compare_count_rates = {}
aperture_compare_residuals = {}
for _source in source_names:
    aperture_compare_count_rates[_source] = {
        "Chroma U": aperture_count_rate(
            source_count_rates[_source]["Chroma U"],
            aperture_compare_fraction["Chroma U"],
        ),
        "Swift/UVOT U (space)": aperture_count_rate(
            source_count_rates[_source]["Swift/UVOT U (space)"],
            aperture_compare_fraction["Swift/UVOT U (space)"],
        ),
    }
    aperture_compare_residuals[_source] = (
        aperture_compare_count_rates[_source]["Swift/UVOT U (space)"]
        - aperture_compare_count_rates[_source]["Chroma U"]
    )

# --- Six-SN spectrum file helpers ---
spectral_filenames = {
    "SN 1992A": "sn1992a-19920124.214-hst.flm",
    "SN 2005cf": "2005cfm01.dat",
    "SN 2009ig": "sn2009ig-20090903.70-swift.flm",
    "SN 2011by": "sn2011by-hst+lick.flm",
    "SN 2011fe": "sn2011fe-hst.flm",
    "SN 2011iv": "foley-sn2011iv-max.flm",
}


def _uploaded_spectrum_lines(filename):
    folders = [
        Path.cwd(),
        Path.cwd() / "data",
        Path.cwd() / "data/sn1a_lightcurves",
        Path("/mnt/data"),
    ]
    for folder in folders:
        zippath = folder / "sn1a_uploaded_spectra.zip"
        if zippath.is_file():
            with zipfile.ZipFile(zippath) as zf:
                if filename in zf.namelist():
                    return zf.read(filename).decode("utf-8", errors="replace").splitlines()
        rawpath = folder / filename
        if rawpath.is_file():
            return rawpath.read_text(encoding="utf-8", errors="replace").splitlines()
    raise FileNotFoundError(
        f"Missing {filename}. Place sn1a_uploaded_spectra.zip next to the notebook "
        "or place the individual spectrum files in the working directory."
    )


def _read_uploaded_spectrum(filename):
    values = []
    for line in _uploaded_spectrum_lines(filename):
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            wave_angstrom, flux_value = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        if np.isfinite(wave_angstrom) and np.isfinite(flux_value):
            values.append((wave_angstrom, flux_value))
    if not values:
        raise ValueError(f"No finite spectral data in {filename}")
    data_array = np.asarray(values, dtype=float)
    data_array = data_array[np.argsort(data_array[:, 0])]
    return data_array[:, 0] / 10.0, data_array[:, 1]

print(f"Model grid: {wv[0]:.0f} to {wv[-1]:.0f} ({len(wv)} samples)")
print(f"Super-LOTIS aperture default: {aperture_radius_default:.2f} arcsec; n_pix={n_pix_default:.2f}")
print(f"UVOT U aperture source: {UVOT_U_REEF_SOURCE}")
print(f"DESI spectra loaded: {len(metadata_df)} observations")

SOURCE_COLORS = {"sn1992a": "C0", "sn2011by": "C1", "sn2011fe": "C2"}
APERTURE_COMPARE_NPIX = {
    "Chroma U": np.pi * (aperture_compare_radii_arcsec / pixel_scale)**2,
    "Swift/UVOT U (space)": np.pi * (
        aperture_compare_radii_arcsec / UVOT_U_PIXEL_SCALE_ARCSEC
    )**2,
}

# Export every shared name, including underscore-prefixed helper names used by
# the plotting notebook. Dunder names are intentionally excluded.
__all__ = [name for name in globals() if not name.startswith("__")]
