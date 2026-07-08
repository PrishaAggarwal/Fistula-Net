"""
=============================================================================
MRI PREPROCESSING PIPELINE — Anal Fistula CDSS Project
=============================================================================
Dataset  : PROSTATEx (TCIA) — used as proxy for pelvic MRI preprocessing
           (same DICOM format, T2W sequences, pelvic anatomy)
Stages   : 1. DICOM Loading
           2. Noise Reduction   (Gaussian + Non-Local Means)
           3. Normalization     (Z-score, Min-Max, Histogram Equalization)
           4. Slice Selection   (SNR-based + Anatomy-aware)
           5. Saving outputs    (NIfTI + PNG previews)
=============================================================================
Install dependencies:
    pip install pydicom SimpleITK nibabel scikit-image numpy matplotlib
    pip install opencv-python scipy tcia_utils
=============================================================================
"""

# ─── Standard / Third-party Imports ──────────────────────────────────────────
import os
import glob
import warnings
import logging

import numpy as np
import matplotlib
matplotlib.use("Agg")                  # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

import pydicom
import SimpleITK as sitk
import nibabel as nib

from scipy.ndimage import gaussian_filter
from skimage import exposure, filters, restoration
from skimage.measure import label, regionprops

warnings.filterwarnings("ignore")

# ─── Logger setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION  — edit these paths to match your local setup
# =============================================================================
CFG = {
    # Root folder where TCIA Data Retriever saved the DICOM files
    "dicom_root"    : "D:/Capstone_Project/data/prostatex_data",

    # Where to save processed outputs
    "output_dir"    : "D:/Capstone_Project/outputs",

    # Which series to process — "t2" picks T2-weighted axial (most relevant)
    "series_keyword": "t2_tse_tra",          # matches T2 TSE transverse series

    # Noise reduction parameters
    "gaussian_sigma": 0.8,                   # mild smoothing; increase → more blur
    "nlm_patch_size": 5,                     # Non-Local Means patch radius
    "nlm_patch_dist": 6,                     # NLM search window
    "nlm_h"         : 0.08,                  # NLM filter strength (0.05-0.15)

    # Normalization
    "norm_method"   : "zscore",              # "zscore" | "minmax" | "histogram"
    "clip_percentile": (1, 99),              # clip outlier intensities before norm

    # Slice selection
    "select_method" : "snr",                 # "snr" | "center_fraction" | "variance"
    "n_slices"      : 10,                    # how many slices to keep per volume
    "center_fraction": 0.5,                  # keep middle 50% (for center_fraction)

    # Output
    "save_nifti"    : True,
    "save_preview"  : True,
    "preview_dpi"   : 150,
}


# =============================================================================
# STAGE 1 — DICOM LOADING
# =============================================================================

def load_dicom_series(series_folder: str) -> tuple[np.ndarray, dict]:
    """
    Load a folder of DICOM slices into a 3D NumPy array.

    Returns
    -------
    volume : np.ndarray  shape (Z, H, W), dtype float32
    meta   : dict with spacing, orientation, patient info, etc.
    """
    log.info(f"Loading DICOM from: {series_folder}")

    dicom_files = sorted(
        glob.glob(os.path.join(series_folder, "*.dcm")) +
        glob.glob(os.path.join(series_folder, "**/*.dcm"), recursive=True)
    )

    if not dicom_files:
        raise FileNotFoundError(f"No .dcm files found in {series_folder}")

    slices = []
    for f in dicom_files:
        try:
            ds = pydicom.dcmread(f, force=True)
            if hasattr(ds, "pixel_array"):
                slices.append(ds)
        except Exception as e:
            log.warning(f"Skipping {f}: {e}")

    if not slices:
        raise ValueError("No readable DICOM slices found.")

    # Sort slices by Instance Number or ImagePositionPatient Z
    try:
        slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))
    except Exception:
        try:
            slices.sort(key=lambda s: int(s.InstanceNumber))
        except Exception:
            log.warning("Could not sort slices — using file order")

    # Stack into 3D volume
    pixel_arrays = []
    for s in slices:
        arr = s.pixel_array.astype(np.float32)
        # Apply rescale slope/intercept if present (converts to HU or real units)
        slope     = float(getattr(s, "RescaleSlope",     1.0))
        intercept = float(getattr(s, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept
        pixel_arrays.append(arr)

    volume = np.stack(pixel_arrays, axis=0)   # shape: (Z, H, W)

    # Extract metadata from first slice
    ref = slices[0]
    meta = {
        "patient_id"   : str(getattr(ref, "PatientID",            "Unknown")),
        "series_desc"  : str(getattr(ref, "SeriesDescription",    "Unknown")),
        "modality"     : str(getattr(ref, "Modality",             "MR")),
        "rows"         : int(getattr(ref, "Rows",                 volume.shape[1])),
        "cols"         : int(getattr(ref, "Columns",              volume.shape[2])),
        "n_slices"     : volume.shape[0],
        "pixel_spacing": list(map(float, getattr(ref, "PixelSpacing", [1.0, 1.0]))),
        "slice_thickness": float(getattr(ref, "SliceThickness",   3.0)),
        "series_folder": series_folder,
    }
    # Voxel spacing in mm: [row_spacing, col_spacing, slice_thickness]
    meta["voxel_spacing"] = [
        meta["pixel_spacing"][0],
        meta["pixel_spacing"][1],
        meta["slice_thickness"]
    ]

    log.info(
        f"Loaded volume: {volume.shape} | "
        f"Spacing: {meta['voxel_spacing']} mm | "
        f"Patient: {meta['patient_id']}"
    )
    return volume, meta


def load_dicom_with_sitk(series_folder: str) -> tuple[np.ndarray, dict]:
    """
    Alternative loader using SimpleITK — handles multi-frame DICOM better.
    Preferred when pydicom gives inconsistent results.
    """
    log.info(f"[SimpleITK] Loading DICOM from: {series_folder}")

    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(series_folder)

    if not dicom_names:
        raise FileNotFoundError(f"SimpleITK found no DICOM series in {series_folder}")

    reader.SetFileNames(dicom_names)
    image = reader.Execute()

    volume = sitk.GetArrayFromImage(image)   # shape: (Z, H, W) — np.int16 or float
    volume = volume.astype(np.float32)

    spacing = list(image.GetSpacing())       # (x, y, z) in SimpleITK
    meta = {
        "patient_id"    : "sitk_loaded",
        "series_desc"   : series_folder.split(os.sep)[-1],
        "voxel_spacing" : [spacing[1], spacing[0], spacing[2]],  # convert to (row,col,z)
        "n_slices"      : volume.shape[0],
        "rows"          : volume.shape[1],
        "cols"          : volume.shape[2],
        "sitk_image"    : image,              # keep for saving NIfTI later
        "series_folder" : series_folder,
    }

    log.info(f"[SimpleITK] Volume: {volume.shape} | Spacing: {meta['voxel_spacing']}")
    return volume, meta


# =============================================================================
# STAGE 2 — NOISE REDUCTION
# =============================================================================

def reduce_noise_gaussian(volume: np.ndarray, sigma: float = 0.8) -> np.ndarray:
    """
    Gaussian smoothing — fast, removes high-frequency noise.
    Operates slice-by-slice in 2D (preserves through-plane resolution).

    sigma: standard deviation of Gaussian kernel
           0.5 → very mild  |  1.0 → moderate  |  2.0 → heavy blur
    """
    log.info(f"Gaussian noise reduction (sigma={sigma}) ...")
    denoised = np.zeros_like(volume)
    for i in range(volume.shape[0]):
        denoised[i] = gaussian_filter(volume[i], sigma=sigma)
    return denoised


def reduce_noise_nlm(
    volume: np.ndarray,
    patch_size: int = 5,
    patch_dist: int = 6,
    h: float = 0.08
) -> np.ndarray:
    """
    Non-Local Means (NLM) denoising — superior to Gaussian for MRI.
    Preserves edges and tissue boundaries while reducing Rician noise.

    patch_size : radius of comparison patch (pixels)
    patch_dist : radius of search window
    h          : filter strength — larger = more smoothing, less detail
                 For MRI: 0.05 (mild) to 0.15 (aggressive)

    Note: Runs slice-by-slice — 3D NLM is memory-intensive.
    """
    log.info(f"Non-Local Means denoising (h={h}, patch={patch_size}) ...")

    # Normalize to [0,1] for NLM (skimage expects this range)
    vol_min, vol_max = volume.min(), volume.max()
    if vol_max - vol_min < 1e-8:
        return volume.copy()

    norm_vol = (volume - vol_min) / (vol_max - vol_min)
    denoised = np.zeros_like(norm_vol)

    for i in range(norm_vol.shape[0]):
        slice_2d = norm_vol[i]
        # Estimate noise sigma from the slice
        noise_sigma = restoration.estimate_sigma(slice_2d)
        if noise_sigma < 1e-6:
            denoised[i] = slice_2d
            continue
        try:
            denoised[i] = restoration.denoise_nl_means(
                slice_2d,
                h             = h * noise_sigma,
                patch_size    = patch_size,
                patch_distance= patch_dist,
                fast_mode     = True,       # fast_mode=True: ~3× faster, slight quality drop
            )
        except Exception as e:
            log.warning(f"NLM failed on slice {i}: {e} — using Gaussian fallback")
            denoised[i] = gaussian_filter(slice_2d, sigma=0.8)

    # Rescale back to original intensity range
    denoised = denoised * (vol_max - vol_min) + vol_min
    return denoised


def reduce_noise_bilateral_sitk(volume: np.ndarray, meta: dict) -> np.ndarray:
    """
    SimpleITK Curvature Anisotropic Diffusion — edge-preserving smoothing.
    Excellent for MRI: removes noise along homogeneous regions, 
    preserves anatomical boundaries (sphincter, tract walls).

    This is the recommended method for fistula-specific preprocessing.
    """
    log.info("Anisotropic Diffusion denoising (SimpleITK) ...")

    sitk_img = sitk.GetImageFromArray(volume)
    sitk_img = sitk.Cast(sitk_img, sitk.sitkFloat32)

    # Set voxel spacing
    spacing = meta.get("voxel_spacing", [1.0, 1.0, 3.0])
    sitk_img.SetSpacing((float(spacing[1]), float(spacing[0]), float(spacing[2])))

    smoothed = sitk.CurvatureAnisotropicDiffusion(
        sitk_img,
        timeStep          = 0.0625,   # stability: <= 0.0625 for 3D
        conductanceParameter = 3.0,   # edge sensitivity (lower = sharper edges preserved)
        numberOfIterations = 5,       # more iterations = more smoothing
    )

    result = sitk.GetArrayFromImage(smoothed).astype(np.float32)
    log.info(f"Anisotropic diffusion complete. Shape: {result.shape}")
    return result


def apply_noise_reduction(volume: np.ndarray, meta: dict, cfg: dict) -> dict:
    """
    Apply all three noise reduction methods and return results dict.
    In practice you'd pick ONE method — we compare all three here.
    Recommended for fistula MRI: anisotropic_diffusion or nlm.
    """
    results = {
        "original"             : volume,
        "gaussian"             : reduce_noise_gaussian(volume, cfg["gaussian_sigma"]),
        "nlm"                  : reduce_noise_nlm(
                                    volume,
                                    cfg["nlm_patch_size"],
                                    cfg["nlm_patch_dist"],
                                    cfg["nlm_h"]
                                 ),
        "anisotropic_diffusion": reduce_noise_bilateral_sitk(volume, meta),
    }
    log.info("All noise reduction methods applied.")
    return results


# =============================================================================
# STAGE 3 — NORMALIZATION
# =============================================================================

def clip_intensity_outliers(volume: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0) -> np.ndarray:
    """
    Clip extreme intensity values before normalization.
    Prevents bright artifacts (coils, implants) from skewing the range.
    """
    low_val  = np.percentile(volume, low_pct)
    high_val = np.percentile(volume, high_pct)
    clipped  = np.clip(volume, low_val, high_val)
    log.info(f"Intensity clipped: [{low_val:.1f}, {high_val:.1f}]")
    return clipped


def normalize_zscore(volume: np.ndarray) -> np.ndarray:
    """
    Z-score normalization: (x - mean) / std
    Output: zero mean, unit variance
    Best for: CNN/ViT input — network learns from relative intensities.
    Standard practice for MRI preprocessing in deep learning.
    """
    # Compute stats only on non-zero voxels (exclude background)
    mask       = volume > volume.mean() * 0.1
    mean_val   = volume[mask].mean()
    std_val    = volume[mask].std()

    if std_val < 1e-8:
        log.warning("Near-zero std — returning zeros")
        return np.zeros_like(volume)

    normalized = (volume - mean_val) / std_val
    log.info(f"Z-score normalization: mean={mean_val:.2f}, std={std_val:.2f} → output range [{normalized.min():.2f}, {normalized.max():.2f}]")
    return normalized.astype(np.float32)


def normalize_minmax(volume: np.ndarray, out_min: float = 0.0, out_max: float = 1.0) -> np.ndarray:
    """
    Min-Max normalization: (x - min) / (max - min) scaled to [out_min, out_max]
    Output: fixed intensity range — good for visualization and simple models.
    """
    v_min, v_max = volume.min(), volume.max()
    if v_max - v_min < 1e-8:
        return np.zeros_like(volume)
    normalized = (volume - v_min) / (v_max - v_min)
    normalized = normalized * (out_max - out_min) + out_min
    log.info(f"Min-Max normalization → [{normalized.min():.3f}, {normalized.max():.3f}]")
    return normalized.astype(np.float32)


def normalize_histogram_equalization(volume: np.ndarray) -> np.ndarray:
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization) — slice-by-slice.
    Enhances local contrast — helps visualize fistula tracts and sphincter layers
    that may have low contrast against surrounding tissue.
    clip_limit: controls contrast amplification (2.0 is standard)
    """
    log.info("CLAHE histogram equalization ...")
    equalized = np.zeros_like(volume, dtype=np.float32)

    for i in range(volume.shape[0]):
        sl = volume[i]
        sl_norm = (sl - sl.min()) / (sl.max() - sl.min() + 1e-8)
        equalized[i] = exposure.equalize_adapthist(sl_norm, clip_limit=2.0)

    log.info(f"CLAHE complete → range [{equalized.min():.3f}, {equalized.max():.3f}]")
    return equalized


def normalize_volume(volume: np.ndarray, method: str = "zscore", clip_pct: tuple = (1, 99)) -> np.ndarray:
    """
    Master normalization function.
    method: "zscore" | "minmax" | "histogram"
    """
    clipped = clip_intensity_outliers(volume, *clip_pct)

    if method == "zscore":
        return normalize_zscore(clipped)
    elif method == "minmax":
        return normalize_minmax(clipped)
    elif method == "histogram":
        return normalize_histogram_equalization(clipped)
    else:
        raise ValueError(f"Unknown normalization method: {method}. Choose zscore/minmax/histogram")


# =============================================================================
# STAGE 4 — SLICE SELECTION
# =============================================================================

def compute_slice_snr(volume: np.ndarray) -> np.ndarray:
    """
    Compute Signal-to-Noise Ratio (SNR) per slice.
    SNR = mean_signal / std_background

    For MRI: signal region = voxels above mean intensity (tissue)
             noise region  = voxels below 10th percentile (air/background)

    High-SNR slices contain more anatomical information.
    """
    snr_scores = np.zeros(volume.shape[0])
    for i, sl in enumerate(volume):
        threshold    = np.percentile(sl, 10)    # background threshold
        bg_mask      = sl <= threshold
        tissue_mask  = sl >  threshold

        noise_std  = sl[bg_mask].std()  if bg_mask.sum()    > 0 else 1.0
        mean_signal= sl[tissue_mask].mean() if tissue_mask.sum() > 0 else 0.0

        snr_scores[i] = mean_signal / (noise_std + 1e-8)

    return snr_scores


def compute_slice_variance(volume: np.ndarray) -> np.ndarray:
    """
    Variance-based slice scoring.
    High variance → more tissue heterogeneity → more anatomically informative.
    Useful when body coil causes SNR variation unrelated to anatomy.
    """
    return np.array([sl.var() for sl in volume])


def select_slices_snr(volume: np.ndarray, n_slices: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """
    Select the top-N slices ranked by SNR score.

    Returns
    -------
    selected_volume : np.ndarray  shape (n_slices, H, W)
    selected_indices: np.ndarray  original slice indices
    """
    snr_scores = compute_slice_snr(volume)
    top_indices = np.argsort(snr_scores)[::-1][:n_slices]
    top_indices = np.sort(top_indices)               # preserve slice order
    log.info(f"SNR-based selection: kept slices {top_indices.tolist()}")
    return volume[top_indices], top_indices


def select_slices_center(volume: np.ndarray, fraction: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """
    Select the central fraction of slices.
    Rationale: for pelvic MRI, the anal canal / prostate is roughly centred
    in the Z-axis. Discarding top and bottom slices removes pelvic floor
    extremes and reduces irrelevant anatomy.

    fraction: 0.5 → keep middle 50% of slices
    """
    n = volume.shape[0]
    margin   = int(n * (1 - fraction) / 2)
    start, end = margin, n - margin
    indices  = np.arange(start, end)
    log.info(f"Center selection ({fraction*100:.0f}%): slices {start}–{end} of {n}")
    return volume[start:end], indices


def select_slices_variance(volume: np.ndarray, n_slices: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """
    Select top-N slices by intra-slice variance.
    """
    scores   = compute_slice_variance(volume)
    top_idx  = np.sort(np.argsort(scores)[::-1][:n_slices])
    log.info(f"Variance-based selection: kept slices {top_idx.tolist()}")
    return volume[top_idx], top_idx


def select_anatomy_aware(volume: np.ndarray, meta: dict, n_slices: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """
    Anatomy-aware slice selection for PELVIC MRI.
    Combines SNR + center bias + tissue coverage.

    Strategy:
    1. Score each slice by SNR
    2. Apply Gaussian center-weighted prior (pelvic structures → central slices)
    3. Pick top-N from combined score

    This is the recommended method for your fistula pipeline —
    it biases toward the anal canal level while still being SNR-driven.
    """
    n      = volume.shape[0]
    snr    = compute_slice_snr(volume)

    # Gaussian prior centered at middle of volume
    center = n / 2
    sigma  = n / 4
    z      = np.arange(n)
    prior  = np.exp(-0.5 * ((z - center) / sigma) ** 2)

    # Combined score: SNR × center prior
    snr_norm    = (snr - snr.min()) / (snr.max() - snr.min() + 1e-8)
    combined    = snr_norm * 0.6 + prior * 0.4

    top_idx  = np.sort(np.argsort(combined)[::-1][:n_slices])
    log.info(f"Anatomy-aware selection: slices {top_idx.tolist()}")
    return volume[top_idx], top_idx


def select_slices(
    volume: np.ndarray,
    meta: dict,
    method: str = "snr",
    n_slices: int = 10,
    center_fraction: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """
    Master slice selection function.
    method: "snr" | "center_fraction" | "variance" | "anatomy_aware"
    """
    if method == "snr":
        return select_slices_snr(volume, n_slices)
    elif method == "center_fraction":
        return select_slices_center(volume, center_fraction)
    elif method == "variance":
        return select_slices_variance(volume, n_slices)
    elif method == "anatomy_aware":
        return select_anatomy_aware(volume, meta, n_slices)
    else:
        raise ValueError(f"Unknown slice selection method: {method}")


# =============================================================================
# STAGE 5 — SAVING + VISUALIZATION
# =============================================================================

def save_as_nifti(volume: np.ndarray, meta: dict, output_path: str) -> None:
    """
    Save preprocessed volume as NIfTI (.nii.gz).
    NIfTI is the standard format for medical image analysis tools
    (FSL, FreeSurfer, nnU-Net, MONAI, etc.)
    """
    spacing = meta.get("voxel_spacing", [1.0, 1.0, 3.0])

    # Create affine matrix from voxel spacing
    # Assumes RAS orientation (standard NIfTI convention)
    affine = np.diag([spacing[1], spacing[0], spacing[2], 1.0])

    nifti_img = nib.Nifti1Image(
        volume.transpose(2, 1, 0).astype(np.float32),  # NIfTI: (X, Y, Z)
        affine
    )

    # Store voxel dimensions in header
    nifti_img.header.set_zooms(spacing)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    nib.save(nifti_img, output_path)
    log.info(f"Saved NIfTI: {output_path}")


def save_preview_grid(
    original: np.ndarray,
    denoised: np.ndarray,
    normalized: np.ndarray,
    selected: np.ndarray,
    selected_idx: np.ndarray,
    patient_id: str,
    output_path: str,
    n_cols: int = 5
) -> None:
    """
    Save a comprehensive visualization grid showing each preprocessing stage.
    Layout:
      Row 0: Original slices (middle n_cols)
      Row 1: After noise reduction
      Row 2: After normalization
      Row 3: Selected slices (anatomy-aware)
      Row 4: SNR profile plot + intensity histograms
    """
    n_display = min(n_cols, original.shape[0], selected.shape[0])
    mid = original.shape[0] // 2

    # Pick evenly spaced display indices from the original volume
    orig_display_idx = np.linspace(
        max(0, mid - n_display),
        min(original.shape[0] - 1, mid + n_display),
        n_display, dtype=int
    )

    fig = plt.figure(figsize=(4 * n_display, 18), facecolor="#0a0e14")
    gs  = gridspec.GridSpec(5, n_display, figure=fig, hspace=0.35, wspace=0.08)

    stage_labels = ["Original", "Denoised (Gaussian)", "Normalized (Z-score)", "Selected Slices"]
    stage_vols   = [original,   denoised,              normalized,              selected]
    stage_idx    = [orig_display_idx, orig_display_idx, orig_display_idx,
                    np.linspace(0, selected.shape[0]-1, n_display, dtype=int)]

    for row, (label_str, vol, idx) in enumerate(zip(stage_labels, stage_vols, stage_idx)):
        for col, si in enumerate(idx):
            ax = fig.add_subplot(gs[row, col])
            sl = vol[si]
            vmin = np.percentile(sl, 2)
            vmax = np.percentile(sl, 98)
            ax.imshow(sl, cmap="gray", vmin=vmin, vmax=vmax, interpolation="bilinear")
            if col == 0:
                ax.set_ylabel(label_str, color="#7a90b0", fontsize=8, labelpad=4)
            ax.set_title(f"z={si}", color="#4a5a74", fontsize=7, pad=2)
            ax.axis("off")
            # Add thin colored border
            colors = ["#3b82f6", "#22c55e", "#f59e0b", "#a855f7"]
            for spine in ax.spines.values():
                spine.set_edgecolor(colors[row])
                spine.set_linewidth(1.2)
                spine.set_visible(True)

    # Row 4 — Diagnostics: SNR profile + intensity histograms
    ax_snr = fig.add_subplot(gs[4, :n_display//2])
    snr    = compute_slice_snr(original)
    ax_snr.plot(snr, color="#3b82f6", linewidth=1.5, alpha=0.9)
    ax_snr.axhline(y=np.mean(snr), color="#f59e0b", linewidth=0.8, linestyle="--", label="mean SNR")
    ax_snr.scatter(selected_idx, snr[selected_idx], color="#a855f7", s=30, zorder=5, label="selected")
    ax_snr.set_facecolor("#111722")
    ax_snr.set_title("SNR per slice", color="#7a90b0", fontsize=9)
    ax_snr.tick_params(colors="#4a5a74", labelsize=7)
    ax_snr.legend(fontsize=7, facecolor="#111722", labelcolor="#7a90b0")
    for spine in ax_snr.spines.values():
        spine.set_edgecolor("#1c2638")

    ax_hist = fig.add_subplot(gs[4, n_display//2:])
    ax_hist.hist(original.flatten(),   bins=80, alpha=0.5, color="#3b82f6",  label="Original",    density=True)
    ax_hist.hist(denoised.flatten(),   bins=80, alpha=0.5, color="#22c55e",  label="Denoised",    density=True)
    ax_hist.hist(normalized.flatten(), bins=80, alpha=0.5, color="#f59e0b",  label="Normalized",  density=True)
    ax_hist.set_facecolor("#111722")
    ax_hist.set_title("Intensity histograms", color="#7a90b0", fontsize=9)
    ax_hist.tick_params(colors="#4a5a74", labelsize=7)
    ax_hist.legend(fontsize=7, facecolor="#111722", labelcolor="#7a90b0")
    for spine in ax_hist.spines.values():
        spine.set_edgecolor("#1c2638")

    fig.suptitle(
        f"MRI Preprocessing Pipeline — Patient: {patient_id}",
        color="#c8d4e8", fontsize=12, y=0.98
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=CFG["preview_dpi"], bbox_inches="tight",
                facecolor="#0a0e14")
    plt.close(fig)
    log.info(f"Preview saved: {output_path}")


# =============================================================================
# MAIN PIPELINE — ties all stages together
# =============================================================================

def preprocess_patient(series_folder: str, patient_id: str, cfg: dict) -> dict:
    """
    Run the full preprocessing pipeline for one patient's MRI series.

    Parameters
    ----------
    series_folder : path to folder containing .dcm files for one series
    patient_id    : identifier string for saving outputs
    cfg           : configuration dictionary

    Returns
    -------
    result dict with keys: original, denoised, normalized, selected, meta
    """
    out_dir = cfg["output_dir"]
    pid     = patient_id.replace("/", "_").replace("\\", "_")

    # ── STAGE 1: Load ──────────────────────────────────────────────────────────
    try:
        volume, meta = load_dicom_series(series_folder)
    except Exception as e:
        log.warning(f"pydicom failed ({e}), trying SimpleITK ...")
        volume, meta = load_dicom_with_sitk(series_folder)
    meta["patient_id"] = pid

    log.info(f"\n{'='*60}")
    log.info(f"Patient: {pid} | Series: {meta.get('series_desc', '')}")
    log.info(f"Volume shape: {volume.shape} | Spacing: {meta['voxel_spacing']}")
    log.info(f"Intensity range: [{volume.min():.1f}, {volume.max():.1f}]")
    log.info(f"{'='*60}\n")

    # ── STAGE 2: Noise Reduction ───────────────────────────────────────────────
    # For production use: pick ONE method (recommended: anisotropic_diffusion)
    # Here we run all three for comparison / paper figures
    denoised_gaussian  = reduce_noise_gaussian(volume, cfg["gaussian_sigma"])
    denoised_nlm       = reduce_noise_nlm(volume, cfg["nlm_patch_size"],
                                          cfg["nlm_patch_dist"], cfg["nlm_h"])
    denoised_aniso     = reduce_noise_bilateral_sitk(volume, meta)

    # Use anisotropic diffusion as the primary denoised volume going forward
    denoised_primary   = denoised_aniso

    # ── STAGE 3: Normalization ─────────────────────────────────────────────────
    normalized = normalize_volume(
        denoised_primary,
        method   = cfg["norm_method"],
        clip_pct = cfg["clip_percentile"]
    )

    # ── STAGE 4: Slice Selection ───────────────────────────────────────────────
    selected, selected_idx = select_slices(
        normalized, meta,
        method          = cfg["select_method"],
        n_slices        = cfg["n_slices"],
        center_fraction = cfg["center_fraction"]
    )

    # ── STAGE 5: Save ──────────────────────────────────────────────────────────
    if cfg["save_nifti"]:
        # Save all stages as NIfTI
        save_as_nifti(
            volume,
            meta,
            os.path.join(out_dir, pid, "original.nii.gz")
        )
        save_as_nifti(
            denoised_primary,
            meta,
            os.path.join(out_dir, pid, "denoised.nii.gz")
        )
        save_as_nifti(
            normalized,
            meta,
            os.path.join(out_dir, pid, "normalized.nii.gz")
        )
        save_as_nifti(
            selected,
            meta,
            os.path.join(out_dir, pid, "selected_slices.nii.gz")
        )

    if cfg["save_preview"]:
        save_preview_grid(
            original    = volume,
            denoised    = denoised_gaussian,      # show gaussian in preview (cleaner visually)
            normalized  = normalized,
            selected    = selected,
            selected_idx= selected_idx,
            patient_id  = pid,
            output_path = os.path.join(out_dir, pid, "preprocessing_preview.png"),
            n_cols      = min(5, cfg["n_slices"])
        )

    log.info(f"Patient {pid} preprocessing complete.\n")

    return {
        "patient_id"    : pid,
        "meta"          : meta,
        "original"      : volume,
        "denoised"      : denoised_primary,
        "normalized"    : normalized,
        "selected"      : selected,
        "selected_idx"  : selected_idx,
        "output_dir"    : os.path.join(out_dir, pid),
    }


def find_series_folders(root: str, keyword: str) -> list[tuple[str, str]]:
    matches = []
    for folder in os.listdir(root):
        folder_path = os.path.join(root, folder)
        if os.path.isdir(folder_path):
            dcm_files = [f for f in os.listdir(folder_path)
                        if f.lower().endswith(".dcm")]
            if dcm_files:
                matches.append((folder, folder_path))
    log.info(f"Found {len(matches)} series")
    return matches


def run_batch(cfg: dict = CFG, max_patients: int = 5) -> list[dict]:
    """
    Process multiple patients from the TCIA download folder.
    max_patients: limit for testing (set to None for all patients)
    """
    series_list = find_series_folders(cfg["dicom_root"], cfg["series_keyword"])

    if not series_list:
        log.warning(
            f"No series found in {cfg['dicom_root']} matching '{cfg['series_keyword']}'\n"
            "  → Make sure TCIA Data Retriever has downloaded the files.\n"
            "  → Try series_keyword='' to match ALL series."
        )
        return []

    if max_patients:
        series_list = series_list[:max_patients]

    results = []
    for i, (patient_id, folder) in enumerate(series_list):
        log.info(f"\n[{i+1}/{len(series_list)}] Processing patient: {patient_id}")
        try:
            r = preprocess_patient(folder, patient_id, cfg)
            results.append(r)
        except Exception as e:
            log.error(f"Failed for {patient_id}: {e}")
            import traceback
            traceback.print_exc()

    log.info(f"\n{'='*60}")
    log.info(f"Batch complete: {len(results)}/{len(series_list)} patients processed")
    log.info(f"Output directory: {cfg['output_dir']}")
    log.info(f"{'='*60}\n")
    return results


# =============================================================================
# DEMO — run on synthetic data if no DICOM available
# =============================================================================

def create_synthetic_mri_volume(shape: tuple = (40, 256, 256)) -> tuple[np.ndarray, dict]:
    """
    Generate a synthetic MRI volume for testing without real DICOM data.
    Simulates T2-weighted pelvic MRI characteristics:
    - Background (air/fat): low intensity
    - Muscle/soft tissue: medium intensity
    - Fluid-filled structures (bladder, fistula tract): high intensity
    - Rician noise (characteristic of MRI)
    """
    log.info(f"Generating synthetic MRI volume: {shape}")
    Z, H, W = shape
    vol = np.zeros((Z, H, W), dtype=np.float32)

    cy, cx = H // 2, W // 2

    for z in range(Z):
        # Background (fat/air): noisy low intensity
        vol[z] = np.random.normal(150, 30, (H, W))

        # Body oval (soft tissue)
        for y in range(H):
            for x in range(W):
                dy = (y - cy) / (H * 0.35)
                dx = (x - cx) / (W * 0.3)
                if dy**2 + dx**2 < 1.0:
                    vol[z, y, x] = np.random.normal(400, 50)

        # Anal canal (cylindrical, bright on T2 due to fluid/mucosa)
        r_inner, r_outer = 15, 45
        for y in range(H):
            for x in range(W):
                r = np.sqrt((y - cy)**2 + (x - cx)**2)
                if r_inner < r < r_outer and z > Z//4 and z < 3*Z//4:
                    vol[z, y, x] = np.random.normal(600, 60)

        # Lumen (dark on T2)
        for y in range(H):
            for x in range(W):
                r = np.sqrt((y - cy)**2 + (x - cx)**2)
                if r < r_inner and z > Z//4 and z < 3*Z//4:
                    vol[z, y, x] = np.random.normal(50, 10)

        # Fistula tract — small bright tubular structure at 5-o'clock
        fistula_angle = np.pi * 0.7
        for dist in range(18, 72):
            fy = int(cy + np.sin(fistula_angle) * dist)
            fx = int(cx + np.cos(fistula_angle) * dist)
            if 0 <= fy < H and 0 <= fx < W and z > Z//3 and z < 2*Z//3:
                for dy2 in range(-3, 4):
                    for dx2 in range(-3, 4):
                        if dy2**2 + dx2**2 <= 9:
                            ny, nx = fy+dy2, fx+dx2
                            if 0 <= ny < H and 0 <= nx < W:
                                vol[z, ny, nx] = np.random.normal(750, 40)

        # Abscess — oval region at end of tract
        abs_y = int(cy + np.sin(fistula_angle) * 78)
        abs_x = int(cx + np.cos(fistula_angle) * 78)
        for y in range(H):
            for x in range(W):
                if ((y-abs_y)/14)**2 + ((x-abs_x)/10)**2 < 1.0 and z > Z//3 and z < 2*Z//3:
                    vol[z, y, x] = np.random.normal(800, 30)

    # Add Rician noise (characteristic of MRI — non-Gaussian)
    noise_real = np.random.normal(0, 25, vol.shape)
    noise_imag = np.random.normal(0, 25, vol.shape)
    rician_vol = np.sqrt((vol + noise_real)**2 + noise_imag**2).astype(np.float32)

    meta = {
        "patient_id"    : "SYNTHETIC-001",
        "series_desc"   : "T2_tse_tra_synthetic",
        "modality"      : "MR",
        "n_slices"      : Z,
        "rows"          : H,
        "cols"          : W,
        "voxel_spacing" : [0.7, 0.7, 3.0],   # typical 3T pelvic MRI spacing (mm)
        "pixel_spacing" : [0.7, 0.7],
        "slice_thickness": 3.0,
        "series_folder" : "synthetic",
    }

    log.info(f"Synthetic volume created. Range: [{rician_vol.min():.1f}, {rician_vol.max():.1f}]")
    return rician_vol, meta


def demo_pipeline(output_dir: str = "./demo_output") -> dict:
    """
    Run the full preprocessing pipeline on synthetic data.
    Use this to test and visualize the pipeline before real DICOM arrives.
    """
    log.info("\n" + "="*60)
    log.info("DEMO MODE — using synthetic MRI volume")
    log.info("="*60 + "\n")

    demo_cfg = {**CFG, "output_dir": output_dir, "n_slices": 8}

    volume, meta = create_synthetic_mri_volume(shape=(40, 256, 256))

    # Stage 2: Noise Reduction (all methods)
    log.info("\n── Stage 2: Noise Reduction ──")
    denoised_gaussian = reduce_noise_gaussian(volume, demo_cfg["gaussian_sigma"])
    denoised_nlm      = reduce_noise_nlm(volume)
    denoised_aniso    = reduce_noise_bilateral_sitk(volume, meta)

    # Stage 3: Normalization (all methods for comparison)
    log.info("\n── Stage 3: Normalization ──")
    norm_zscore  = normalize_volume(denoised_aniso, "zscore")
    norm_minmax  = normalize_volume(denoised_aniso, "minmax")
    norm_hist    = normalize_volume(denoised_aniso, "histogram")

    # Stage 4: Slice Selection (anatomy-aware recommended)
    log.info("\n── Stage 4: Slice Selection ──")
    selected, sel_idx = select_anatomy_aware(norm_zscore, meta, n_slices=8)

    # Save outputs
    os.makedirs(os.path.join(output_dir, "SYNTHETIC-001"), exist_ok=True)

    if demo_cfg["save_nifti"]:
        save_as_nifti(volume,     meta, os.path.join(output_dir, "SYNTHETIC-001", "original.nii.gz"))
        save_as_nifti(denoised_aniso, meta, os.path.join(output_dir, "SYNTHETIC-001", "denoised.nii.gz"))
        save_as_nifti(norm_zscore,    meta, os.path.join(output_dir, "SYNTHETIC-001", "normalized.nii.gz"))
        save_as_nifti(selected,       meta, os.path.join(output_dir, "SYNTHETIC-001", "selected.nii.gz"))

    if demo_cfg["save_preview"]:
        save_preview_grid(
            original    = volume,
            denoised    = denoised_gaussian,
            normalized  = norm_zscore,
            selected    = selected,
            selected_idx= sel_idx,
            patient_id  = "SYNTHETIC-001",
            output_path = os.path.join(output_dir, "SYNTHETIC-001", "preprocessing_preview.png"),
            n_cols      = 5
        )

    log.info(f"\nDemo complete! Check: {output_dir}/SYNTHETIC-001/")
    return {
        "original": volume, "denoised": denoised_aniso,
        "normalized": norm_zscore, "selected": selected,
        "selected_idx": sel_idx, "meta": meta,
    }


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        # Run demo on synthetic data
        demo_pipeline(output_dir="./demo_output")

    elif os.path.exists(CFG["dicom_root"]):
        # Real TCIA data found — process first 3 patients
        log.info(f"DICOM root found: {CFG['dicom_root']}")
        run_batch(cfg=CFG, max_patients=3)

    else:
        log.warning(
            f"DICOM root not found: {CFG['dicom_root']}\n"
            "Running demo on synthetic data instead.\n"
            "To use real data: python mri_preprocessing_pipeline.py --real-data\n"
            "or set CFG['dicom_root'] to your TCIA download folder."
        )
        demo_pipeline(output_dir="./demo_output")
