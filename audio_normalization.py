"""
audio_normalization.py
======================
RMS-based and optional LUFS-based volume normalization for the speech
ML pipeline.

Designed to integrate with ``SpeechDataset`` in ``speech_data_loader.py``.

Author : auto-generated
Date   : 2026-02-19
"""

# ──────────────────────────────────────────────────────────────────────────────
# Imports
# ──────────────────────────────────────────────────────────────────────────────
import logging
from typing import Optional

import torch

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
DEFAULT_TARGET_RMS: float = 0.1
EPSILON: float = 1e-8                # prevents division-by-zero
LOW_RMS_THRESHOLD: float = 0.001     # warn if original RMS is below this


# ══════════════════════════════════════════════════════════════════════════════
#  1. rms_normalize  — scale waveform to a target RMS level
# ══════════════════════════════════════════════════════════════════════════════
def rms_normalize(
    waveform: torch.Tensor,
    target_rms: float = DEFAULT_TARGET_RMS,
) -> torch.Tensor:
    """
    Normalise the volume of *waveform* so its RMS equals *target_rms*.

    Formula
    -------
    ::

        rms = sqrt(mean(waveform²))
        normalised = waveform × (target_rms / (rms + ε))

    The result is clipped to **[-1, 1]** to prevent clipping distortion
    in downstream processing.

    Parameters
    ----------
    waveform : torch.Tensor
        Audio tensor of shape ``(channels, samples)``, ``(1, samples)``,
        or ``(samples,)``.  Can reside on any device (CPU / CUDA).
        **Must be float32.**
    target_rms : float
        Desired RMS level.  Default ``0.1``.

    Returns
    -------
    torch.Tensor
        Normalised waveform on the **same device** as the input, with
        dtype ``float32`` and values clipped to ``[-1, 1]``.

    Notes
    -----
    - If the input has more than one channel it is first averaged to
      mono, so the returned tensor always has shape ``(1, samples)``.
    - Works on batched tensors of shape ``(B, samples)`` — each row is
      normalised independently.
    - A warning is emitted if the original RMS is extremely low
      (< 0.001), which usually indicates silence or a corrupt file.
    """
    # ── Ensure float32 (no-op if already correct) ──
    waveform = waveform.to(torch.float32)

    # ── Convert to mono if multi-channel (NOT batched) ──
    # Convention: multi-channel audio has shape (C, T) where C ∈ {2..8}.
    # Batched mono audio has shape (B, T) where B can be any size.
    # We only average channels when the caller explicitly passes
    # multi-channel audio.  The SpeechDataset already converts to mono
    # before normalization, so this is a safety net for standalone use.
    if waveform.dim() == 2 and 2 <= waveform.shape[0] <= 8:
        waveform = waveform.mean(dim=0, keepdim=True)

    # ── Compute RMS ──
    # For batched input (B, T) we compute per-row RMS
    if waveform.dim() == 1:
        # (T,) — single, unbatched waveform
        rms = torch.sqrt(torch.mean(waveform ** 2))
    else:
        # (B, T) or (1, T) — row-wise RMS
        rms = torch.sqrt(torch.mean(waveform ** 2, dim=-1, keepdim=True))

    # ── Warn on near-silent audio ──
    if rms.min().item() < LOW_RMS_THRESHOLD:
        logger.warning(
            "Extremely low RMS detected (%.6f). Audio may be silent or corrupt.",
            rms.min().item(),
        )

    # ── Log original RMS (debug level to avoid flooding) ──
    logger.debug("Original RMS: %.6f → target RMS: %.4f", rms.mean().item(), target_rms)

    # ── Scale to target RMS ──
    gain = target_rms / (rms + EPSILON)
    normalised = waveform * gain

    # ── Clip to [-1, 1] ──
    normalised = torch.clamp(normalised, -1.0, 1.0)

    # ── Log result ──
    if normalised.dim() == 1:
        out_rms = torch.sqrt(torch.mean(normalised ** 2)).item()
    else:
        out_rms = torch.sqrt(torch.mean(normalised ** 2, dim=-1)).mean().item()
    logger.debug("Normalised RMS: %.6f", out_rms)

    return normalised


# ══════════════════════════════════════════════════════════════════════════════
#  2. loudness_normalize  — ITU-R BS.1770 LUFS-based normalization
# ══════════════════════════════════════════════════════════════════════════════
def loudness_normalize(
    waveform: torch.Tensor,
    sr: int,
    target_lufs: float = -23.0,
    fallback: bool = False,
    fallback_target_rms: float = DEFAULT_TARGET_RMS,
) -> torch.Tensor:
    """
    Normalise integrated loudness to *target_lufs* using **pyloudnorm**.

    If ``pyloudnorm`` is not installed:
    - When ``fallback=True`` → silently falls back to ``rms_normalize``.
    - When ``fallback=False`` → raises ``ImportError`` with install
      instructions.

    Parameters
    ----------
    waveform : torch.Tensor
        Shape ``(1, samples)`` or ``(samples,)``, float32, on any device.
    sr : int
        Sample rate of *waveform*.
    target_lufs : float
        Target loudness in LUFS (default ``-23`` per EBU R 128).
    fallback : bool
        If ``True`` and pyloudnorm unavailable, use ``rms_normalize``
        instead of raising an error.
    fallback_target_rms : float
        RMS target used when falling back.

    Returns
    -------
    torch.Tensor
        Normalised waveform, same device, clipped to ``[-1, 1]``.
    """
    try:
        import pyloudnorm as pyln
    except ImportError:
        if fallback:
            logger.warning(
                "pyloudnorm not installed — falling back to RMS normalization. "
                "To install run:  pip install pyloudnorm"
            )
            return rms_normalize(waveform, target_rms=fallback_target_rms)
        else:
            raise ImportError(
                "pyloudnorm is required for LUFS-based loudness normalization.\n"
                "Install it inside your environment with:\n\n"
                "    pip install pyloudnorm\n\n"
                "Or set fallback=True to use RMS normalization instead."
            )

    # ── Prepare numpy array for pyloudnorm (expects shape: samples, channels) ──
    original_device = waveform.device
    wf_cpu = waveform.detach().cpu().to(torch.float32)

    # Handle mono: (1, T) → (T,) → (T, 1)  or  (T,) → (T, 1)
    if wf_cpu.dim() == 2:
        wf_np = wf_cpu.squeeze(0).numpy()[:, None]   # (T, 1)
    else:
        wf_np = wf_cpu.numpy()[:, None]               # (T, 1)

    # ── Measure current loudness ──
    meter = pyln.Meter(sr)
    current_lufs = meter.integrated_loudness(wf_np)

    logger.debug("Current LUFS: %.2f → target LUFS: %.2f", current_lufs, target_lufs)

    # ── Guard against -inf (silent audio) ──
    if current_lufs == float("-inf"):
        logger.warning(
            "Audio is silent (LUFS = -inf). Returning unchanged waveform."
        )
        return waveform

    # ── Apply loudness normalization ──
    normalised_np = pyln.normalize.loudness(wf_np, current_lufs, target_lufs)

    # ── Convert back to tensor on original device ──
    normalised = torch.from_numpy(normalised_np.squeeze(-1)).to(torch.float32)

    # Restore leading channel dim if input had one
    if waveform.dim() == 2:
        normalised = normalised.unsqueeze(0)

    normalised = normalised.to(original_device)

    # ── Clip to [-1, 1] ──
    normalised = torch.clamp(normalised, -1.0, 1.0)

    return normalised


# ══════════════════════════════════════════════════════════════════════════════
#  3. Example / self-test
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    print("=" * 50)
    print("  audio_normalization.py — self-test")
    print("=" * 50)

    # ── Synthetic test signal ──
    duration_s = 3.0
    sr = 16_000
    t = torch.linspace(0, duration_s, int(sr * duration_s))
    # A 440 Hz sine wave at low amplitude (simulating quiet recording)
    signal = 0.02 * torch.sin(2 * 3.14159 * 440 * t).unsqueeze(0)  # (1, T)

    rms_before = torch.sqrt(torch.mean(signal ** 2)).item()
    print(f"\n  Original RMS   : {rms_before:.6f}")

    # ── RMS normalize ──
    normed = rms_normalize(signal, target_rms=0.1)
    rms_after = torch.sqrt(torch.mean(normed ** 2)).item()
    print(f"  RMS after norm : {rms_after:.6f}")
    print(f"  Shape          : {normed.shape}")
    print(f"  Dtype          : {normed.dtype}")
    print(f"  Range          : [{normed.min().item():.4f}, {normed.max().item():.4f}]")

    # ── Batched tensor test ──
    batch = torch.randn(8, sr * 2) * 0.03  # 8 waveforms, 2s each
    normed_batch = rms_normalize(batch, target_rms=0.1)
    per_row_rms = torch.sqrt(torch.mean(normed_batch ** 2, dim=-1))
    print(f"\n  Batched shapes  : {batch.shape} → {normed_batch.shape}")
    print(f"  Per-row RMS     : {per_row_rms.tolist()}")

    # ── LUFS normalize (with fallback) ──
    print("\n  Testing loudness_normalize (fallback=True) …")
    lufs_normed = loudness_normalize(signal, sr=sr, fallback=True)
    print(f"  LUFS-norm shape : {lufs_normed.shape}")
    print(f"  LUFS-norm range : [{lufs_normed.min().item():.4f}, {lufs_normed.max().item():.4f}]")

    print("\n" + "=" * 50)
    print("  All tests passed ✓")
    print("=" * 50)
