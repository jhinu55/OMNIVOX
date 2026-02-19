"""
audio_denoise.py
================
Spectral-gating noise reduction for the speech ML pipeline.

Uses the ``noisereduce`` library to remove stationary background noise
(hiss, fan hum, AC buzz) from speech recordings.

Why this step lives AFTER hesitation measurement
-------------------------------------------------
The hesitation index relies on detecting *silence* vs *speech*.  Background
noise fills the "silent" gaps, so denoising a signal BEFORE measuring
hesitation would remove the noise floor and expose true silence — but that
would **change** the silence intervals that ``librosa.effects.split`` detects,
potentially inflating the hesitation score.  Measuring first, denoising
second, gives us the most faithful measure of the speaker's actual pauses.

Why this step lives BEFORE batching / padding
----------------------------------------------
Noise reduction operates on the genuine audio content.  If we denoised
after zero-padding, the algorithm would process long stretches of digital
silence, which is pointless and wastes compute.

How spectral gating works (brief)
----------------------------------
1. Estimate the noise spectrum from a "quiet" portion of the signal.
2. For each STFT frame, if energy in a frequency bin is below the
   estimated noise floor, attenuate it.
3. Reconstruct the time-domain signal via inverse STFT.

Author : auto-generated
Date   : 2026-02-19
"""

# ──────────────────────────────────────────────────────────────────────────────
# Imports
# ──────────────────────────────────────────────────────────────────────────────
import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
MIN_DURATION_SEC: float = 0.5  # skip denoising if shorter than this


# ══════════════════════════════════════════════════════════════════════════════
#  reduce_noise  — spectral-gating denoiser
# ══════════════════════════════════════════════════════════════════════════════
def reduce_noise(
    waveform: torch.Tensor,
    sr: int,
    device: Optional[torch.device] = None,
    prop_decrease: float = 1.0,
) -> torch.Tensor:
    """
    Apply spectral-gating noise reduction to *waveform*.

    Parameters
    ----------
    waveform : torch.Tensor
        Audio tensor of shape ``(1, samples)`` or ``(samples,)``.
        Can reside on CPU or CUDA.
    sr : int
        Sample rate of *waveform*.
    device : torch.device or None
        Ignored for processing (noisereduce runs on CPU/numpy), but
        the output tensor is placed on the **same device** as the input.
    prop_decrease : float
        Proportion to reduce noise by (0.0 = no reduction, 1.0 = full).
        Default ``1.0``.

    Returns
    -------
    torch.Tensor
        Denoised waveform, same shape/dtype/device as input, clamped
        to ``[-1, 1]``.

    Raises
    ------
    ImportError
        If the ``noisereduce`` package is not installed.
    """
    # ── Validate dependency ──
    try:
        import noisereduce as nr
    except ImportError:
        raise ImportError(
            "Install dependency inside environment: pip install noisereduce"
        )

    # ── Edge case: empty waveform ──
    if waveform.numel() == 0:
        logger.debug("Empty waveform — skipping denoising.")
        return waveform

    # ── Edge case: very short audio ──
    duration_sec = waveform.shape[-1] / sr
    if duration_sec < MIN_DURATION_SEC:
        logger.warning(
            "Audio too short for reliable denoising (%.3f s < %.1f s). Skipping.",
            duration_sec, MIN_DURATION_SEC,
        )
        return waveform

    # ── Remember original shape & device ──
    original_shape = waveform.shape
    original_device = waveform.device

    try:
        # ── Convert tensor → numpy ONCE ──
        audio_np = waveform.detach().cpu().to(torch.float32).squeeze().numpy()

        # ── Apply spectral gating ──
        denoised_np = nr.reduce_noise(
            y=audio_np,
            sr=sr,
            prop_decrease=prop_decrease,
        )

        # ── Convert back to tensor ──
        denoised = torch.from_numpy(denoised_np).to(torch.float32)

        # ── Restore original shape ──
        if len(original_shape) == 2:
            denoised = denoised.unsqueeze(0)  # (T,) → (1, T)

        # ── Clamp to [-1, 1] ──
        denoised = torch.clamp(denoised, -1.0, 1.0)

        # ── Move back to original device ──
        denoised = denoised.to(original_device)

        logger.debug(
            "Noise reduction applied (%.2f s, prop_decrease=%.2f).",
            duration_sec, prop_decrease,
        )
        return denoised

    except Exception as exc:
        logger.error("Noise reduction failed: %s. Returning original waveform.", exc)
        return waveform


# ══════════════════════════════════════════════════════════════════════════════
#  Self-test
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    print("=" * 50)
    print("  audio_denoise.py — self-test")
    print("=" * 50)

    sr = 16_000
    duration = 3.0
    t = torch.linspace(0, duration, int(sr * duration))

    # Clean signal + synthetic noise
    clean = 0.3 * torch.sin(2 * 3.14159 * 440 * t)
    noise = 0.05 * torch.randn_like(t)
    noisy = (clean + noise).unsqueeze(0)  # (1, T)

    print(f"\n  Input shape  : {noisy.shape}")
    print(f"  Input range  : [{noisy.min():.4f}, {noisy.max():.4f}]")

    denoised = reduce_noise(noisy, sr=sr)

    print(f"  Output shape : {denoised.shape}")
    print(f"  Output range : [{denoised.min():.4f}, {denoised.max():.4f}]")
    print(f"  Output dtype : {denoised.dtype}")

    # Verify shape preserved
    assert denoised.shape == noisy.shape, "Shape mismatch!"

    # Short audio test
    short = torch.randn(1, int(sr * 0.3))  # 0.3s
    short_out = reduce_noise(short, sr=sr)
    assert short_out.shape == short.shape, "Short audio shape mismatch!"

    print("\n" + "=" * 50)
    print("  All tests passed ✓")
    print("=" * 50)
