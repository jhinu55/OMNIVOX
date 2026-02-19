"""
acoustic_physics_engine.py
===========================
Branch A: Pure-PyTorch acoustic feature extractor.

Extracts a flat vector of physical acoustic features from raw 16 kHz
waveforms **entirely on GPU** — no numpy, no librosa.

Input  : (N, 160000)  — batched 10-second chunks on cuda:1
Output : (N, 44)      — feature vector per chunk

Feature breakdown (44 total):
    MFCC mean ×20  + MFCC std ×20  = 40
    Spectral Centroid mean ×1 + std ×1 = 2
    Zero-Crossing Rate ×1              = 1
    RMS Energy ×1                      = 1

CRITICAL DESIGN CONSTRAINTS:
    TRAP 1  — No librosa / numpy.  All ops pure PyTorch + torchaudio.
    TRAP 2  — eps guards before every log / sqrt / division.
    TRAP 3  — No flatten on time axis.  Statistical functionals only.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchaudio

import logging

logger = logging.getLogger(__name__)


class AcousticPhysicsEngine(nn.Module):
    """
    GPU-resident acoustic feature extractor (Branch A).

    Parameters
    ----------
    sample_rate : int
        Expected sample rate of input waveforms (default 16 000).
    n_mfcc : int
        Number of MFCC coefficients (default 20).
    n_fft : int
        FFT window size (default 400 = 25 ms at 16 kHz).
    hop_length : int
        Hop between FFT frames (default 160 = 10 ms at 16 kHz).
    n_mels : int
        Number of mel filter-banks for MFCC (default 128).
    device : str
        Target device.  All transforms + buffers live here.
    """

    NUM_FEATURES: int = 44

    def __init__(
        self,
        sample_rate: int = 16_000,
        n_mfcc: int = 20,
        n_fft: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        device: str = "cuda:1",
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.eps = 1e-8

        # ── MFCC transform (MelSpectrogram → AmplitudeToDB → DCT) ──
        # AmplitudeToDB internally clamps with amin=1e-10, so log is safe.
        self.mfcc = torchaudio.transforms.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            melkwargs={
                "n_fft": n_fft,
                "hop_length": hop_length,
                "n_mels": n_mels,
                "power": 2.0,
            },
        )

        # ── Spectrogram for manual spectral centroid computation ──
        # We compute centroid ourselves to inject epsilon in the
        # denominator and avoid NaN from silent frames.
        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=n_fft,
            hop_length=hop_length,
            power=1.0,  # magnitude (not power) spectrogram
        )

        # ── Pre-compute frequency bin centres as a persistent buffer ──
        # register_buffer → moves with .to(device) automatically
        n_freqs = n_fft // 2 + 1  # 201 for n_fft=400
        freqs = torch.linspace(0, sample_rate / 2.0, n_freqs)
        self.register_buffer("freq_bins", freqs)  # (F,)

        # ── Move everything to target device ──
        self.to(device)
        logger.info(
            "AcousticPhysicsEngine initialised on %s — %d output features",
            device, self.NUM_FEATURES,
        )

    # ─────────────────────── internal helpers ───────────────────────

    def _spectral_centroid(self, waveforms: torch.Tensor) -> torch.Tensor:
        """
        Spectral centroid per frame (Hz).

            centroid_f = Σ(freq × |S(freq)|) / Σ(|S(freq)|)

        Shape: (N, T_frames)
        """
        mag = self.spectrogram(waveforms)           # (N, F, T)
        freqs = self.freq_bins.unsqueeze(0).unsqueeze(-1)  # (1, F, 1)

        numerator   = (freqs * mag).sum(dim=1)       # (N, T)
        denominator = mag.sum(dim=1) + self.eps       # (N, T)  ← TRAP 2

        return numerator / denominator                # (N, T)

    def _zero_crossing_rate(self, waveforms: torch.Tensor) -> torch.Tensor:
        """
        Zero-crossing rate: fraction of consecutive sign-changes.

        Shape: (N, 1)
        """
        signs = torch.sign(waveforms)                           # (N, T)
        crossings = torch.abs(signs[:, 1:] - signs[:, :-1])     # 0 or 2
        zcr = crossings.mean(dim=-1, keepdim=True) * 0.5        # (N, 1)
        return zcr

    def _rms_energy(self, waveforms: torch.Tensor) -> torch.Tensor:
        """
        Root Mean Square energy.

        Shape: (N, 1)
        """
        return torch.sqrt(
            torch.mean(waveforms.square(), dim=-1, keepdim=True) + self.eps
        )  # ← TRAP 2: eps inside sqrt

    # ─────────────────────── forward pass ───────────────────────

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        """
        Extract acoustic features from raw waveforms.

        Parameters
        ----------
        waveforms : torch.Tensor
            Batched audio of shape ``(N, 160000)`` on ``cuda:1``.

        Returns
        -------
        torch.Tensor
            Feature vector of shape ``(N, 44)`` on the same device.
        """
        # ── 1. MFCCs ─────────────────────────────────────────────
        mfcc = self.mfcc(waveforms)  # (N, n_mfcc, T_frames)

        # TRAP 2: guard against any NaN/Inf from internal log-mel
        mfcc = torch.nan_to_num(mfcc, nan=0.0, posinf=0.0, neginf=0.0)

        # TRAP 3: statistical functionals over time (dim=-1), NOT flatten
        mfcc_mean = mfcc.mean(dim=-1)                         # (N, 20)
        mfcc_std  = mfcc.std(dim=-1).clamp(min=self.eps)      # (N, 20)

        # ── 2. Spectral Centroid ─────────────────────────────────
        centroid = self._spectral_centroid(waveforms)          # (N, T)
        centroid_mean = centroid.mean(dim=-1, keepdim=True)    # (N, 1)
        centroid_std  = centroid.std(dim=-1, keepdim=True).clamp(min=self.eps)  # (N, 1)

        # ── 3. Zero-Crossing Rate ────────────────────────────────
        zcr = self._zero_crossing_rate(waveforms)              # (N, 1)

        # ── 4. RMS Energy ────────────────────────────────────────
        rms = self._rms_energy(waveforms)                      # (N, 1)

        # ── Concatenate → (N, 44) ────────────────────────────────
        features = torch.cat([
            mfcc_mean,       # 20
            mfcc_std,        # 20
            centroid_mean,   #  1
            centroid_std,    #  1
            zcr,             #  1
            rms,             #  1
        ], dim=-1)

        return features


# ══════════════════════════════════════════════════════════════════════════════
#  Self-test — run with: python acoustic_physics_engine.py
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Use whatever CUDA device is available for self-test
    if torch.cuda.device_count() >= 2:
        device = "cuda:1"
    elif torch.cuda.is_available():
        device = "cuda:0"
    else:
        device = "cpu"

    print("=" * 60)
    print("  AcousticPhysicsEngine — self-test")
    print("=" * 60)
    print(f"  Device: {device}")

    engine = AcousticPhysicsEngine(device=device)

    # ── Test 1: Normal batch ──
    batch = torch.randn(8, 160_000, device=device)
    out = engine(batch)
    print(f"\n  [Test 1] Normal batch")
    print(f"  Input  : {batch.shape}")
    print(f"  Output : {out.shape}")
    print(f"  NaN?   : {torch.isnan(out).any().item()}")
    print(f"  Inf?   : {torch.isinf(out).any().item()}")
    print(f"  Range  : [{out.min().item():.4f}, {out.max().item():.4f}]")
    assert out.shape == (8, 44), f"Expected (8, 44), got {out.shape}"
    assert not torch.isnan(out).any(), "NaN detected!"
    assert not torch.isinf(out).any(), "Inf detected!"

    # ── Test 2: Silent batch (all zeros → TRAP 2 stress test) ──
    silent = torch.zeros(4, 160_000, device=device)
    out_s = engine(silent)
    print(f"\n  [Test 2] Silent batch (all zeros)")
    print(f"  Output : {out_s.shape}")
    print(f"  NaN?   : {torch.isnan(out_s).any().item()}")
    print(f"  Inf?   : {torch.isinf(out_s).any().item()}")
    assert not torch.isnan(out_s).any(), "NaN on silent input!"
    assert not torch.isinf(out_s).any(), "Inf on silent input!"

    # ── Test 3: Single sample ──
    single = torch.randn(1, 160_000, device=device)
    out_1 = engine(single)
    print(f"\n  [Test 3] Single sample")
    print(f"  Output : {out_1.shape}")
    assert out_1.shape == (1, 44)

    # ── Test 4: Gradient flow ──
    x = torch.randn(2, 160_000, device=device, requires_grad=True)
    y = engine(x)
    loss = y.sum()
    loss.backward()
    grad_ok = x.grad is not None and not torch.isnan(x.grad).any()
    print(f"\n  [Test 4] Gradient flow")
    print(f"  Grad exists : {x.grad is not None}")
    print(f"  Grad NaN?   : {torch.isnan(x.grad).any().item() if x.grad is not None else 'N/A'}")
    assert grad_ok, "Gradient flow broken!"

    # ── Feature breakdown ──
    print(f"\n  {'─' * 50}")
    print(f"  Feature breakdown for sample [0]:")
    print(f"    MFCC means  [0:20]  : {out[0, :20].tolist()[:5]} ...")
    print(f"    MFCC stds   [20:40] : {out[0, 20:40].tolist()[:5]} ...")
    print(f"    Centroid mean [40]  : {out[0, 40].item():.2f} Hz")
    print(f"    Centroid std  [41]  : {out[0, 41].item():.2f}")
    print(f"    ZCR           [42]  : {out[0, 42].item():.4f}")
    print(f"    RMS           [43]  : {out[0, 43].item():.4f}")

    print(f"\n{'=' * 60}")
    print(f"  All tests passed ✓")
    print(f"{'=' * 60}")
