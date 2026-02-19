"""
speech_data_loader.py
=====================
Robust data-loading module for a speech ML pipeline (XLS-R / Wav2Vec2).

Reads a CSV with columns (dp_id, audio_url, nativity_status, language),
downloads audio files (with caching), resamples to 16 kHz mono float32,
and exposes a PyTorch Dataset + DataLoader interface.

Author : auto-generated
Date   : 2026-02-19
"""

# ──────────────────────────────────────────────────────────────────────────────
# Imports
# ──────────────────────────────────────────────────────────────────────────────
import os
import hashlib
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List

import numpy as np

import pandas as pd
import requests
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from audio_normalization import rms_normalize
from audio_denoise import reduce_noise

# ──────────────────────────────────────────────────────────────────────────────
# Logging configuration
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
TARGET_SAMPLE_RATE: int = 16_000   # Required by XLS-R / Wav2Vec2
DEFAULT_CACHE_DIR: str = "audio_cache"

# ── Chunking constants (Station 2) ──
CHUNK_DURATION_SEC: float = 10.0                          # 10-second window
CHUNK_SAMPLES: int = int(CHUNK_DURATION_SEC * TARGET_SAMPLE_RATE)  # 160 000
OVERLAP_SEC: float = 2.0                                  # 2-second overlap
STRIDE_SAMPLES: int = int((CHUNK_DURATION_SEC - OVERLAP_SEC) * TARGET_SAMPLE_RATE)  # 128 000
MIN_TAIL_SEC: float = 3.0                                  # tail-end rule
MIN_TAIL_SAMPLES: int = int(MIN_TAIL_SEC * TARGET_SAMPLE_RATE)     # 48 000


# ══════════════════════════════════════════════════════════════════════════════
#  Silero VAD  — neural speech / silence detector (cached singleton)
# ══════════════════════════════════════════════════════════════════════════════
_silero_model = None
_silero_utils = None


def _load_silero_vad():
    """Load Silero VAD model once and cache it at module level."""
    global _silero_model, _silero_utils
    if _silero_model is None:
        _silero_model, _silero_utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
        )
        logger.info("Silero VAD model loaded.")
    return _silero_model, _silero_utils


def get_speech_intervals(
    waveform: torch.Tensor,
    sr: int,
) -> List[Tuple[int, int]]:
    """
    Detect speech intervals using Silero VAD.

    Parameters
    ----------
    waveform : torch.Tensor
        Mono waveform, shape ``(1, T)`` or ``(T,)``, on CPU, at *sr* Hz.

    Returns
    -------
    list of (start, end) sample-index pairs.
    """
    model, utils = _load_silero_vad()
    get_speech_timestamps = utils[0]

    # Silero expects a 1-D float32 tensor on CPU
    wav = waveform.squeeze().cpu().to(torch.float32)

    timestamps = get_speech_timestamps(
        wav, model, sampling_rate=sr, return_seconds=False,
    )
    # timestamps = [{'start': int, 'end': int}, …]
    return [(ts["start"], ts["end"]) for ts in timestamps]


# ══════════════════════════════════════════════════════════════════════════════
#  1. download_audio  — fetch a remote file, cache by URL hash
# ══════════════════════════════════════════════════════════════════════════════
def download_audio(url: str, cache_dir: str = DEFAULT_CACHE_DIR) -> Optional[str]:
    """
    Download an audio file from *url* and store it in *cache_dir*.

    Caching strategy
    ----------------
    The filename on disk is the SHA-256 hex digest of the URL plus the
    original file extension.  If the file already exists, the download
    is skipped entirely.

    Parameters
    ----------
    url : str
        Remote URL **or** local file path.
    cache_dir : str
        Directory to store downloaded files.

    Returns
    -------
    str or None
        Absolute path to the cached file, or ``None`` on failure.
    """
    # ── If it's already a valid local path, return it directly ──
    if os.path.isfile(url):
        logger.debug("Local file detected: %s", url)
        return url

    # ── Build deterministic cache path ──
    os.makedirs(cache_dir, exist_ok=True)
    ext = os.path.splitext(url)[-1].lower()  # e.g. ".mp3", ".wav"
    if not ext:
        ext = ".wav"  # safe default
    url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()
    cache_path = os.path.join(cache_dir, f"{url_hash}{ext}")

    # ── Skip download if already cached ──
    if os.path.isfile(cache_path):
        logger.debug("Cache hit: %s", cache_path)
        return cache_path

    # ── Download with streaming to handle large files ──
    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()

        with open(cache_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        logger.debug("Downloaded %s → %s", url, cache_path)
        return cache_path

    except requests.RequestException as exc:
        logger.error("Download failed for %s: %s", url, exc)
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  2. load_audio  — load any audio file to (waveform, sr) tensor pair
# ══════════════════════════════════════════════════════════════════════════════
def load_audio(path: str) -> Optional[Tuple[torch.Tensor, int]]:
    """
    Load an audio file and return ``(waveform, sample_rate)``.

    Strategy
    --------
    1. Try **torchaudio** first (fastest, GPU-friendly).
    2. Fall back to **librosa** if torchaudio raises any exception
       (e.g. unsupported codec, corrupt header).

    Post-processing applied regardless of backend:
    - Convert to **mono** (mean across channels).
    - Ensure **float32** dtype in **[-1, 1]** range.

    Parameters
    ----------
    path : str
        Absolute or relative path to an audio file.

    Returns
    -------
    (torch.Tensor, int) or None
        Waveform tensor of shape ``(1, num_samples)`` and sample rate,
        or ``None`` on failure.
    """
    waveform: Optional[torch.Tensor] = None
    sample_rate: Optional[int] = None

    # ── Attempt 1: torchaudio ──
    try:
        waveform, sample_rate = torchaudio.load(path)
        logger.debug("torchaudio loaded %s  (sr=%d, channels=%d)",
                      path, sample_rate, waveform.shape[0])
    except Exception as exc:
        logger.warning("torchaudio failed on %s (%s). Falling back to librosa.",
                        path, exc)

    # ── Attempt 2: librosa (fallback) ──
    if waveform is None:
        try:
            import librosa  # lazy import — not needed if torchaudio succeeds
            np_waveform, sample_rate = librosa.load(path, sr=None, mono=False)
            # librosa returns numpy; convert to torch
            waveform = torch.from_numpy(np_waveform)
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)  # (samples,) → (1, samples)
            logger.debug("librosa loaded %s  (sr=%d)", path, sample_rate)
        except Exception as exc:
            logger.error("Both torchaudio and librosa failed on %s: %s", path, exc)
            return None

    # ── Convert to mono ──
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)  # (C, T) → (1, T)
        logger.debug("Converted to mono: %s", path)

    # ── Ensure float32 in [-1, 1] ──
    waveform = waveform.to(torch.float32)
    max_val = waveform.abs().max()
    if max_val > 1.0:
        waveform = waveform / max_val  # normalize to [-1, 1]

    return waveform, sample_rate


# ══════════════════════════════════════════════════════════════════════════════
#  3. resample_audio  — resample to target SR, optionally on GPU
# ══════════════════════════════════════════════════════════════════════════════
def resample_audio(
    waveform: torch.Tensor,
    orig_sr: int,
    target_sr: int = TARGET_SAMPLE_RATE,
    device: Optional[str] = None,
) -> torch.Tensor:
    """
    Resample *waveform* from *orig_sr* to *target_sr*.

    If ``orig_sr == target_sr`` the tensor is returned unchanged.
    Optionally moves the tensor to *device* (e.g. ``"cuda:0"``) for
    faster resampling on GPU, then moves the result back to CPU.

    Parameters
    ----------
    waveform : torch.Tensor
        Shape ``(1, num_samples)``.
    orig_sr : int
        Original sample rate.
    target_sr : int
        Desired sample rate (default 16 000).
    device : str or None
        PyTorch device string.  ``None`` → use ``cuda:0`` if available,
        else ``cpu``.

    Returns
    -------
    torch.Tensor
        Resampled waveform on CPU, shape ``(1, new_num_samples)``.
    """
    # ── Skip if already at target rate ──
    if orig_sr == target_sr:
        return waveform

    # ── Choose device ──
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # ── Build & run resampler ──
    resampler = torchaudio.transforms.Resample(
        orig_freq=orig_sr,
        new_freq=target_sr,
    ).to(device)

    waveform = waveform.to(device)
    resampled = resampler(waveform)

    # ── Always return on CPU (for DataLoader compatibility) ──
    return resampled.cpu()


# ══════════════════════════════════════════════════════════════════════════════
#  4. compute_hesitation_index  — silence analysis (MUST run pre-batch)
# ══════════════════════════════════════════════════════════════════════════════
def compute_hesitation_index(
    waveform: torch.Tensor,
    sr: int,
) -> float:
    """
    Compute a Hesitation Index from silence ratio using **Silero VAD**.

    .. warning:: THE PADDING TRAP

       This function **must** be called on the raw (unpadded) waveform
       inside ``__getitem__``, **before** the ``collate_fn`` pads all
       samples to equal length.  If you measure silence *after* padding,
       every sample in the batch will appear to contain large amounts of
       silence (the zero-padding), making the metric useless.

    The Hesitation Index is defined as::

        hesitation_index = silence_duration / total_duration

    A value of 0.0 means no silence (all speech); 1.0 means the file is
    entirely silent.

    Parameters
    ----------
    waveform : torch.Tensor
        Mono waveform, shape ``(1, T)`` or ``(T,)``, on CPU.
    sr : int
        Sample rate of *waveform*.

    Returns
    -------
    float
        Hesitation index in ``[0.0, 1.0]``.
    """
    # ── Edge case: empty waveform ──
    original_length = waveform.shape[-1]
    if original_length == 0:
        logger.warning("Empty waveform — hesitation_index = 1.0")
        return 1.0

    total_duration_sec = original_length / sr

    # ── Warn on very short audio ──
    if total_duration_sec < 0.4:
        logger.warning(
            "Very short audio (%.3f s). Hesitation metric may be unreliable.",
            total_duration_sec,
        )

    # ── Detect speech intervals with Silero VAD ──
    intervals = get_speech_intervals(waveform, sr)

    if len(intervals) == 0:
        logger.warning(
            "No speech intervals found (total=%.2fs). Treating as silent.",
            total_duration_sec,
        )
        return 1.0

    # ── Compute durations ──
    speech_samples = sum(end - start for start, end in intervals)
    speech_duration_sec = speech_samples / sr
    silence_duration_sec = total_duration_sec - speech_duration_sec

    hesitation_index = silence_duration_sec / total_duration_sec

    # ── Logging ──
    logger.debug(
        "Hesitation: total=%.2fs  speech=%.2fs  silence=%.2fs  index=%.4f",
        total_duration_sec, speech_duration_sec,
        silence_duration_sec, hesitation_index,
    )
    if hesitation_index > 0.80:
        logger.warning(
            "High silence ratio (%.1f%%). Audio may be mostly silent.",
            hesitation_index * 100,
        )

    return float(hesitation_index)


# ══════════════════════════════════════════════════════════════════════════════
#  5. SpeechDataset  — PyTorch Dataset class
# ══════════════════════════════════════════════════════════════════════════════
class SpeechDataset(Dataset):
    """
    PyTorch Dataset for the speech nativity classification pipeline.

    Each item yields
    ----------------
    ``(waveform, sample_rate, metadata)``

    - **waveform** : ``torch.Tensor`` of shape ``(1, T)`` at 16 kHz, mono,
      float32, normalised to [-1, 1].
    - **sample_rate** : ``int`` — always ``16000``.
    - **metadata** : ``dict`` with keys ``dp_id``, ``nativity_status``,
      ``language``, ``hesitation_index``.

    Pipeline order inside ``__getitem__``::

        Load → Resample → Normalize → **Measure Hesitation** → Denoise → Return

    .. important:: Hesitation is measured on the **raw** audio length,
       *before* the ``collate_fn`` pads waveforms to equal length.
       If you measured after padding, every sample would appear to
       contain silent padding → inflated / meaningless scores.

    .. note:: Denoising happens **after** hesitation measurement so that
       the noise floor doesn't mask true silence gaps.  It also happens
       **before** batching to avoid processing zero-padded regions.

    Failures (download / decode errors) return ``None`` and are filtered
    out in the custom ``collate_fn``.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file (columns: dp_id, audio_url, nativity_status,
        language).
    cache_dir : str
        Directory used for downloaded audio caching.
    target_sr : int
        Target sample rate.
    device : str or None
        Device for resampling (``None`` → auto-detect GPU).
    preload : bool
        If ``True``, download **all** files at init time with a progress
        bar.  If ``False``, files are downloaded lazily on first access.
    normalize : bool
        If ``True``, apply RMS volume normalization after resampling.
    target_rms : float
        Target RMS level when ``normalize=True`` (default ``0.1``).
    denoise : bool
        If ``True``, apply spectral-gating noise reduction after
        hesitation measurement.
    """

    def __init__(
        self,
        csv_path: str,
        cache_dir: str = DEFAULT_CACHE_DIR,
        target_sr: int = TARGET_SAMPLE_RATE,
        device: Optional[str] = None,
        preload: bool = True,
        normalize: bool = False,
        target_rms: float = 0.1,
        denoise: bool = False,
    ) -> None:
        super().__init__()

        # ── Read and validate CSV ──
        self.df = pd.read_csv(csv_path)
        required_cols = {"dp_id", "audio_url", "nativity_status", "language"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(f"CSV is missing columns: {missing}")

        self.cache_dir = cache_dir
        self.target_sr = target_sr
        self.device = device
        self.normalize = normalize
        self.target_rms = target_rms
        self.denoise = denoise

        logger.info(
            "SpeechDataset initialised — %d rows, normalize=%s, denoise=%s from %s",
            len(self.df), self.normalize, self.denoise, csv_path,
        )

        # ── Optional: pre-download everything with a progress bar ──
        if preload:
            self._preload_all()

    # ─────────────────────── internal helpers ────────────────────────

    def _preload_all(self) -> None:
        """Download every audio file up-front with a tqdm progress bar."""
        logger.info("Pre-downloading %d audio files …", len(self.df))
        success, fail = 0, 0

        for _, row in tqdm(
            self.df.iterrows(),
            total=len(self.df),
            desc="Downloading audio",
            unit="file",
        ):
            result = download_audio(row["audio_url"], self.cache_dir)
            if result is not None:
                success += 1
            else:
                fail += 1

        logger.info(
            "Pre-download complete — %d succeeded, %d failed.", success, fail
        )

    # ─────────────────────── Dataset interface ───────────────────────

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Optional[List[Dict[str, Any]]]:
        """
        Fetch a single sample and return a **list of chunk dicts**.

        Pipeline inside ``__getitem__``::

            Load → Resample → Normalize → Hesitation → Denoise
                 → VAD Strip → Sliding-Window Chunk → Return

        Each chunk dict contains:

        - ``'chunk'``    : ``torch.Tensor`` of shape ``(1, 160000)``
        - ``'metadata'`` : ``dict`` with ``dp_id``, ``nativity_status``,
          ``language``, ``hesitation_index``.

        Returns ``None`` on any failure so the collate function can
        filter it out without crashing the DataLoader.
        """
        row = self.df.iloc[idx]

        # ── Metadata dict ──
        metadata: Dict[str, Any] = {
            "dp_id": row["dp_id"],
            "nativity_status": row["nativity_status"],
            "language": row["language"],
        }

        # ── Step 1: download (or locate cached file) ──
        local_path = download_audio(row["audio_url"], self.cache_dir)
        if local_path is None:
            logger.warning("Skipping dp_id=%s — download failed.", row["dp_id"])
            return None

        # ── Step 2: load audio ──
        result = load_audio(local_path)
        if result is None:
            logger.warning("Skipping dp_id=%s — audio load failed.", row["dp_id"])
            return None

        waveform, orig_sr = result

        # ── Step 3: resample to target SR ──
        try:
            waveform = resample_audio(
                waveform, orig_sr, self.target_sr, self.device
            )
        except Exception as exc:
            logger.error(
                "Resampling failed for dp_id=%s: %s", row["dp_id"], exc
            )
            return None

        # ── Step 4: optional RMS normalization ──
        if self.normalize:
            try:
                waveform = rms_normalize(waveform, target_rms=self.target_rms)
            except Exception as exc:
                logger.error(
                    "Normalization failed for dp_id=%s: %s", row["dp_id"], exc
                )
                return None

        # ── Step 5: compute hesitation index (BEFORE padding / batching) ──
        # This is the critical "measure first" step.  The waveform still
        # has its true length here; once collate_fn pads it, silence
        # metrics would be corrupted by the zero-padding.
        try:
            hesitation_index = compute_hesitation_index(
                waveform, self.target_sr
            )
        except Exception as exc:
            logger.error(
                "Hesitation computation failed for dp_id=%s: %s",
                row["dp_id"], exc,
            )
            hesitation_index = -1.0  # sentinel: analysis failed

        metadata["hesitation_index"] = hesitation_index

        # ── Step 6: optional noise reduction (AFTER hesitation, BEFORE batch) ──
        # Denoising removes background hiss.  We do it after hesitation so
        # the noise floor doesn't mask real silence gaps.  We do it before
        # batching so we don't waste compute on zero-padded regions.
        if self.denoise:
            try:
                waveform = reduce_noise(waveform, sr=self.target_sr)
            except Exception as exc:
                logger.error(
                    "Denoising failed for dp_id=%s: %s", row["dp_id"], exc
                )
                # non-fatal: continue with un-denoised waveform

        # ════════════════════════════════════════════════════════════════
        #  Station 1: VAD Surgical Strip  (Silero VAD)
        #  ────────────────────────────────────────────────────────────────
        #  Use Silero neural VAD to detect speech segments, then
        #  concatenate them into a single continuous speech tensor
        #  with all dead air removed.
        # ════════════════════════════════════════════════════════════════
        audio_1d = waveform.squeeze(0)  # (1, T) → (T,)

        intervals = get_speech_intervals(waveform, self.target_sr)

        if len(intervals) == 0:
            logger.warning(
                "dp_id=%s: no speech detected by Silero VAD. Skipping.",
                row["dp_id"],
            )
            return None

        # Concatenate only the speech segments → 1-D tensor
        speech_parts = [audio_1d[s:e] for s, e in intervals]
        speech_tensor = torch.cat(speech_parts, dim=0)  # (S,)

        logger.debug(
            "dp_id=%s: VAD stripped %d → %d samples (%.1f%% kept)",
            row["dp_id"], audio_1d.shape[0], speech_tensor.shape[0],
            100.0 * speech_tensor.shape[0] / max(audio_1d.shape[0], 1),
        )

        # ════════════════════════════════════════════════════════════════
        #  Station 2: Sliding Window Chunking
        #  ────────────────────────────────────────────────────────────────
        #  Window : 10 s (160 000 samples)
        #  Stride :  8 s (128 000 samples)  →  2 s overlap
        #  Tail   : drop if < 3 s, else zero-pad to 160 000
        # ════════════════════════════════════════════════════════════════
        total_samples = speech_tensor.shape[0]
        chunks: List[Dict[str, Any]] = []

        offset = 0
        while offset < total_samples:
            end = offset + CHUNK_SAMPLES

            if end <= total_samples:
                # Full 10-second chunk
                chunk = speech_tensor[offset:end].unsqueeze(0)  # (1, 160000)
            else:
                # Tail segment
                remainder = total_samples - offset
                if remainder < MIN_TAIL_SAMPLES:
                    # Too short (≤3 s) → drop
                    logger.debug(
                        "dp_id=%s: dropped tail chunk (%d samples, %.2f s)",
                        row["dp_id"], remainder, remainder / self.target_sr,
                    )
                    break
                # Pad tail to exactly 160 000 samples
                tail = speech_tensor[offset:total_samples]
                pad_amount = CHUNK_SAMPLES - remainder
                chunk = torch.nn.functional.pad(
                    tail.unsqueeze(0), (0, pad_amount)
                )  # (1, 160000)

            chunks.append({
                "chunk": chunk.to(torch.float32),
                "metadata": dict(metadata),  # copy per chunk
            })
            offset += STRIDE_SAMPLES

        if len(chunks) == 0:
            logger.warning(
                "dp_id=%s: speech too short after VAD strip (%d samples). Skipping.",
                row["dp_id"], total_samples,
            )
            return None

        logger.debug(
            "dp_id=%s: produced %d chunks from %d speech samples",
            row["dp_id"], len(chunks), total_samples,
        )

        return chunks


# ══════════════════════════════════════════════════════════════════════════════
#  6. collate_fn  — flatten chunk lists & stack into dense batch
# ══════════════════════════════════════════════════════════════════════════════
def speech_collate_fn(
    batch: List[Optional[List[Dict[str, Any]]]],
) -> Optional[Tuple[torch.Tensor, List[Dict[str, Any]]]]:
    """
    Custom collate function for the chunked ``SpeechDataset``.

    Each item from ``__getitem__`` is a **list** of chunk dicts (one
    file → N chunks).  The DataLoader therefore passes a list-of-lists.

    This function:

    1. Filters out ``None`` entries (failed files).
    2. Flattens the list-of-lists into a single flat list of chunk dicts.
    3. Stacks the chunk tensors into a dense batch of shape
       ``(Total_Chunks, 160 000)``.

    Returns
    -------
    ``(chunk_batch, metadata_list)`` or ``None`` if the entire batch failed.

    ``chunk_batch`` has shape ``(N, 160000)`` where N is the total number
    of chunks across all files in the mini-batch.
    """
    # ── Remove failed samples ──
    valid = [item for item in batch if item is not None]
    if len(valid) == 0:
        return None

    # ── Flatten list-of-lists → flat list of chunk dicts ──
    flat: List[Dict[str, Any]] = []
    for chunk_list in valid:
        flat.extend(chunk_list)

    if len(flat) == 0:
        return None

    # ── Stack chunk tensors → (Total_Chunks, 160000) ──
    chunk_tensors = [d["chunk"].squeeze(0) for d in flat]  # each (160000,)
    chunk_batch = torch.stack(chunk_tensors, dim=0)        # (N, 160000)

    metadata_list = [d["metadata"] for d in flat]

    return chunk_batch, metadata_list


# ══════════════════════════════════════════════════════════════════════════════
#  7. Example usage  — run with: python speech_data_loader.py
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # ── Configuration ──
    CSV_PATH = "TrainingDataset.csv"        # path to the training CSV
    CACHE_DIR = "audio_cache"               # where downloaded files are stored
    BATCH_SIZE = 4                          # files per mini-batch
    NUM_WORKERS = 0                         # 0 = main-process loading (safest)

    # ── Device info ──
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    # ── Create Dataset (with normalization + denoising enabled) ──
    dataset = SpeechDataset(
        csv_path=CSV_PATH,
        cache_dir=CACHE_DIR,
        target_sr=TARGET_SAMPLE_RATE,
        device=device,
        preload=True,               # download all files up-front
        normalize=True,             # apply RMS volume normalization
        target_rms=0.1,             # target RMS level
        denoise=True,               # apply spectral-gating noise reduction
    )

    # ── Create DataLoader ──
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=speech_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    # ── Iterate one batch to verify chunking ──
    logger.info("Loading first batch from DataLoader …")
    for batch in dataloader:
        if batch is None:
            logger.warning("Empty batch (all items failed). Trying next …")
            continue

        chunk_batch, metadata = batch

        print("\n" + "=" * 78)
        print("  CHUNKED BATCH SUMMARY")
        print("=" * 78)
        print(f"  Chunk batch shape     : {chunk_batch.shape}")
        print(f"  Total chunks in batch : {chunk_batch.shape[0]}")
        print(f"  Chunk length (samples): {chunk_batch.shape[1]}")
        print(f"  Chunk length (sec)    : {chunk_batch.shape[1] / TARGET_SAMPLE_RATE:.1f}")
        print("-" * 78)

        # Group chunks by dp_id for display
        seen: Dict[Any, int] = {}
        for i, meta in enumerate(metadata):
            dp = meta["dp_id"]
            if dp not in seen:
                seen[dp] = 0
            seen[dp] += 1

        for dp_id, count in seen.items():
            # Find the first metadata for this dp_id
            m = next(m for m in metadata if m["dp_id"] == dp_id)
            print(
                f"  dp_id={dp_id:>4}  "
                f"nativity={m['nativity_status']:<11s}  "
                f"lang={m['language']:<12s}  "
                f"hesitation={m['hesitation_index']:.4f}  "
                f"chunks={count}"
            )
        print("=" * 78 + "\n")

        break  # only show the first batch as a demo

    logger.info("Done. Dataset has %d samples total.", len(dataset))
