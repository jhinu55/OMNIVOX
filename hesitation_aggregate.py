"""
hesitation_aggregate.py
========================
Compute per-file hesitation indices, then aggregate by nativity_status.

This script runs Steps 1–6 of the pipeline (Download → Load → Resample →
Normalize → Hesitation) WITHOUT chunking, collecting one hesitation_index
per dp_id.  Then it groups by Native / Non-Native and prints stats.

Usage:
    python hesitation_aggregate.py
"""

import logging
import pandas as pd
import torch
from tqdm import tqdm

from speech_data_loader import (
    download_audio,
    load_audio,
    resample_audio,
    compute_hesitation_index,
    TARGET_SAMPLE_RATE,
    DEFAULT_CACHE_DIR,
)
from audio_normalization import rms_normalize

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    CSV_PATH = "TrainingDataset.csv"
    CACHE_DIR = DEFAULT_CACHE_DIR
    TARGET_SR = TARGET_SAMPLE_RATE
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(CSV_PATH)
    logger.info("Loaded %d rows from %s", len(df), CSV_PATH)

    results = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Computing hesitation"):
        dp_id = row["dp_id"]
        nativity = row["nativity_status"]

        # Download
        path = download_audio(row["audio_url"], CACHE_DIR)
        if path is None:
            logger.warning("dp_id=%s: download failed, skipping.", dp_id)
            continue

        # Load
        loaded = load_audio(path)
        if loaded is None:
            logger.warning("dp_id=%s: load failed, skipping.", dp_id)
            continue
        waveform, orig_sr = loaded

        # Resample
        waveform = resample_audio(waveform, orig_sr, TARGET_SR, device)

        # Normalize
        waveform = rms_normalize(waveform, target_rms=0.1)

        # Hesitation index
        try:
            hi = compute_hesitation_index(waveform, TARGET_SR)
        except Exception as exc:
            logger.warning("dp_id=%s: hesitation failed (%s), skipping.", dp_id, exc)
            continue

        results.append({
            "dp_id": dp_id,
            "nativity_status": nativity,
            "language": row["language"],
            "hesitation_index": hi,
        })

    # ── Individual results ──
    results_df = pd.DataFrame(results)
    results_df.to_csv("Hesitation_Individual_Results.csv", index=False)
    logger.info("Saved individual results → Hesitation_Individual_Results.csv")

    # ── Aggregate by nativity ──
    summary_df = results_df.groupby("nativity_status").agg(
        total_speakers=("dp_id", "count"),
        avg_hesitation=("hesitation_index", "mean"),
        std_hesitation=("hesitation_index", "std"),
    ).reset_index()

    summary_df["avg_hesitation_pct"] = (
        (summary_df["avg_hesitation"] * 100).round(2).astype(str) + "%"
    )

    print("\n=== TEST A: FLUENCY GAP RESULTS ===")
    print(summary_df.to_string(index=False))
    print("===================================\n")

    summary_df.to_csv("Hesitation_Aggregate_Results.csv", index=False)
    logger.info("Saved aggregate results → Hesitation_Aggregate_Results.csv")


if __name__ == "__main__":
    main()
