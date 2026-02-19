"""
test_b_physics_audit.py
========================
Test B: Acoustic Signature Audit.

Runs the full DataLoader through AcousticPhysicsEngine on cuda:1,
extracts all 44 features per chunk, and:
  1. Saves ALL features + metadata → physics_features_output.csv
  2. Prints Spectral Centroid + ZCR grouped by nativity (the quick audit)
  3. Saves Acoustic_Audit_Results.csv

Usage:
    python test_b_physics_audit.py
"""

import logging
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader

from speech_data_loader import (
    SpeechDataset,
    speech_collate_fn,
    TARGET_SAMPLE_RATE,
)
from acoustic_physics_engine import AcousticPhysicsEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Feature column names (must match AcousticPhysicsEngine output order) ──
FEATURE_NAMES = (
    [f"mfcc_mean_{i}" for i in range(20)]
    + [f"mfcc_std_{i}" for i in range(20)]
    + ["centroid_mean", "centroid_std", "zcr_mean", "rms_mean"]
)
assert len(FEATURE_NAMES) == 44


def main() -> None:
    # ── Configuration ──
    CSV_PATH = "TrainingDataset.csv"
    CACHE_DIR = "audio_cache"
    BATCH_SIZE = 4          # files per mini-batch
    NUM_WORKERS = 0
    DEVICE_DATA = "cuda:0"  # DataLoader device (resampling)
    DEVICE_ENGINE = "cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0"

    logger.info("DataLoader device: %s  |  Engine device: %s", DEVICE_DATA, DEVICE_ENGINE)

    # ── Dataset + DataLoader ──
    dataset = SpeechDataset(
        csv_path=CSV_PATH,
        cache_dir=CACHE_DIR,
        target_sr=TARGET_SAMPLE_RATE,
        device=DEVICE_DATA,
        preload=True,
        normalize=True,
        target_rms=0.1,
        denoise=True,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,        # deterministic order for audit
        num_workers=NUM_WORKERS,
        collate_fn=speech_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    # ── AcousticPhysicsEngine on GPU ──
    engine = AcousticPhysicsEngine(device=DEVICE_ENGINE)
    engine.eval()

    # ── Run full epoch ──
    results = []
    logger.info("Running Acoustic Signature Audit on %s ...", DEVICE_ENGINE)

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Physics extraction"):
            if batch is None:
                continue

            chunk_batch, metadata_list = batch

            # Move audio chunks to engine device
            chunks_gpu = chunk_batch.to(DEVICE_ENGINE)

            # Extract 44 physical features → (N, 44)
            physics_vector = engine(chunks_gpu)

            # Move to CPU for logging
            physics_cpu = physics_vector.cpu().numpy()

            # Record one row per chunk
            for i, meta in enumerate(metadata_list):
                row = {
                    "dp_id": meta["dp_id"],
                    "nativity_status": meta["nativity_status"],
                }
                for j, name in enumerate(FEATURE_NAMES):
                    row[name] = float(physics_cpu[i, j])
                results.append(row)

    # ── Save full feature CSV ──
    df = pd.DataFrame(results)
    df.to_csv("physics_features_output.csv", index=False)
    logger.info(
        "Saved %d chunks × %d features → physics_features_output.csv",
        len(df), 44,
    )

    # ── Acoustic Audit: Centroid + ZCR by nativity ──
    # Group by speaker first (avoid talkative speaker skew), then by nativity
    speaker_df = (
        df.groupby(["dp_id", "nativity_status"])[["centroid_mean", "zcr_mean"]]
        .mean()
        .reset_index()
    )
    audit = (
        speaker_df.groupby("nativity_status")[["centroid_mean", "zcr_mean"]]
        .agg(["mean", "std"])
    )

    print("\n" + "=" * 60)
    print("  TEST B: ACOUSTIC SIGNATURE AUDIT")
    print("=" * 60)

    for nativity in ["Native", "Non-Native"]:
        if nativity in audit.index:
            cm = audit.loc[nativity, ("centroid_mean", "mean")]
            cs = audit.loc[nativity, ("centroid_mean", "std")]
            zm = audit.loc[nativity, ("zcr_mean", "mean")]
            zs = audit.loc[nativity, ("zcr_mean", "std")]
            print(f"  {nativity:>12s}:")
            print(f"    Spectral Centroid = {cm:.2f} ± {cs:.2f} Hz")
            print(f"    Zero-Crossing Rate = {zm:.4f} ± {zs:.4f}")

    print("=" * 60 + "\n")

    # Save audit summary
    audit_flat = speaker_df.groupby("nativity_status")[["centroid_mean", "zcr_mean"]].mean()
    audit_flat.to_csv("Acoustic_Audit_Results.csv")
    logger.info("Saved → Acoustic_Audit_Results.csv")


if __name__ == "__main__":
    main()
