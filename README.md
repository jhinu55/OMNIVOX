# OMNIVOX

**Physics-Based Acoustic Fluency Analysis for Arabic Speech — Native vs Non-Native Classification Using GPU-Accelerated Feature Extraction and Neural VAD**

---

## Abstract

OMNIVOX is a research pipeline that classifies **Native vs Non-Native Arabic speakers** using only raw acoustic signal properties — **no transcription, no language model, no text**. The system processes speech recordings through a 10-stage GPU-accelerated pipeline, extracts **44 physics-based acoustic features**, and computes a **Hesitation Index** via Silero VAD (neural voice activity detection).

The core hypothesis is that fluency differences between native and non-native speakers manifest as measurable acoustic signatures — pauses, spectral characteristics, and energy patterns — that are **language-agnostic and universally detectable** without understanding the spoken content.

### Key Findings

- **Non-native speakers exhibit 22.1% more hesitation** than native speakers (20.48% vs 16.77% silence ratio)
- **Native speakers produce brighter speech** with higher spectral centroid (1403.0 Hz vs 1361.3 Hz)
- **MFCC coefficients dominate predictive power** — the top 5 features are all cepstral, driven by vocal tract shape differences
- Random Forest classifier achieves separation using **only acoustic physics**, with `mfcc_mean_4` as the single most important feature (4.93% Gini importance)

---

## Dataset

| Property | Value |
|---|---|
| **Total speakers** | 160 |
| **Native speakers** | 114 (71.3%) |
| **Non-Native speakers** | 46 (28.7%) |
| **Dialects** | Arabic_SA, Arabic_QA, Arabic_AE, Arabic_KW |
| **Audio format** | MP3 / WAV / AAC (variable bitrate) |
| **Source** | CloudFront-hosted speech recordings |

**Dialect distribution across 4 Arabic regions:**
- **SA** (Saudi Arabia) — largest group
- **QA** (Qatar)
- **AE** (UAE)
- **KW** (Kuwait)

---

## Processing Pipeline

```
                        ┌─────────────────────────────────────────┐
                        │         OMNIVOX PIPELINE                │
                        └─────────────────────────────────────────┘

    CSV manifest ──────► 1. DOWNLOAD          SHA-256 cached to ./audio_cache/
         │
         ▼
    Raw audio ─────────► 2. LOAD              torchaudio (primary) → librosa (fallback)
         │
         ▼
    Multi-channel ─────► 3. MONO CONVERT      Stereo → mono, float32 [-1, 1]
         │
         ▼
    Variable SR ───────► 4. RESAMPLE          GPU-accelerated to 16 kHz
         │
         ▼
    Uneven volume ─────► 5. RMS NORMALIZE     Target RMS = 0.1, clamp [-1, 1]
         │
         ▼
    Full waveform ─────► 6. HESITATION INDEX  Silero VAD: silence_duration / total_duration
         │                                    ⚠ Measured BEFORE denoising to preserve
         ▼                                      original silence intervals
    Noisy signal ──────► 7. DENOISE           Spectral gating via noisereduce
         │
         ▼
    Dead air ──────────► 8. VAD STRIP         Silero VAD surgical strip — remove silence
         │
         ▼
    Long recordings ───► 9. CHUNK             10s windows, 8s stride, 2s overlap
         │                                    Tail < 3s → drop, ≥ 3s → zero-pad
         ▼
    Batched chunks ────► 10. COLLATE          torch.stack → (N, 160000) float32
```

**Output per batch:**

| Field | Shape | Description |
|---|---|---|
| `chunk_batch` | `(N, 160000)` | Stacked 10-second waveform chunks |
| `metadata` | `list[dict]` | `{dp_id, nativity_status, language, hesitation_index}` |

---

## Acoustic Feature Extraction

The `AcousticPhysicsEngine` is a pure-PyTorch `nn.Module` that runs **entirely on GPU** — no numpy, no librosa at inference time.

### 44-Dimensional Feature Vector

| Feature Group | Count | Description |
|---|---|---|
| MFCC Means | 20 | Mean of 20 Mel-frequency cepstral coefficients (vocal tract shape) |
| MFCC Stds | 20 | Standard deviation of 20 MFCCs (articulation variability) |
| Spectral Centroid | 2 | Mean + Std — perceptual "brightness" of speech (Hz) |
| Zero-Crossing Rate | 1 | Fraction of consecutive sign changes (voicing indicator) |
| RMS Energy | 1 | Root mean square amplitude (loudness/projection) |

---

## Results

### Test A — Hesitation Index (Fluency Gap)

The hesitation index measures the proportion of silence in a recording, detected by Silero VAD on the full (unpadded) waveform.

| Group | n | Avg Hesitation | Std | Interpretation |
|---|---|---|---|---|
| **Native** | 114 | **16.77%** | ±6.36% | Less pausing — more fluent, continuous delivery |
| **Non-Native** | 46 | **20.48%** | ±11.86% | More hesitation pauses, higher variance |

**Key observations:**
- Non-native speakers show **+3.71 percentage points** more hesitation (a 22.1% relative increase)
- Non-native speakers also exhibit **1.86× higher standard deviation**, indicating more inconsistent fluency across individuals
- The wider spread in non-native data reflects varying proficiency levels within the group

### Test B — Acoustic Signature Audit

Per-speaker averages of spectral centroid and zero-crossing rate, grouped by nativity:

| Metric | Native | Non-Native | Delta |
|---|---|---|---|
| **Spectral Centroid** | 1403.0 Hz | 1361.3 Hz | −41.7 Hz (−3.0%) |
| **Zero-Crossing Rate** | 0.1459 | 0.1406 | −0.0053 (−3.6%) |

**Key observations:**
- Native speakers produce **brighter speech** (higher spectral centroid), consistent with more confident, resonant articulation
- Higher ZCR in native speakers suggests more clear voicing transitions and sharper consonant boundaries
- Both metrics move in the same direction, indicating a coherent acoustic profile difference

### XAI Audit — Feature Importance (Random Forest)

Top 10 most predictive features for Native vs Non-Native classification:

| Rank | Feature | Importance (Gini) | Category |
|---|---|---|---|
| 1 | `mfcc_mean_4` | 0.0493 | Cepstral |
| 2 | `centroid_std` | 0.0429 | Spectral |
| 3 | `mfcc_mean_10` | 0.0423 | Cepstral |
| 4 | `mfcc_std_1` | 0.0400 | Cepstral |
| 5 | `mfcc_mean_8` | 0.0316 | Cepstral |
| 6 | `mfcc_mean_3` | 0.0307 | Cepstral |
| 7 | `mfcc_mean_0` | 0.0305 | Cepstral |
| 8 | `mfcc_mean_2` | 0.0278 | Cepstral |
| 9 | `mfcc_mean_15` | 0.0278 | Cepstral |
| 10 | `mfcc_mean_5` | 0.0264 | Cepstral |

**Key observations:**
- **9 out of 10 top features are MFCC-based**, confirming that vocal tract resonance (articulation) is the primary differentiator
- `centroid_std` (spectral brightness variability) ranks #2, suggesting non-native speakers have more inconsistent spectral profiles
- The importance distribution is relatively flat (range: 2.6%–4.9%), meaning **no single feature dominates** — the signal is distributed across the full cepstral representation

---

## Project Structure

```
OMNIVOX/
│
├── speech_data_loader.py          # Core: 10-stage pipeline (SpeechDataset + DataLoader)
├── acoustic_physics_engine.py     # GPU feature extractor (nn.Module, 44-dim output)
├── audio_denoise.py               # Spectral-gating noise reduction
├── audio_normalization.py         # RMS + optional LUFS loudness normalization
│
├── hesitation_aggregate.py        # Test A: per-file hesitation → aggregate by nativity
├── test_b_physics_audit.py        # Test B: full acoustic signature audit
├── verify_universality.py         # XAI: Random Forest feature importance
├── plot_hesitation.py             # Visualization: hesitation bar chart
│
├── TrainingDataset.csv            # Training manifest (160 speakers)
├── Test Dataset.csv               # Test manifest
│
├── Hesitation_Individual_Results.csv    # Per-speaker hesitation indices
├── Hesitation_Aggregate_Results.csv     # Native vs Non-Native summary
├── Hesitation_Aggregate_BarChart.png    # Hesitation bar chart
├── Acoustic_Audit_Results.csv           # Centroid + ZCR by nativity
├── physics_features_output.csv          # All 44 features per chunk
├── Feature_Importance_Full.csv          # All features ranked by importance
├── Feature_Importance_Audit.png         # Top-10 feature importance chart
│
├── requirements.txt               # Python dependencies
├── log.md                         # Pipeline documentation
└── .gitignore
```

---

## Installation & Usage

### Requirements

- Python 3.10+
- CUDA GPU (recommended; dual-GPU supported — `cuda:0` for pipeline, `cuda:1` for physics engine)

### Setup

```bash
git clone https://github.com/jhinu55/OMNIVOX.git
cd OMNIVOX
python -m venv env && source env/bin/activate
pip install -r requirements.txt
```

### Run Tests

```bash
# Test A — Hesitation (Fluency Gap)
python hesitation_aggregate.py
python plot_hesitation.py

# Test B — Acoustic Signature Audit
python test_b_physics_audit.py

# XAI — Feature Importance Audit
python verify_universality.py
```

---

## Technical Details

| Parameter | Value |
|---|---|
| Sample rate | 16,000 Hz |
| Chunk duration | 10 seconds (160,000 samples) |
| Stride | 8 seconds (128,000 samples) |
| Overlap | 2 seconds |
| Minimum tail | 3 seconds (else dropped) |
| RMS target | 0.1 |
| VAD engine | Silero VAD v5 (neural, `torch.hub`) |
| Feature dim | 44 |
| MFCC config | 20 coefficients, 80 mel bands, n_fft=400, hop=160 |

---

## Design Decisions

1. **Hesitation measured before denoising** — background noise fills "silent" gaps. Denoising first would expose true silence and inflate the hesitation score. Measuring first preserves the original silence intervals.

2. **Hesitation measured before chunking** — computed on the full waveform to get an accurate whole-recording metric, not a chunked approximation.

3. **Silero VAD over energy-based VAD** — neural VAD is more robust to background noise variations and produces more accurate speech/silence segmentation than simple energy thresholding.

4. **Pure-PyTorch feature extraction** — the physics engine uses no numpy or librosa at inference, keeping the entire forward pass on GPU for maximum throughput.

5. **Statistical functionals only** — MFCCs are reduced to mean/std over time, not raw frame-level values, to produce fixed-length feature vectors regardless of audio duration.

---

## License

Academic research project. All rights reserved.
