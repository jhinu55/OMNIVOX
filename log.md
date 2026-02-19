# Speech Data Pipeline

## Input

`TrainingDataset.csv` with columns:

| Column | Example |
|--------|---------|
| dp_id | 716 |
| audio_url | https://...cloudfront.net/.../file.mp3 |
| nativity_status | Native / Non-Native |
| language | Arabic_QA, Arabic_SA, Arabic_AE, Arabic_KW |

---

## Pipeline Steps

```
CSV file
  │
  ▼
1. Download Audio
   • Fetch from URL, cache to ./audio_cache/ (SHA-256 hash)
   │
   ▼
2. Load Audio
   • torchaudio.load() → fallback librosa.load()
   │
   ▼
3. Convert to Mono + float32 [-1, 1]
   │
   ▼
4. Resample to 16 kHz
   • torchaudio.transforms.Resample on GPU
   │
   ▼
5. RMS Volume Normalization (normalize=True)
   • target_rms = 0.1, clip to [-1, 1]
   │
   ▼
6. Hesitation Index  ← measured on FULL waveform before strip/chunk
   • Silero VAD (neural model) detects speech vs silence
   • hesitation_index = silence_duration / total_duration
   │
   ▼
7. Noise Reduction (denoise=True)
   • Spectral gating via noisereduce
   │
   ▼
8. VAD Surgical Strip (Station 1)  — Silero VAD
   • Detect speech segments, concatenate → continuous speech tensor
   • Dead air removed
   │
   ▼
9. Sliding Window Chunking (Station 2)
   • Window: 10s (160,000 samples)
   • Stride: 8s (128,000 samples) → 2s overlap
   • Tail < 3s → drop, tail ≥ 3s → zero-pad to 160,000
   │
   ▼
10. Batch & Stack (collate_fn)
    • Flatten list-of-lists → torch.stack → (N, 160000)
```

---

## Output

| Field | Shape / Type | Value |
|-------|-------------|-------|
| chunk_batch | `(N, 160000)` float32 | N = total chunks across files in batch |
| metadata | list of N dicts | `{dp_id, nativity_status, language, hesitation_index}` |

**VAD engine:** Silero VAD (neural, loaded via torch.hub, cached singleton)
