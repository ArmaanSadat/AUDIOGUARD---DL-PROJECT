# AudioGuard

**Detecting AI-generated and voice-cloned speech with a CNN-BiLSTM-Attention network, a FastAPI service and a web interface.**

Deep Learning (CDS301) project, School of Computing and Data Science, Sai University, Chennai. Semester V, 2026–27.

| | |
|---|---|
| **Live deployment** | [Open AudioGuard](https://audioguard-dl-project.onrender.com/) |
| **Source code** | `https://github.com/ArmaanSadat/AUDIOGUARD---DL-PROJECT` |
| **Local demo** | `make serve`, then open <http://localhost:8000> (API docs at `/docs`) |

> AudioGuard is a research prototype. Its output is a statistical estimate, not forensic proof or an identity claim.

---

## 1. Overview

AI voice cloning needs only seconds of reference audio, so impersonation calls and voice notes are now cheap to produce. In a 2023 McAfee survey, 83% of Indian victims of AI voice scams lost money. Pindrop reported a 1,300% surge in deepfake fraud across the 1.2 billion calls it analysed in 2024.

AudioGuard takes a recording of 0.5 to 120 seconds and returns:

- a verdict (**Likely genuine** / **Likely synthetic**),
- a calibrated spoof probability,
- per-window scores, plus an optional attention timeline and Grad-CAM map,

in 58 to 88 ms per request on a CPU.

**Intended users:** fraud and risk teams at banks, NBFCs and insurers, telecom operators, and newsrooms and fact-checkers.

## 2. How it works

```
User → Web UI → FastAPI → Decode & preprocess → CNN-BiLSTM model → Verdict + explanations → Web UI
```

1. **Preprocessing.** Audio is decoded to mono, resampled to 16 kHz and cut into 4 s windows (up to 8 per recording). Each window becomes an 80-bin log-Mel spectrogram (25 ms window, 10 ms hop), normalised per clip so loudness cannot be a shortcut.
2. **Models.** Three networks share one convolutional front-end (4 blocks, channels 16/32/64/64) so the ablation isolates the temporal head.

   | Model | Parameters | Idea |
   |---|---|---|
   | CNN baseline | 60,465 | Local spectral artefacts of vocoders |
   | CNN-BiLSTM | 521,457 | Adds how those artefacts evolve over time |
   | CNN-BiLSTM-Attention | 537,969 | Adds attention pooling over the most informative frames |

   An optional Wav2Vec2/WavLM encoder with a linear head is supported in code but has not been run.
3. **Decision.** The recording score is the mean of the window logits. Platt calibration gives the probability, and the label uses a threshold fitted on the development set only (not 0.5).
4. **Explanations.** Window scores, attention and Grad-CAM are shown as aids. They are not validated localisation of manipulated regions.

## 3. Data

| Dataset | Use | Notes |
|---|---|---|
| ASVspoof 2019 LA | Train / dev / eval | Official partitions and attack labels, via the Hugging Face mirror `Bisher/ASVspoof_2019_LA` (ODC-By). Random samples: 4,111 train (89.8% spoof), 1,511 dev, 3,600 eval clips |
| In-the-Wild | Evaluation only | 600-clip sample (300 bona fide, 300 spoof). Full-corpus audit: 31,779 files, no unreadable files, no exact duplicates. Licence conflict between sources, so CC-BY-SA-4.0 is followed and the data is not redistributed |

WaveFake could not be downloaded and was not used. Datasets are not included in this repository.

**Leakage protection:** splits are grouped by source utterance with a fixed seed. A leakage check runs at build time and is covered by tests. Thresholds and calibration are fitted on the dev set only. In-the-Wild is blocked from training and tuning by configuration (`data.never_train`). Training augmentation (noise, reverberation, gain) is kept disjoint from the robustness conditions so those stay unseen.

## 4. Results

Reduced protocol: CPU only, 16% of the training data, 3 epochs, 2 s windows, 3 seeds (1337, 2024, 7), 3,600-clip evaluation sample.

| Model (3-seed mean ± std) | Dev EER | Test EER | Test AUC |
|---|---|---|---|
| CNN-BiLSTM | 0.154 ± 0.020 | **0.183 ± 0.004** | 0.883 |
| CNN-BiLSTM-Attention | 0.176 ± 0.032 | 0.191 ± 0.005 | 0.879 |
| CNN baseline | 0.282 ± 0.025 | 0.206 ± 0.006 | 0.864 |

- The hybrids beat the baseline by more than the seed spread. Attention adds nothing over the plain BiLSTM.
- **Cross-corpus (In-the-Wild, 600 clips):** EER 0.310 for the CNN, 0.578 for CNN-BiLSTM and 0.535 for the attention model. The hybrids are at chance level.
- **Unseen attacks:** A18, A17 and A19 are missed 90%, 80% and 72% of the time. Most other attacks are missed about 0%. False alarms on bona fide speech are 13%.
- **Robustness (400 eval clips, CNN-BiLSTM):** clean EER 0.170 rises to 0.200, 0.248 and 0.385 at 20, 10 and 0 dB noise, and to 0.195 after 8 kHz resampling. Mu-law, MP3 and reverberation change it little.

These findings are indicative only: reduced data, 3 epochs and small evaluation samples. The prototype is not yet reliable outside its training distribution.

## 5. Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/ArmaanSadat/AUDIOGUARD---DL-PROJECT
cd AUDIOGUARD---DL-PROJECT
python -m venv .venv && source .venv/bin/activate     # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run the tests:

```bash
make test            # 58 passed, 2 skipped (optional transformers tests)
```

Train a synthetic smoke model (checks the software path only, not model quality):

```bash
make smoke           # writes experiments/smoke/best.pt
```

Start the app with a real-data checkpoint. The synthetic smoke model is not used as a fallback:

```bash
AUDIOGUARD_CKPT=experiments/expA_cnn_bilstm_attn/best.pt make serve
# or: AUDIOGUARD_CKPT=... uvicorn backend.app:app --port 8000
```

Then open <http://localhost:8000>, drop in a WAV, FLAC, OGG or MP3 file and press **Analyse**. Without a trained checkpoint, `/health` reports a degraded service and predictions return `503`.

### Docker

For a local checkpoint:

```bash
docker build -t audioguard .
docker run -p 8000:8000 -v $PWD/experiments/expA:/models:ro \
  -e AUDIOGUARD_CKPT=/models/best.pt audioguard
```

For Render or Docker deployments without a mounted model file, publish `audioguard_best.pt` as an asset on a **public GitHub Release** and set `AUDIOGUARD_CKPT_URL` to its HTTPS release-download URL, for example `https://github.com/ArmaanSadat/AUDIOGUARD---DL-PROJECT/releases/download/<tag>/audioguard_best.pt`. The service downloads it at startup (maximum 512 MiB) and loads it from `AUDIOGUARD_CKPT`. In Render, set the URL in the service's environment settings and redeploy. The GPU notebook downloads `audioguard_best.pt` after training for this purpose; model weights are deliberately not committed to Git. Verify `/health` reports `model_loaded: true` and `/model-info` shows the expected model after deployment.

The Dockerfile (CPU-only PyTorch, non-root user, health check) and the GitHub Actions workflow are written but have not yet been executed.

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `AUDIOGUARD_CKPT` | `/tmp/audioguard_best.pt` | Local checkpoint path |
| `AUDIOGUARD_CKPT_URL` | unset | Optional HTTPS URL for a public GitHub Release asset; downloaded at startup |
| `AUDIOGUARD_MAX_MB` | 20 | Maximum upload size |
| `AUDIOGUARD_MAX_SECONDS` | 120 | Maximum audio duration |
| `AUDIOGUARD_MAX_CONCURRENT` | 2 | Parallel inference slots (extra requests get 503) |
| `AUDIOGUARD_DEVICE` | `cpu` | Torch device |

## 6. API

Uploads are `multipart/form-data` with a `file` field. Responses are JSON.

| Endpoint | Method | Purpose |
|---|---|---|
| `/predict` | POST | Recording-level result: label, spoof probability, logit, threshold, window scores, duration, model version |
| `/analyze?explain=true` | POST | Adds waveform peaks, spectrogram, attention and optional Grad-CAM |
| `/health` | GET | Liveness and model status |
| `/model-info` | GET | Model name, version, window length, threshold, dev EER, notice |
| `/` | GET | The web interface |

Errors are structured as `{"detail": {"code": ..., "message": ...}}`:

| Code | HTTP | Cause |
|---|---|---|
| `unsupported_format` | 415 | Not a recognised audio container (checked by magic bytes, not extension) |
| `empty_file`, `corrupt_audio` | 400 | Empty or unreadable audio |
| `too_large`, `too_long` | 413 | Over the size or duration limit |
| `model_unavailable`, `busy` | 503 | Model not loaded, or all inference slots in use |
| `inference_failed` | 500 | Model error (internals are not exposed) |

Security measures: uploads are decoded in memory and never written to disk or logged, size and duration are checked before heavy processing, and inference runs in a thread pool so `/health` stays responsive. Authentication, TLS and rate limiting are not part of the prototype and belong at the gateway.

## 7. Reproducing the experiments

```bash
# Build and audit the manifest
python -m src.data.build_manifest --asvspoof <LA-folder> --itw <release_in_the_wild-folder> --audio-info --out data/manifest.csv
python -m src.data.audit --manifest data/manifest.csv --out reports/audit --hash

# Exp A: train one model
python -m src.training.train --config configs/experiments/expA_official.yaml --manifest data/manifest.csv --out experiments/expA

# Ablation: three models, three seeds
python -m src.evaluation.ablation --config configs/experiments/expA_official.yaml \
  --manifest data/manifest.csv --out experiments/ablation_A --seeds 1337 2024 7

# Exp B: evaluate on In-the-Wild only (never trained on)
python -m src.evaluation.evaluate --ckpt experiments/expA/best.pt --manifest data/manifest.csv \
  --filter dataset=InTheWild --name itw --out experiments/expA/external

# Exp D: robustness on corrupted copies of held-out audio
python -m src.evaluation.robustness --ckpt experiments/expA/best.pt --manifest data/manifest.csv \
  --filter dataset=ASVspoof2019_LA partition=eval --max-files 2000 --out experiments/expA/robustness

# Collect every result into one Markdown summary
make report
```

`scripts/run_all.sh` runs the full pipeline on a GPU machine.

## 8. Project structure

```
configs/              default and per-experiment YAML configs
src/data/             dataset adapters, manifest, splits, audit
src/preprocessing/    audio loading, log-Mel features, augmentation
src/models/           networks and checkpoint handling
src/training/         training loop, dataset loader, metrics
src/evaluation/       evaluate, ablation, robustness, plots, report
src/explainability/   Grad-CAM and attention timelines
src/inference.py      Detector used by the API and scripts
backend/app.py        FastAPI service
frontend/index.html   single-page web interface (no build step)
tests/                58 automated tests
docs/                 dataset notes, status, team contributions
Dockerfile, Makefile  packaging and common commands
```

## 9. Limitations

- Reduced protocol (16% of training data, 3 epochs, CPU only), so results are weaker and noisier than a full run.
- Evaluation uses samples of ASVspoof eval (3,600 clips) and In-the-Wild (600 clips).
- Attacks A17 to A19 are mostly missed, and the hybrids are at chance level on In-the-Wild.
- No Wav2Vec2/WavLM run, no t-DCF (needs the official scorer), and AASIST/RawNet2 are not re-implemented.
- No telephony-codec or replay robustness result yet.
- Latency was measured with the smoke checkpoint on 4 CPU cores. No formal usability study has been done.
- No authentication, and no public deployment yet.

**Ethics and privacy:** voices are personal data (India's Digital Personal Data Protection Act 2023), so uploads must be consented and are processed in memory only. A false positive can brand a genuine speaker as a fraudster, and a false negative gives false assurance. Accuracy may vary with language, accent, microphone and codec. Commercial use of any dataset or derived model needs a separate licence review.

## 10. Next steps

Full-data GPU run, stronger augmentation, pretrained Wav2Vec2/WavLM encoders, telephony and Indian-language data, streaming inference, and a 4 to 6 week pilot with a bank fraud team.

## 11. Team

| Part | Area | Member |
|---|---|---|
| 1 | Data and preprocessing: adapters, manifest, splits, audit, features, augmentation | |
| 2 | Models and training: networks, training loop, metrics, configs | |
| 3 | Evaluation, explainability and deployment: evaluation suite, Grad-CAM, inference service, backend, frontend, Docker, tests | |

Submitted to Dr. K K Singh.

## 12. References

1. X. Wang et al., "ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech," *Computer Speech & Language*, 2020.
2. J. Frank and L. Schönherr, "WaveFake: A Data Set to Facilitate Audio Deepfake Detection," NeurIPS Datasets and Benchmarks, 2021.
3. N. M. Müller et al., "Does Audio Deepfake Detection Generalize?," Interspeech, 2022.
4. J. Jung et al., "AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks," ICASSP, 2022.
5. A. Baevski et al., "wav2vec 2.0," NeurIPS, 2020; S. Chen et al., "WavLM," IEEE JSTSP, 2022.
6. McAfee, "The Artificial Imposter" survey, May 2023; Pindrop, "2025 Voice Intelligence + Security Report"; Reserve Bank of India discussion paper on digital payment fraud, April 2026.
7. A. Paszke et al., "PyTorch," NeurIPS, 2019; S. Ramírez, FastAPI.

The full reference list is in the project report.
