# End-to-End Historical Music Restoration in Latent Space + Reward-Based Fine-Tuning

[![Demo](https://img.shields.io/badge/Demo-2ea44f?style=flat&logo=vercel&logoColor=white)](https://historical-music-restoration-plus-f.vercel.app/)
[![arXiv: 2610.00607](https://img.shields.io/badge/arXiv-2610.00607-b31b1b?style=flat&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.00607)
[![Sony Research](https://img.shields.io/badge/Official_Repository-Sony_Research-black?logo=github)](https://github.com/SonyResearch/historical_music_restoration)
[![Dataset: Zenodo](https://img.shields.io/badge/Dataset-Zenodo-1682D4?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.22737610)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

This repository extends our paper, [**End-to-End Historical Music Restoration in Latent Space**](https://arxiv.org/abs/2610.00607), with exploratory reward-based fine-tuning experiments conducted as part of my master's thesis at **ETH Zürich in collaboration with Sony AI**.

Historical orchestral recordings suffer from bandwidth limitations, nonlinear distortion, surface noise and other recording artifacts. Restoration is particularly challenging because authentic historical recordings lack corresponding clean references.

We address this problem through a two-stage learning framework:

1. **Supervised restoration:** Train a conditional flow-matching model on synthetically degraded orchestral recordings in a continuous neural audio latent space.
2. **Reward-based fine-tuning:** Optimize the pretrained restoration model directly on authentic, unpaired historical recordings using frozen perceptual reward models and Diffusion-NFT.

<p align="center">
  <img src="./demo/public/figures/finalICASSPgood_qual.png"
       alt="SAMECFM Historical Music Restoration Architecture"
       width="100%">
</p>

*Architecture of the original SAMECFM restoration framework. The reward-based fine-tuning experiments extend the pretrained restoration model shown above.*

> **Research scope:** The [official Sony Research repository](https://github.com/SonyResearch/historical_music_restoration) contains the original paper implementation. This repository additionally includes exploratory post-training research, reward ablations and comparative listening examples from my master's thesis.

---

## 🎧 Interactive Demo

### [Listen to the restoration and fine-tuning comparisons](https://historical-music-restoration-plus-f.vercel.app/)

The interactive demo provides synchronized playback of historical recordings, baseline restorations and reward-optimized outputs.

- Original degraded historical recordings
- Pretrained SAMECFM-40M restorations
- Four Diffusion-NFT reward configurations
- Waveform and spectrogram visualizations
- Aggregate subjective evaluation results

---

## Research Contributions

### 1. Latent-space historical music restoration

Developed an end-to-end restoration framework using conditional flow matching (CFM) in the continuous latent space of the frozen [SAME-L](https://huggingface.co/stabilityai/SAME-L) neural audio autoencoder.

- Implemented a 40M-parameter one-dimensional Diffusion Transformer (DiT) for conditional velocity prediction.
- Designed a five-stage synthetic degradation pipeline modeling historical recording characteristics.
- Implemented per-channel latent normalization and whole-recording loudness normalization.
- Developed training and inference pipelines supporting arbitrary-length historical recordings.

### 2. Learning without authentic paired recordings

Constructed synthetic clean–degraded training pairs from contemporary orchestral recordings, enabling supervised learning without requiring clean counterparts of historical performances.

The degradation framework combines frequency-dependent attenuation, nonlinear distortion, bandwidth restriction and authentic gramophone surface noise.

### 3. Reward-based optimization on unpaired historical audio

Extended the pretrained restoration framework with Diffusion-NFT to investigate whether perceptual reward optimization can improve restoration quality directly on authentic historical recordings.

- Implemented candidate generation and reward-based policy optimization.
- Evaluated four perceptual reward configurations.
- Investigated the trade-off between perceptual quality and preservation of the original musical performance.
- Established recording-level training, validation and test partitions to prevent data leakage.

### 4. Evaluation and benchmarking

Designed an evaluation framework combining paired synthetic evaluation, unpaired historical evaluation, perceptual quality estimation, representation-based metrics and subjective listening tests.

Released a historical orchestral benchmark containing **149 recordings spanning 9.30 hours**.

---

## 🧠 Stage 1 — Supervised Conditional Flow Matching

### Model architecture

| Component | Configuration |
|---|---|
| Model | SAMECFM-40M |
| Backbone | 1-D Diffusion Transformer |
| Generative framework | Conditional Flow Matching |
| Audio representation | Frozen SAME-L autoencoder |
| Trainable model parameters | Approximately 40 million |
| Sampling rate | 44.1 kHz |
| Training window | 5 seconds |
| Training objective | Latent velocity MSE |
| Inference solver | Euler |
| Inference steps | 10 |
| Training corpus | Full-Orchestra + Section (FOS) |

### Conditional flow matching objective

Let $x_1$ denote the normalized clean audio latent, $x_0$ a sample from a unit Gaussian distribution, and $c$ the degraded audio conditioning latent.

The interpolation trajectory is defined as:

$$
x_t = (1-t)x_0 + tx_1,
\qquad t \sim \mathcal{U}(0,1)
$$

The model learns the conditional velocity field by minimizing:

$$
\mathcal{L}_{\mathrm{CFM}} =
\mathbb{E}_{t,x_0,x_1,c}
\left[
\left\|
v_\theta(x_t,t,c) - (x_1-x_0)
\right\|_2^2
\right]
$$

During inference, the learned velocity field transforms Gaussian noise into an estimate of the clean latent representation conditioned on the historical recording.

The restored latent is subsequently unnormalized and decoded through the frozen SAME-L decoder.

### Latent normalization

Per-channel normalization prevents high-variance latent dimensions from dominating the training objective and maintains compatibility with the Gaussian source distribution.

The original latent statistics must be restored before decoding.

---

## Synthetic Historical Degradation Pipeline

Every clean training window passes through an ordered five-stage degradation chain with independently sampled parameters.

| Stage | Operation | Purpose |
|---|---|---|
| 1 | Zero-phase EQ 1 | Simulate frequency-dependent recording coloration |
| 2 | Scaled tanh nonlinearity | Model saturation and nonlinear distortion |
| 3 | Zero-phase EQ 2 | Model post-distortion spectral coloration |
| 4 | Smooth band-pass filtering | Reproduce historical bandwidth limitations |
| 5 | Gramophone surface noise | Introduce authentic recording noise and crackle |

The first three stages form a Wiener–Hammerstein system. Zero-phase filtering preserves temporal alignment between degraded inputs and clean targets.

### Degradation parameters

| Parameter | Sampling configuration |
|---|---|
| EQ standard deviation | 14.7 dB |
| EQ gain range | −80 to 0 dB |
| Nonlinear drive | 0.75–4.5 |
| Nonlinear wet mix | 0.03–0.40 |
| Low-frequency cutoff | 40–250 Hz |
| High-frequency cutoff | 2,000–5,500 Hz |
| Low-frequency slope | 6–48 dB/octave |
| High-frequency slope | 12–60 dB/octave |
| Surface noise SNR | 2–20 dB |

Implementation and complete sampling distributions:

- [`restor/corruption.py`](restor/corruption.py)
- [`config/samecfm40_fos.yaml`](config/samecfm40_fos.yaml)

Stage 5 uses Eloi Moliner's [Gramophone Record Noise Dataset](http://research.spa.aalto.fi/publications/papers/icassp22-denoising/media/datasets/Gramophone_Record_Noise_Dataset.zip), distributed through the [original research repository](https://github.com/eloimoliner/denoising-historical-recordings).

---

## 🔬 Stage 2 — Diffusion-NFT Reward-Based Fine-Tuning

### Motivation

Synthetic degradation enables supervised restoration, but a distribution gap remains between simulated degradations and authentic historical recording conditions.

An additional challenge is that authentic historical recordings generally have no clean reference against which a conventional reconstruction loss can be computed.

To investigate this limitation, we extend SAMECFM with reward-based post-training using **Diffusion-NFT**, enabling optimization directly on unpaired historical audio through pretrained perceptual reward models.

### Optimization procedure

1. Initialize the trainable actor from the pretrained SAMECFM-40M checkpoint.
2. Generate 24 candidate restorations for each historical conditioning input using a frozen policy.
3. Evaluate each candidate using a frozen perceptual reward model.
4. Center rewards within each conditioning group, normalize them using the rollout reward standard deviation, and clip the resulting scores.
5. Convert normalized rewards into optimality probabilities.
6. Optimize the actor using the Diffusion-NFT objective while regularizing against the original pretrained velocity field.

Gradients propagate through the trainable restoration model. The reward models and reference policy remain frozen during the corresponding optimization step.

### Fine-tuning configuration

| Parameter | Configuration |
|---|---|
| Initialization | SAMECFM-40M |
| Base checkpoint | 400,000 training steps |
| Optimization framework | Diffusion-NFT |
| Candidates per condition | 24 |
| Euler steps per candidate | 10 |
| Implicit displacement β | 1 |
| Training data | Authentic unpaired historical recordings |
| Parameter updates | Full actor |
| Optional parameter-efficient training | LoRA |

### Reward ablation study

Four reward configurations investigate different aspects of perceptual restoration quality.

| Reward model | Optimization objective | Selected iteration |
|---|---|---:|
| AA-PQ | Perceptual audio quality | 1,500 |
| SongBench Instrument | Instrumental quality | 1,500 |
| SongBench Mixing | Mixing quality | 1,500 |
| AA-PQ + SongBench | Conservative multi-objective optimization | 770 |

The SongBench reward models use frozen MuQ representations extracted from hidden layer 6.

The hybrid reward combines independently normalized AA-PQ and SongBench scores using a conservative minimum aggregation strategy.

$$
R_{\mathrm{hybrid}} =
\min\left(
\hat{R}_{\mathrm{AA-PQ}},
\frac{
\hat{R}_{\mathrm{Instrument}}+
\hat{R}_{\mathrm{Mixing}}
}{2}
\right)
$$

This formulation encourages improvements across multiple perceptual dimensions while limiting optimization toward a single reward.

### Fine-tuning dataset

The historical collection used for the exploratory fine-tuning experiments was partitioned by recording before extracting audio windows.

| Partition | Recordings | Audio windows |
|---|---:|---:|
| Training | 122 | 5,299 |
| Validation | 15 | 680 |
| Test | 16 | 688 |
| **Total** | **153** | **6,667** |

No recording appears in multiple partitions.

The fine-tuning collection and the separately published 149-recording evaluation benchmark are documented independently.

### Fine-tuning configurations

| Configuration | Reward |
|---|---|
| [`diffusion_nft_aa_pq.yaml`](config/diffusion_nft_aa_pq.yaml) | AA-PQ |
| [`diffusion_nft_songbench_instrument.yaml`](config/diffusion_nft_songbench_instrument.yaml) | SongBench Instrument |
| [`diffusion_nft_songbench_mixing.yaml`](config/diffusion_nft_songbench_mixing.yaml) | SongBench Mixing |
| [`diffusion_nft_aa_pq_songbench.yaml`](config/diffusion_nft_aa_pq_songbench.yaml) | Hybrid reward |

For implementation details and reproduction instructions, see [Fine-Tuning Documentation](docs/fine_tuning.md).

---

## 📊 Evaluation

### Base model evaluation

The original restoration framework is evaluated across complementary paired and unpaired settings.

| Evaluation setting | Purpose |
|---|---|
| Synthetic paired recordings | Measure reconstruction fidelity against clean references |
| Authentic historical recordings | Assess generalization to real historical degradation |
| Perceptual quality metrics | Estimate perceived audio quality |
| Spectral metrics | Measure time-frequency reconstruction characteristics |
| Embedding-based metrics | Assess representation similarity and distributional alignment |
| MOS-Quality | Evaluate listener-perceived restoration quality |
| MOS-Preservation | Evaluate preservation of the original musical content |

Aggregate subjective evaluation results are available under [`results/`](results/).

The sensitivity analysis retains listeners whose mean score across four clean ground-truth quality items is at least 4. Individual listener responses are excluded.

### Reward-based fine-tuning evaluation

The exploratory fine-tuning experiments investigate:

- Whether reward optimization improves perceptual quality on authentic historical recordings.
- How different reward models influence the resulting restoration characteristics.
- Whether improvements transfer across independent perceptual metrics.
- Whether optimizing perceptual quality introduces unwanted changes to musical content.

The [interactive demo](https://historical-music-restoration-plus-f.vercel.app/) includes ten synchronized fine-tuning examples with historical-input and pretrained-SAMECFM references.

> Reward improvements alone do not establish perceptual superiority or historical fidelity. Listening comparisons and independent evaluation remain important for identifying reward-specific artifacts.

---

## 💿 Historical Music Benchmark

The published unpaired historical evaluation dataset contains **149 full-length recordings totaling 9.30 hours**.

| Category | Recordings |
|---|---:|
| Full-Orchestra | 70 |
| Light Orchestra | 79 |
| **Total** | **149** |

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22737610.svg)](https://doi.org/10.5281/zenodo.22737610)

Download, verify and extract the evaluation dataset:

```bash
scripts/download_zenodo_test_set.sh data/historical_unpaired_test
```

Run restoration across the complete benchmark:

```bash
scripts/infer_samecfm40_fos.sh \
  data/historical_unpaired_test \
  output/zenodo_samecfm40_fos
```

The downloader retrieves the orchestral audio archives, metadata, rights information and checksums directly from Zenodo and verifies their integrity.

---

## 🗂️ Repository Layout

```text
.
├── config/                         # Model and experiment configurations
│   ├── samecfm40_fos.yaml
│   ├── diffusion_nft_aa_pq.yaml
│   ├── diffusion_nft_songbench_instrument.yaml
│   ├── diffusion_nft_songbench_mixing.yaml
│   └── diffusion_nft_aa_pq_songbench.yaml
│
├── restor/                         # Core restoration implementation
│   └── corruption.py               # Synthetic degradation pipeline
│
├── scripts/                        # Data, training and inference launchers
│   ├── download_gramophone_noise.sh
│   ├── download_zenodo_test_set.sh
│   ├── train_samecfm40_fos.sh
│   ├── train_samecfm40_fos_4gpu.sh
│   ├── train_diffusion_nft.py
│   └── infer_samecfm40_fos.sh
│
├── docs/                           # Technical documentation
│   ├── precompute.md
│   └── fine_tuning.md
│
├── demo/                           # Interactive listening comparisons
├── assets/                         # Qualitative visualizations
├── results/                        # Aggregate evaluation results
├── paper/                          # Research paper
├── checkpoints/                    # Local checkpoint destination
│
├── prepare_data.sh                 # Download and verify base weights
├── main.py                         # Training and inference entry point
├── pyproject.toml                  # Python dependencies
└── LICENSE
```

---

## 🚀 Installation and Quickstart

### Requirements

- Python 3.11
- NVIDIA GPU with CUDA support
- Git
- Access to the [SAME-L pretrained model](https://huggingface.co/stabilityai/SAME-L)

### Installation

```bash
git clone https://github.com/stevencho24/End-to-End_historical_music_restoration_PLUS_fine_tuning.git

cd End-to-End_historical_music_restoration_PLUS_fine_tuning

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e .
```

Accept the [SAME-L license](https://huggingface.co/stabilityai/SAME-L) and authenticate with Hugging Face if required.

### Download pretrained weights

```bash
bash prepare_data.sh
```

The preparation script downloads the original SAMECFM-40M checkpoint and verifies its SHA-256 checksum.

### Restore an audio file

```bash
scripts/infer_samecfm40_fos.sh \
  path/to/input.wav \
  output/restored
```

### Restore an entire directory

```bash
scripts/infer_samecfm40_fos.sh \
  path/to/audio_directory \
  output/restored
```

Input audio is converted to 44.1-kHz mono and processed using overlap-add reconstruction.

### Inference parameters

| Parameter | Description |
|---|---|
| `CHECKPOINT` | Restoration model weights |
| `DEVICE` | Inference device |
| `CFM_STEPS` | Number of Euler integration steps |
| `SEED` | Random seed |
| `CHUNK_SEC` | Processing window duration |
| `OVERLAP` | Overlap between consecutive windows |

The default inference configuration uses 10 uniform Euler steps, CFG 1.0 and seed 42.

---

## 🏋️ Training

### 1. Prepare synthetic training pairs

Place clean orchestral WAV files in a source directory and download the gramophone noise dataset.

```bash
scripts/download_gramophone_noise.sh
```

Build the precomputed training cache:

```bash
python main.py precompute \
  --source-dir data/public_classical_orchestral_plus_sections \
  --manifest data/public_classical_orchestral_plus_sections/MANIFEST.tsv \
  --noise-dir data/gramophone_record_noise \
  --output-root data/fos_precomputed
```

The preprocessing pipeline generates:

- `train/`
- `validate/`
- `ground_truth/`

The manifest preserves song-level grouping across aligned orchestral and instrumental section recordings.

See [Precomputation Documentation](docs/precompute.md) for the manifest schema and preprocessing options.

### 2. Train SAMECFM

Single-GPU training:

```bash
scripts/train_samecfm40_fos.sh
```

Four-GPU training:

```bash
scripts/train_samecfm40_fos_4gpu.sh
```

Initialize a new training run from pretrained weights:

```bash
INIT_CHECKPOINT=checkpoints/samecfm_40m_fos.pt \
scripts/train_samecfm40_fos.sh
```

Additional training options:

| Parameter | Purpose |
|---|---|
| `BATCH_SIZE=1` | Reduce GPU memory requirements |
| `RESUME=1` | Resume the latest experiment checkpoint |
| `NPROC_PER_NODE` | Configure distributed training |
| `CUDA_VISIBLE_DEVICES` | Select available GPUs |

The downloadable checkpoint initializes the model and EMA weights. Resuming the original optimizer state requires a complete training checkpoint.

### 3. Run Diffusion-NFT fine-tuning

Configure the following environment variables:

| Variable | Description |
|---|---|
| `SAMECFM_TRAINING_CHECKPOINT` | Pretrained SAMECFM training checkpoint |
| `IA_SCORE_CSV` | Historical recording score metadata |
| `IA_WINDOW_MANIFEST` | Historical audio window definitions |
| `DIFFUSION_NFT_OUTPUT_ROOT` | Fine-tuning output directory |
| `SONGBENCH_REPO` | SongBench repository for applicable rewards |
| `SONGBENCH_CHECKPOINT` | Pretrained SongBench weights |

Example AA-PQ fine-tuning run:

```bash
python -m torch.distributed.run \
  --nproc_per_node=4 scripts/train_diffusion_nft.py \
  --config config/diffusion_nft_aa_pq.yaml run \
  --target-iteration 1500 \
  --fixed-iteration
```

SongBench experiments additionally require the external SongBench implementation at commit `9361b55`.

See [Fine-Tuning Documentation](docs/fine_tuning.md) for complete configuration details and external dependencies.

---

## 📦 Checkpoint Availability

Model weights are distributed through the [v1.1.0 GitHub Release](https://github.com/stevencho24/End-to-End_historical_music_restoration_PLUS_fine_tuning/releases/tag/v1.1.0).

| Model | Checkpoint | Listening examples |
|---|---|---|
| SAMECFM-40M | Available | Available |
| Diffusion-NFT — AA-PQ | Available | Available |
| Diffusion-NFT — SongBench Instrument | Unavailable | Available |
| Diffusion-NFT — SongBench Mixing | Unavailable | Available |
| Diffusion-NFT — Hybrid | Unavailable | Available |

The selected SongBench and hybrid checkpoint binaries are unavailable. Their experiment configurations, retained audio outputs and provenance hashes are preserved for reference.

---

## 🌐 Running the Interactive Demo Locally

The listening demo is implemented as a static Next.js application.

Using Node.js 22:

```bash
cd demo
npm ci
npm run dev
```

For Vercel deployment, set the project root directory to `demo`.

The demo uses precomputed audio and requires no runtime model inference, API credentials or inference server.

---

## ⚠️ Limitations

- The restoration model is primarily designed for instrumental historical classical recordings represented by the training degradations.
- Restoration quality may vary across recording technologies, musical genres and degradation characteristics.
- Perceptual reward models may introduce biases or encourage reward-specific artifacts.
- Generative restoration can modify fine musical details and cannot guarantee historically exact reconstruction.
- SAME-L and third-party evaluation models are subject to their respective licenses.

---

## 📝 Citation

If you use the original restoration framework, please cite our paper:

```bibtex
@article{cho2026endtoend,
  title         = {End-to-End Historical Music Restoration in Latent Space},
  author        = {Cho, Steven and Koo, Junghyun and Lafargue, Raphael and Dhyani, Tushar and Moliner, Eloi and Mitsufuji, Yuki},
  year          = {2026},
  eprint        = {2610.00607},
  archivePrefix = {arXiv},
  primaryClass  = {eess.AS},
  url           = {https://arxiv.org/abs/2610.00607}
}
```

**Associated resources**

- [Research paper](https://arxiv.org/abs/2610.00607)
- [Official Sony Research implementation](https://github.com/SonyResearch/historical_music_restoration)
- [Historical orchestral evaluation dataset](https://doi.org/10.5281/zenodo.22737610)
- [Interactive listening demo](https://historical-music-restoration-plus-f.vercel.app/)

The exploratory Diffusion-NFT experiments presented in this repository extend the original paper through additional master's thesis research.

---

## 📄 License

The original code in this repository is released under the [MIT License](LICENSE).

Third-party models, datasets, audio recordings and evaluation packages retain their respective licenses and usage restrictions.

---

## 📬 Contact

**Steven Cho**  
ETH Zürich · Electrical Engineering and Information Technology

[GitHub](https://github.com/stevencho24) · [ORCID](https://orcid.org/0009-0008-0040-9312)
