# End-to-End Historical Music Restoration in Latent Space + Reward-Based Fine-Tuning

[![Demo](https://img.shields.io/badge/Demo-2ea44f?style=flat&logo=vercel&logoColor=white)](https://historical-music-restoration-plus-f.vercel.app/)
[![arXiv: 2610.00607](https://img.shields.io/badge/arXiv-2610.00607-b31b1b?style=flat&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.00607)
[![Sony Research](https://img.shields.io/badge/Official_Repository-Sony_Research-black?logo=github)](https://github.com/SonyResearch/historical_music_restoration)
[![Dataset: Zenodo](https://img.shields.io/badge/Dataset-Zenodo-1682D4?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.22737610)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

This repository extends our paper, [**End-to-End Historical Music Restoration in Latent Space**](https://arxiv.org/abs/2610.00607), with exploratory reward-based fine-tuning experiments conducted as part of my master's thesis at **ETH Zürich in collaboration with Sony AI**.

Historical recordings lack corresponding clean references, making direct supervised restoration challenging. While synthetic degradation enables supervised learning, a distribution gap remains between simulated and authentic recording conditions.

This work investigates whether **Diffusion-NFT can improve a pretrained generative restoration model directly on authentic, unpaired historical recordings** using pretrained perceptual reward models.

The complete framework consists of two stages.

1. **Supervised restoration:** Train a conditional flow-matching model on synthetically degraded orchestral recordings in a continuous neural audio latent space.
2. **Reward-based fine-tuning:** Optimize the pretrained restoration model directly on authentic historical recordings using frozen perceptual reward models.

<p align="center">
  <img src="./demo/public/figures/finalICASSPgood_qual.png"
       alt="SAMECFM Historical Music Restoration Architecture"
       width="100%">
</p>

*Original SAMECFM restoration architecture. The fine-tuning experiments extend the pretrained restoration model shown above.*

> The [official Sony Research repository](https://github.com/SonyResearch/historical_music_restoration) contains the original paper implementation, synthetic degradation pipeline and supervised training methodology. This repository additionally covers the Diffusion-NFT experiments conducted during my master's thesis.

---

## 🎧 Interactive Demo

### [Listen to the restoration and fine-tuning comparisons](https://historical-music-restoration-plus-f.vercel.app/)

Compare ten synchronized historical excerpts across six audio conditions.

- Original historical recording
- Pretrained SAMECFM-40M
- Diffusion-NFT — AA-PQ
- Diffusion-NFT — SongBench Instrument
- Diffusion-NFT — SongBench Mixing
- Diffusion-NFT — Hybrid

The demo includes synchronized playback, waveform and spectrogram visualizations, and aggregate subjective evaluation results.

---

## Research Contributions

- **Reward-based generative audio restoration:** Adapted Diffusion-NFT to a 40M-parameter conditional flow-matching model, enabling direct optimization on authentic historical recordings without clean references.
- **Perceptual reward ablations:** Implemented and compared four reward configurations spanning general audio quality, instrumental quality, mixing quality and multi-objective optimization.
- **Unpaired historical audio training:** Established recording-level training, validation and test partitions across 153 historical recordings and 6,667 audio windows.
- **Comparative evaluation:** Investigated reward generalization, perceptual quality and musical content preservation through matched-condition evaluation and synchronized listening comparisons.

---

## 🔬 Diffusion-NFT Fine-Tuning

The pretrained SAMECFM-40M model performs conditional flow matching in the continuous latent space of the frozen [SAME-L](https://huggingface.co/stabilityai/SAME-L) neural audio autoencoder.

During fine-tuning, the pretrained model initializes both the trainable actor and the frozen reference model.

### Optimization procedure

1. Generate 24 candidate restorations per historical audio condition using a frozen copy of the previous policy.
2. Evaluate each candidate using a frozen perceptual reward model.
3. Center rewards within each conditioning group, normalize by the rollout reward standard deviation and clip the resulting scores.
4. Convert normalized rewards into optimality probabilities.
5. Update the actor using the Diffusion-NFT objective while regularizing against the pretrained velocity field.

Gradients propagate exclusively through the trainable restoration model.

### Training configuration

| Parameter | Configuration |
|---|---|
| Base model | SAMECFM-40M |
| Architecture | 1D Diffusion Transformer (DiT) |
| Audio autoencoder | SAME-L (frozen) |
| Pretraining checkpoint | 400,000 steps |
| Audio format | 44.1 kHz mono, 5-second windows |
| Candidates per condition | 24 |
| Euler steps per candidate | 10 |
| Implicit displacement β | 1 |
| Parameter updates | Full actor |
| Optional parameter-efficient training | LoRA |

The thesis experiments used full-parameter fine-tuning.

---

## 🧪 Reward Ablation Study

Four reward configurations investigate how different perceptual objectives influence restoration quality.

| Reward | Optimization objective | Selected iteration |
|---|---|---:|
| [AA-PQ](config/diffusion_nft_aa_pq.yaml) | Perceptual audio quality | 1,500 |
| [SongBench Instrument](config/diffusion_nft_songbench_instrument.yaml) | Instrumental quality | 1,500 |
| [SongBench Mixing](config/diffusion_nft_songbench_mixing.yaml) | Mixing quality | 1,500 |
| [AA-PQ + SongBench](config/diffusion_nft_aa_pq_songbench.yaml) | Multi-objective perceptual quality | 770 |

SongBench uses frozen MuQ representations extracted from hidden layer 6.

### Hybrid reward

The hybrid objective combines general perceptual quality with music-specific instrumental and mixing quality.

$$
R_{\mathrm{SongBench}} =
\frac{
R_{\mathrm{Instrument}}+
R_{\mathrm{Mixing}}
}{2}
$$

$$
R_{\mathrm{hybrid}} =
\min\left(
\hat{R}_{\mathrm{AA-PQ}},
\hat{R}_{\mathrm{SongBench}}
\right)
$$

Taking the minimum of independently normalized reward components encourages balanced improvement across perceptual dimensions and limits optimization toward a single dominant reward.

---

## 💿 Fine-Tuning Dataset

Authentic historical recordings were partitioned at the recording level before extracting audio windows to prevent cross-partition leakage.

| Partition | Recordings | Audio windows |
|---|---:|---:|
| Training | 122 | 5,299 |
| Validation | 15 | 680 |
| Test | 16 | 688 |
| **Total** | **153** | **6,667** |

The fine-tuning collection is documented separately from the published [149-recording historical evaluation benchmark](https://doi.org/10.5281/zenodo.22737610).

---

## 📊 Evaluation

The experiments investigate whether reward optimization translates into perceptual improvements while preserving the original musical performance.

| Evaluation component | Purpose |
|---|---|
| Pretrained SAMECFM baseline | Establish performance before fine-tuning |
| Held-out historical recordings | Assess generalization to unseen recordings |
| Fixed-condition comparisons | Isolate the effect of parameter updates |
| Perceptual reward scores | Quantify improvement against the optimized objective |
| Cross-reward comparisons | Investigate generalization across perceptual dimensions |
| Synchronized listening comparisons | Identify audible improvements, artifacts and musical alterations |

The [interactive demo](https://historical-music-restoration-plus-f.vercel.app/) provides aligned listening comparisons across all four reward configurations.

> Reward improvements alone do not establish perceptual superiority or historical fidelity. Independent evaluation remains important for detecting reward-specific artifacts.

---

## 🗂️ Repository Layout

| File or directory | Purpose |
|---|---|
| [`prepare_data.sh`](prepare_data.sh) | Download and verify pretrained restoration weights |
| [`restor/`](restor/) | Core restoration architecture and implementation |
| [`config/`](config/) | Base model and four reward configurations |
| [`scripts/train_diffusion_nft.py`](scripts/train_diffusion_nft.py) | Candidate generation, reward scoring and actor optimization |
| [`scripts/infer_samecfm40_fos.sh`](scripts/infer_samecfm40_fos.sh) | Restoration inference |
| [`results/`](results/) | Aggregate evaluation results |
| [`demo/`](demo/) | Interactive listening comparisons and visualizations |
| [`docs/fine_tuning.md`](docs/fine_tuning.md) | Fine-tuning methodology and reproduction details |

---

## 🚀 Installation

Requires Python 3.11, a CUDA-compatible GPU and access to [SAME-L](https://huggingface.co/stabilityai/SAME-L).

```bash
git clone https://github.com/stevencho24/End-to-End_historical_music_restoration_PLUS_fine_tuning.git
cd End-to-End_historical_music_restoration_PLUS_fine_tuning

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e .
```

### Download pretrained weights

```bash
bash prepare_data.sh
```

### Run baseline restoration

```bash
scripts/infer_samecfm40_fos.sh \
  path/to/input.wav \
  output/restored
```

Input audio is converted to 44.1-kHz mono and processed using overlap-add reconstruction with 10 Euler steps.

---

## 🏋️ Running Diffusion-NFT Fine-Tuning

Configure the following environment variables.

| Variable | Description |
|---|---|
| `SAMECFM_TRAINING_CHECKPOINT` | Pretrained training checkpoint |
| `IA_SCORE_CSV` | Historical recording metadata |
| `IA_WINDOW_MANIFEST` | Historical audio window definitions |
| `DIFFUSION_NFT_OUTPUT_ROOT` | Fine-tuning output directory |
| `SONGBENCH_REPO` | External SongBench implementation |
| `SONGBENCH_CHECKPOINT` | Pretrained SongBench weights |

### Example AA-PQ training run

```bash
python -m torch.distributed.run \
  --nproc_per_node=4 scripts/train_diffusion_nft.py \
  --config config/diffusion_nft_aa_pq.yaml run \
  --target-iteration 1500 \
  --fixed-iteration
```

Replace the configuration and target iteration to reproduce the other reward experiments.

SongBench experiments require the external implementation at commit `9361b55`. Fine-tuning configurations also expect the original training checkpoint, which differs from the downloadable inference checkpoint.

See [Fine-Tuning Documentation](docs/fine_tuning.md) for additional dependencies and configuration details.

---

## 📦 Checkpoint Availability

Model weights are distributed through the [v1.1.0 GitHub Release](https://github.com/stevencho24/End-to-End_historical_music_restoration_PLUS_fine_tuning/releases/tag/v1.1.0).

| Model | Checkpoint | Listening examples |
|---|---|---|
| SAMECFM-40M | Available | Available |
| Diffusion-NFT — AA-PQ | Available | Available |
| Diffusion-NFT — Instrument | Unavailable | Available |
| Diffusion-NFT — Mixing | Unavailable | Available |
| Diffusion-NFT — Hybrid | Unavailable | Available |

Experiment configurations, retained audio outputs and provenance hashes are preserved for all four fine-tuning configurations.



## ⚠️ Limitations

- Perceptual reward models may introduce biases and encourage reward-specific artifacts.
- Generative restoration can modify fine musical details and cannot guarantee historically exact reconstruction.
- The fine-tuning experiments are exploratory extensions of the original research.
- Third-party models and datasets remain subject to their respective licenses.

---

## 📝 Citation

If you use the original restoration framework, please cite our paper.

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

The Diffusion-NFT experiments extend the original paper through additional master's thesis research.

---

## 📄 License

Released under the [MIT License](LICENSE). Third-party models, datasets and audio recordings retain their respective licenses.

ETH Zürich · Electrical Engineering and Information Technology

[GitHub](https://github.com/stevencho24) · [ORCID](https://orcid.org/0009-0008-0040-9312)
