# Exploratory Diffusion-NFT fine-tuning

This repository extends the released 40M SAMECFM model with the exploratory post-training ablation reported in the thesis. It is not a replacement for the FOS-trained model.

For each historical condition, the frozen old policy produces 24 candidates with 10 Euler steps. A frozen reward scores each candidate; rewards are centered within each condition, divided by the rollout reward standard deviation, clipped, and mapped to optimality probabilities. With implicit displacement `beta = 1`, the Diffusion-NFT loss moves high-reward candidates toward the positive prediction and low-reward candidates toward the negative prediction. The reference term keeps the actor close to the original 400k-step SAMECFM velocity field. Gradients pass only through the actor. The thesis runs updated the full actor; `lora.enabled` remains available for parameter-efficient reproduction.

The historical collection is split by recording, yielding 5,299 training windows from 122 recordings, 680 validation windows from 15 recordings, and 688 test windows from 16 recordings. No recording crosses partitions.

## Four thesis rewards

| Config | Reward | Selected iteration |
| --- | --- | ---: |
| `diffusion_nft_aa_pq.yaml` | AA-PQ | 1500 |
| `diffusion_nft_songbench_instrument.yaml` | SongBench Instrument | 1500 |
| `diffusion_nft_songbench_mixing.yaml` | SongBench Mixing | 1500 |
| `diffusion_nft_aa_pq_songbench.yaml` | minimum of independently normalized AA-PQ and mean SongBench Instrument/Mixing | 770 |

SongBench uses frozen MuQ hidden-state-6 features. Standalone SongBench Instrument+Mixing is intentionally not part of this four-method comparison.

Set `SAMECFM_TRAINING_CHECKPOINT`, `IA_SCORE_CSV`, `IA_WINDOW_MANIFEST`, and `DIFFUSION_NFT_OUTPUT_ROOT`. SongBench runs also require `SONGBENCH_REPO` at commit `9361b55` and `SONGBENCH_CHECKPOINT`. Then run, for example:

```bash
python -m torch.distributed.run --nproc_per_node=4 scripts/train_diffusion_nft.py \
  --config config/diffusion_nft_aa_pq.yaml run \
  --target-iteration 1500 --fixed-iteration
```

The release contains the selected AA-PQ iteration-1500 checkpoint. The selected Instrument-1500, Mixing-1500, and hybrid-770 binary checkpoints were lost when the untracked research-output directory was cleaned; they are therefore not release assets. Their retained thesis outputs, provenance hashes, and ten aligned excerpts remain in the demo.
