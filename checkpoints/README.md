# Checkpoints

This directory is the stable local destination for released model weights.
Download the final paper model using the checkpoint setup script:

```bash
bash prepare_data.sh
```

The script downloads the `v1.1.0` GitHub Release asset, resumes interrupted
downloads, and verifies SHA-256 before installing it at:

```text
checkpoints/samecfm_40m_fos.pt
```

Expected SHA-256:

```text
2b13d250a66e3c640a52d3b5969951fd6d7a1336b5b5bd97770b28c5707f7ae3
```

Override `CHECKPOINT`, `CHECKPOINT_URL`, or `CHECKPOINT_SHA256` when
mirroring the release. The file is intentionally excluded from ordinary Git
history.

The released EMA checkpoint can also initialize a new training run:

```bash
INIT_CHECKPOINT=checkpoints/samecfm_40m_fos.pt \
scripts/train_samecfm40_fos.sh
```

This is a fresh optimizer run, not an optimizer-state resume.

## Fine-tuned checkpoint

Private release `v1.1.0` also provides `samecfm_40m_diffusion_nft_aa_pq_iter1500.pt` with SHA-256:

```text
e0d14a22f1e3b95bca40b533389cb48596324a624818471573f8bc5bb85bddcd
```

The selected SongBench Instrument, SongBench Mixing, and hybrid checkpoint binaries did not survive research-output cleanup; see [`docs/fine_tuning.md`](../docs/fine_tuning.md).
