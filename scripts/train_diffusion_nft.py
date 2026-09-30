#!/usr/bin/env python3
"""Diffusion-NFT post-training for the 40M SAMECFM restoration model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torchaudio
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from restor.diffusion_nft import (  # noqa: E402
    diffusion_nft_loss,
    euler_sample,
    hybrid_optimality_probabilities,
    optimality_probabilities,
    paired_standardized_gain,
    rectified_flow_tuple,
    target_gain_reached,
    update_ema_,
    validate_group_counts,
)
from restor.diffusion_utils import normalize_latent, unnormalize_latent  # noqa: E402
from restor.models import build_codec, build_denoiser  # noqa: E402
from restor.diffusion_nft_rewards import build_reward_scorer  # noqa: E402
from restor.lora import (  # noqa: E402
    apply_all_projection_lora,
    assert_only_lora_trainable,
    load_lora_state_dict,
    lora_named_parameters,
    lora_state_dict,
)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def append_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    fieldnames = list(rows[0])
    if exists:
        with path.open(newline="", encoding="utf-8") as handle:
            existing_rows = list(csv.DictReader(handle))
            existing_fields = list(existing_rows[0]) if existing_rows else []
        legacy_aliases = {
            "distorted_aa_pq": "distorted_reward",
            "distorted_aa_pq_quartile": "distorted_reward_quartile",
            "aa_pq": "reward",
            "baseline_aa_pq": "baseline_reward",
            "aa_pq_delta": "reward_delta",
            "aa_pq_mean": "reward_mean",
            "aa_pq_median": "reward_median",
            "aa_pq_std": "reward_std",
            "aa_pq_q25": "reward_q25",
            "aa_pq_q75": "reward_q75",
            "aa_pq_delta_mean": "reward_delta_mean",
            "aa_pq_delta_bootstrap_low": "reward_delta_bootstrap_low",
            "aa_pq_delta_bootstrap_high": "reward_delta_bootstrap_high",
        }
        if any(field in legacy_aliases for field in existing_fields):
            existing_rows = [
                {legacy_aliases.get(key, key): value for key, value in row.items()}
                for row in existing_rows
            ]
            existing_fields = [legacy_aliases.get(field, field) for field in existing_fields]
            if "reward_name" in fieldnames:
                for row in existing_rows:
                    row["reward_name"] = "aa_pq"
                insertion = 2 if "n" in existing_fields else len(existing_fields)
                existing_fields.insert(insertion, "reward_name")
        if existing_fields != fieldnames:
            if not set(existing_fields).issubset(fieldnames):
                raise ValueError(f"CSV schema mismatch for {path}")
            temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
            with temporary.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows([
                    {field: row.get(field, "") for field in fieldnames}
                    for row in existing_rows
                ])
            os.replace(temporary, path)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    def expand(value: Any) -> Any:
        if isinstance(value, str):
            return os.path.expandvars(os.path.expanduser(value))
        if isinstance(value, list):
            return [expand(item) for item in value]
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        return value

    return expand(raw)


def ema_state_from_checkpoint(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    state = checkpoint.get("ema_denoiser")
    if state is None:
        return checkpoint["denoiser"]
    return {
        key.removeprefix("module."): value
        for key, value in state.items()
        if key.startswith("module.")
    }


def distributed_setup() -> tuple[int, int, int, torch.device]:
    if "RANK" not in os.environ:
        return 0, 1, 0, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    return dist.get_rank(), dist.get_world_size(), local_rank, torch.device("cuda", local_rank)


def all_gather_1d(value: torch.Tensor, world_size: int) -> torch.Tensor:
    if world_size == 1:
        return value
    gathered = [torch.empty_like(value) for _ in range(world_size)]
    dist.all_gather(gathered, value)
    return torch.cat(gathered)


def all_gather_objects(value: Any, world_size: int) -> list[Any]:
    if world_size == 1:
        return [value]
    gathered: list[Any] = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, value)
    return gathered


def raw_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


class Pilot:
    def __init__(self, config_path: Path):
        self.config_path = config_path.resolve()
        self.cfg = load_yaml(self.config_path)
        self.rank, self.world_size, self.local_rank, self.device = distributed_setup()
        self.primary = self.rank == 0
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        visible_devices = [item.strip() for item in visible.split(",") if item.strip()]
        if self.world_size not in {3, 4}:
            raise RuntimeError(
                f"DiffusionNFT pilot requires three or four ranks, got {self.world_size}"
            )
        if len(visible_devices) != self.world_size:
            raise RuntimeError(
                f"CUDA_VISIBLE_DEVICES={visible!r} exposes {len(visible_devices)} devices "
                f"for world size {self.world_size}"
            )
        if self.device.type != "cuda":
            raise RuntimeError("AA-PQ DiffusionNFT requires CUDA")
        torch.set_float32_matmul_precision("high")
        torch.manual_seed(int(self.cfg["seed"]) + self.rank)
        random.seed(int(self.cfg["seed"]) + self.rank)
        np.random.seed(int(self.cfg["seed"]) + self.rank)

        self.output = Path(self.cfg["output_dir"])
        if self.primary:
            self.output.mkdir(parents=True, exist_ok=True)
            (self.output / "checkpoints").mkdir(exist_ok=True)
            (self.output / "tensorboard").mkdir(exist_ok=True)
            shutil.copy2(self.config_path, self.output / "config.yaml")
        dist.barrier()
        self.writer = SummaryWriter(self.output / "tensorboard") if self.primary else None

        checkpoint_path = Path(self.cfg["checkpoint"])
        if self.primary:
            actual_hash = sha256(checkpoint_path)
            if actual_hash != self.cfg["checkpoint_sha256"]:
                raise RuntimeError(f"Checkpoint SHA-256 mismatch: {actual_hash}")
        dist.barrier()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.base_checkpoint = checkpoint
        model_cfg = checkpoint["config"]["denoiser"]
        if model_cfg.get("type") != "cfm_40m":
            raise ValueError("Base checkpoint is not CFM-40M")
        initial_state = ema_state_from_checkpoint(checkpoint)

        self.actor = build_denoiser(model_cfg, 256).to(self.device)
        self.actor.load_state_dict(initial_state)
        self.old = build_denoiser(model_cfg, 256).to(self.device)
        self.old.load_state_dict(initial_state)
        self.reference = build_denoiser(model_cfg, 256).to(self.device)
        self.reference.load_state_dict(initial_state)
        self.actor_ema = build_denoiser(model_cfg, 256).to(self.device)
        self.actor_ema.load_state_dict(initial_state)
        self.lora_config = self.cfg.get("lora", {})
        self.lora_enabled = bool(self.lora_config.get("enabled", False))
        self.lora_targets: list[str] = []
        if self.lora_enabled:
            rank = int(self.lora_config["rank"])
            alpha = float(self.lora_config["alpha"])
            self.lora_targets = apply_all_projection_lora(self.actor, rank, alpha)
            old_targets = apply_all_projection_lora(self.old, rank, alpha)
            ema_targets = apply_all_projection_lora(self.actor_ema, rank, alpha)
            if self.lora_targets != old_targets or self.lora_targets != ema_targets:
                raise RuntimeError("Actor, old policy, and EMA received different LoRA targets")
            self.lora_trainable_parameters, self.actor_parameter_count = (
                assert_only_lora_trainable(self.actor)
            )
        else:
            self.lora_trainable_parameters = sum(
                parameter.numel() for parameter in self.actor.parameters()
            )
            self.actor_parameter_count = self.lora_trainable_parameters
        for model in (self.old, self.reference, self.actor_ema):
            model.requires_grad_(False).eval()
        self.actor = DistributedDataParallel(
            self.actor, device_ids=[self.local_rank], output_device=self.local_rank,
            broadcast_buffers=False,
        )
        tcfg = self.cfg["training"]
        optimizer_parameters = (
            list(lora_named_parameters(raw_model(self.actor)).values())
            if self.lora_enabled else list(self.actor.parameters())
        )
        self.optimizer = torch.optim.AdamW(
            optimizer_parameters, lr=float(tcfg["learning_rate"]),
            betas=tuple(tcfg["adam_betas"]), weight_decay=float(tcfg["weight_decay"]),
        )
        self.latent_mean = checkpoint["latent_mean"].to(self.device)
        self.latent_std = checkpoint["latent_std"].to(self.device)

        self.codec = build_codec("same_l", self.device)
        self.codec.eval().requires_grad_(False)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self.reward_scorer = build_reward_scorer(self.cfg, self.device)
        self.reward_name = self.reward_scorer.name

        self.data_mode = self.cfg.get("data_mode", "paired_precomputed")
        if self.data_mode == "ia_historical":
            self._load_historical_data()
        else:
            self.train_dir = Path(self.cfg["train_dir"])
            self.validation_dir = Path(self.cfg["validation_dir"])
            self.train_meta = torch.load(
                self.train_dir / "metadata.pt", map_location="cpu", weights_only=False
            )
            self.validation_meta = torch.load(
                self.validation_dir / "metadata.pt", map_location="cpu", weights_only=False
            )
            self._validate_data_separation()
        self.validation_panel = self._build_validation_panel()
        self._annotate_validation_panel()
        if self.primary:
            atomic_json(self.output / "validation_panel.json", self.validation_panel)
        self.iteration = 0
        self.last_evaluation_component_guardrails_pass = True
        self.last_rollout_provenance: dict[str, Any] | None = None
        self._try_resume()
        self._assert_ddp_actor_agreement()

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

    def _validate_data_separation(self) -> None:
        train_windows = set(map(int, self.train_meta["train_windows"]))
        validation_windows = set(map(int, self.validation_meta["validate_windows"]))
        if train_windows & validation_windows:
            raise RuntimeError("Train and validation window IDs overlap")
        if self.train_dir.resolve() == self.validation_dir.resolve():
            raise RuntimeError("Train and validation roots are identical")
        if self.train_meta.get("split_audit", {}).get("no_train_validation_interval_overlap") is not True:
            raise RuntimeError("Dataset metadata does not certify leakless interval separation")

    def _load_historical_data(self) -> None:
        score_path = Path(self.cfg["historical_score_csv"])
        manifest_path = Path(self.cfg["historical_window_manifest"])
        with score_path.open(newline="", encoding="utf-8-sig") as handle:
            score_rows = list(csv.DictReader(handle))
        identifiers = [row["source_identifier"] for row in score_rows]
        if len(score_rows) != 153 or len(set(identifiers)) != 153:
            raise RuntimeError("Historical score manifest must contain 153 unique songs")
        if {row["metric"] for row in score_rows} != {"hf-pq"}:
            raise RuntimeError("Historical score manifest is not uniformly HF/AA-PQ")

        # Rank songs by the base checkpoint's score, then randomize within local
        # score blocks. Each ten-song block contributes 8/1/1 songs, preserving
        # the score distribution while producing an exact 122/15/16 split.
        ranked = sorted(score_rows, key=lambda row: float(row["hf_pq"]))
        rng = random.Random(int(self.cfg["seed"]) + 153)
        split_ids = {"train": [], "validation": [], "test": []}
        for start in range(0, len(ranked), 10):
            block = ranked[start : start + 10]
            rng.shuffle(block)
            if len(block) == 10:
                split_ids["train"].extend(row["source_identifier"] for row in block[:8])
                split_ids["validation"].append(block[8]["source_identifier"])
                split_ids["test"].append(block[9]["source_identifier"])
            else:
                split_ids["train"].extend(row["source_identifier"] for row in block[:2])
                split_ids["test"].extend(row["source_identifier"] for row in block[2:])
        expected = self.cfg["split"]
        for name, key in (("train", "train_songs"), ("validation", "validation_songs"), ("test", "test_songs")):
            if len(split_ids[name]) != int(expected[key]):
                raise RuntimeError(f"Historical {name} split has {len(split_ids[name])} songs")
        if set(split_ids["train"]) & set(split_ids["validation"]) or set(split_ids["train"]) & set(split_ids["test"]) or set(split_ids["validation"]) & set(split_ids["test"]):
            raise RuntimeError("Historical song split overlaps")

        with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
            windows = [row for row in csv.DictReader(handle) if row["status"] == "complete"]
        window_ids = {row["source_identifier"] for row in windows}
        if window_ids != set(identifiers):
            raise RuntimeError("Historical score and five-second window manifests have different songs")
        id_sets = {name: set(values) for name, values in split_ids.items()}
        self.historical_windows = {
            name: [row for row in windows if row["source_identifier"] in id_set]
            for name, id_set in id_sets.items()
        }
        self.historical_song_ids = split_ids
        if self.primary:
            split_payload = {
                "format": "ia_historical_song_split_v1",
                "seed": int(self.cfg["seed"]) + 153,
                "score_manifest": str(score_path),
                "window_manifest": str(manifest_path),
                "partitions": {
                    name: {
                        "song_count": len(values),
                        "window_count": len(self.historical_windows[name]),
                        "source_identifiers": sorted(values),
                    }
                    for name, values in split_ids.items()
                },
            }
            atomic_json(self.output / "historical_song_split.json", split_payload)

    def _build_validation_panel(self) -> list[dict[str, Any]]:
        count = int(self.cfg["evaluation"]["fixed_conditions"])
        if self.data_mode == "ia_historical":
            by_song: dict[str, list[dict[str, str]]] = {}
            for row in self.historical_windows["validation"]:
                by_song.setdefault(row["source_identifier"], []).append(row)
            for rows in by_song.values():
                rows.sort(key=lambda row: float(row["start_seconds"]))
            rng = random.Random(int(self.cfg["seed"]) + 991)
            for rows in by_song.values():
                rng.shuffle(rows)
            song_ids = sorted(by_song)
            panel = []
            offsets = {song_id: 0 for song_id in song_ids}
            while len(panel) < count:
                for song_id in song_ids:
                    rows = by_song[song_id]
                    row = rows[offsets[song_id] % len(rows)]
                    offsets[song_id] += 1
                    panel.append({
                        **row,
                        "panel_index": len(panel),
                        "source_dataset": "InternetArchive78rpm",
                        "source_family": "historical_unpaired",
                        "source_recording_id": song_id,
                        "degradation_idx": 0,
                    })
                    if len(panel) == count:
                        break
            return panel
        records = [tuple(map(int, row)) for row in self.validation_meta["validate_window_records"]]
        rng = random.Random(int(self.cfg["seed"]) + 991)
        rng.shuffle(records)
        selected: list[tuple[int, int, int]] = []
        used_sources: set[int] = set()
        for record in records:
            if record[1] not in used_sources:
                selected.append(record)
                used_sources.add(record[1])
            if len(selected) == count:
                break
        if len(selected) < count:
            for record in records:
                if record not in selected:
                    selected.append(record)
                if len(selected) == count:
                    break
        panel = []
        for index, (window_id, source_idx, source_window_idx) in enumerate(selected):
            degradation = index % int(self.validation_meta["degradations_per_clean"])
            panel.append({
                "panel_index": index,
                "window_id": window_id,
                "source_idx": source_idx,
                "source_window_idx": source_window_idx,
                "degradation_idx": degradation,
                "source_dataset": self.validation_meta["source_datasets"][source_idx],
                "source_family": self.validation_meta["source_families"][source_idx],
                "source_recording_id": self.validation_meta["source_recording_ids"][source_idx],
            })
        return panel

    @torch.no_grad()
    def _annotate_validation_panel(self) -> None:
        local_rows = self.validation_panel[self.rank :: self.world_size]
        local_latents = [
            self._load_condition(getattr(self, "validation_dir", Path(".")), row)[0]
            for row in local_rows
        ]
        local_scores = self._score_audio(self._decode(torch.stack(local_latents).to(self.device))).cpu()
        local_annotations = [
            (int(row["panel_index"]), float(score))
            for row, score in zip(local_rows, local_scores)
        ]
        gathered = all_gather_objects(local_annotations, self.world_size)
        scores_by_index = dict(item for part in gathered for item in part)
        ordered = np.array([scores_by_index[index] for index in range(len(self.validation_panel))])
        boundaries = np.quantile(ordered, [0.25, 0.5, 0.75])
        for row in self.validation_panel:
            score = scores_by_index[int(row["panel_index"])]
            row["distorted_reward"] = score
            row["distorted_reward_quartile"] = int(np.searchsorted(boundaries, score, side="right") + 1)

    @staticmethod
    def _pair_path(root: Path, window_id: int, degradation: int) -> Path:
        return root / f"window_{window_id:06d}_degradation_{degradation:02d}.pt"

    def _load_condition(self, root: Path, row: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.data_mode == "ia_historical":
            payload = torch.load(row["embedding_file"], map_location="cpu", weights_only=True)
            raw = payload["same_l_embedding"].float()
            if tuple(raw.shape) != (256, 54):
                raise RuntimeError(f"Unexpected historical latent shape {tuple(raw.shape)}")
            normalized = normalize_latent(
                raw.unsqueeze(0), self.latent_mean.cpu(), self.latent_std.cpu()
            ).squeeze(0)
            return normalized, normalized
        pair = torch.load(
            self._pair_path(root, int(row["window_id"]), int(row["degradation_idx"])),
            map_location="cpu", weights_only=False,
        )
        return pair["z_cond"].float(), pair["z_clean"].float()

    def _score_audio_with_diagnostics(
        self, audio: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        scores, diagnostics = self.reward_scorer.score(audio)
        if scores.shape != (len(audio),) or not torch.isfinite(scores).all():
            raise RuntimeError(f"{self.reward_name} returned invalid reward scores")
        checked: dict[str, torch.Tensor] = {}
        for name, values in diagnostics.items():
            if values.shape != scores.shape or not torch.isfinite(values).all():
                raise RuntimeError(
                    f"{self.reward_name} returned invalid diagnostic {name!r}"
                )
            checked[name] = values.to(self.device, dtype=torch.float32)
        return scores.to(self.device, dtype=torch.float32), checked

    def _score_audio(self, audio: torch.Tensor) -> torch.Tensor:
        return self._score_audio_with_diagnostics(audio)[0]

    def _decode(self, normalized_latents: torch.Tensor) -> torch.Tensor:
        batch_size = int(self.cfg["rollout"]["decode_batch_size"])
        decoded = []
        for start in range(0, len(normalized_latents), batch_size):
            latent = unnormalize_latent(
                normalized_latents[start : start + batch_size],
                self.latent_mean, self.latent_std,
            )
            decoded.append(self.codec.decode(latent).detach().float().cpu()[..., :220_500])
        return torch.cat(decoded)

    def _sample_with_seeds(
        self, model: torch.nn.Module, condition: torch.Tensor, seeds: list[int]
    ) -> torch.Tensor:
        noise = []
        for seed in seeds:
            generator = torch.Generator(device=self.device).manual_seed(seed)
            noise.append(torch.randn(condition.shape[1:], device=self.device, generator=generator))
        initial_noise = torch.stack(noise).to(condition.dtype)
        return euler_sample(
            model, condition, initial_noise, steps=int(self.cfg["rollout"]["euler_steps"])
        )

    def _training_conditions(self, iteration: int, total_groups: int) -> list[dict[str, Any]]:
        if self.data_mode == "ia_historical":
            by_song: dict[str, list[dict[str, str]]] = {}
            for row in self.historical_windows["train"]:
                by_song.setdefault(row["source_identifier"], []).append(row)
            rng = random.Random(int(self.cfg["seed"]) + 10_000 * iteration)
            song_ids = rng.sample(sorted(by_song), total_groups)
            return [
                {
                    **rng.choice(by_song[song_id]),
                    "group_id": group_index,
                    "source_recording_id": song_id,
                }
                for group_index, song_id in enumerate(song_ids)
            ]
        records = self.train_meta["train_window_records"]
        rng = random.Random(int(self.cfg["seed"]) + 10_000 * iteration)
        choices = rng.sample(range(len(records)), total_groups)
        output = []
        for group_index, choice in enumerate(choices):
            window_id, source_idx, source_window_idx = map(int, records[choice])
            output.append({
                "group_id": group_index,
                "window_id": window_id,
                "source_idx": source_idx,
                "source_window_idx": source_window_idx,
                "degradation_idx": rng.randrange(int(self.train_meta["degradations_per_clean"])),
            })
        return output

    @torch.no_grad()
    def collect_rollout(
        self, *, iteration: int, groups_per_iteration: int | None = None,
        validation: bool = False,
    ) -> dict[str, torch.Tensor]:
        k = int(self.cfg["rollout"]["candidates_per_group"])
        total_groups = groups_per_iteration or int(self.cfg["rollout"]["groups_per_iteration"])
        if total_groups % self.world_size:
            raise ValueError("group count must divide evenly across ranks")
        if validation:
            conditions = [dict(row, group_id=i) for i, row in enumerate(self.validation_panel[:total_groups])]
            root = getattr(self, "validation_dir", Path("."))
        else:
            conditions = self._training_conditions(iteration, total_groups)
            root = getattr(self, "train_dir", Path("."))
        local_conditions = conditions[self.rank :: self.world_size]
        condition_batches, rollout_batches, reward_batches, group_batches, seed_batches = [], [], [], [], []
        diagnostic_batches: dict[str, list[torch.Tensor]] = {}
        local_source_ids: list[str] = []
        local_window_ids: list[str] = []
        for row in local_conditions:
            z_cond, _ = self._load_condition(root, row)
            z_cond = z_cond.to(self.device).unsqueeze(0).repeat(k, 1, 1)
            seeds = [
                int(self.cfg["seed"]) + iteration * 1_000_000 + int(row["group_id"]) * 1_000 + index
                for index in range(k)
            ]
            restored = self._sample_with_seeds(self.old, z_cond, seeds)
            scores, diagnostics = self._score_audio_with_diagnostics(self._decode(restored))
            for name, values in diagnostics.items():
                diagnostic_batches.setdefault(name, []).append(values)
            condition_batches.append(z_cond.cpu())
            rollout_batches.append(restored.cpu())
            reward_batches.append(scores)
            group_batches.append(torch.full((k,), int(row["group_id"]), device=self.device, dtype=torch.long))
            seed_batches.append(torch.tensor(seeds, dtype=torch.long))
            source_id = str(row.get("source_recording_id", row.get("source_idx", "unknown")))
            window_id = str(row.get("window_id", row.get("global_window_index", "unknown")))
            local_source_ids.extend([source_id] * k)
            local_window_ids.extend([window_id] * k)
        local_rewards = torch.cat(reward_batches)
        local_groups = torch.cat(group_batches)
        local_seeds = torch.cat(seed_batches).to(self.device)
        global_rewards = all_gather_1d(local_rewards, self.world_size)
        global_groups = all_gather_1d(local_groups, self.world_size)
        global_seeds = all_gather_1d(local_seeds, self.world_size)
        global_diagnostics = {
            name: all_gather_1d(torch.cat(values), self.world_size).cpu()
            for name, values in diagnostic_batches.items()
        }
        global_source_ids = [
            value for part in all_gather_objects(local_source_ids, self.world_size) for value in part
        ]
        global_window_ids = [
            value for part in all_gather_objects(local_window_ids, self.world_size) for value in part
        ]
        validate_group_counts(global_groups, k)
        if self.reward_name == "aa_pq_songbench_instrument_mixing":
            transformed, hybrid_diagnostics = hybrid_optimality_probabilities(
                global_diagnostics["aa_pq"].to(self.device),
                global_diagnostics["instrument_mixing"].to(self.device),
                global_groups,
                disagreement_weight=float(
                    self.cfg["reward"].get("disagreement_weight", 0.1)
                ),
                recenter_combined=bool(
                    self.cfg["reward"].get("recenter_combined", False)
                ),
                eps=float(self.cfg["training"]["reward_epsilon"]),
            )
            global_diagnostics.update({
                name: values.detach().cpu()
                for name, values in hybrid_diagnostics.items()
            })
            global_rewards = transformed.raw
            local_rewards = global_rewards[
                self.rank * local_rewards.numel() : (self.rank + 1) * local_rewards.numel()
            ]
        else:
            transformed = optimality_probabilities(
                global_rewards, global_groups,
                eps=float(self.cfg["training"]["reward_epsilon"]),
            )
        local_start = self.rank * local_rewards.numel()
        local_stop = local_start + local_rewards.numel()
        if transformed.global_std <= float(self.cfg["training"]["reward_epsilon"]):
            raise RuntimeError("Global reward standard deviation is below the safety floor")
        if transformed.clipped_fraction > float(self.cfg["training"]["max_reward_saturation_fraction"]):
            raise RuntimeError("Reward saturation fraction exceeds the safety limit")
        return {
            "z_cond": torch.cat(condition_batches),
            "z_rollout": torch.cat(rollout_batches),
            "raw_reward": local_rewards.cpu(),
            "group_id": local_groups.cpu(),
            "seed": torch.cat(seed_batches),
            "optimality": transformed.probability[local_start:local_stop].cpu(),
            "global_raw_reward": global_rewards.cpu(),
            "global_group_id": global_groups.cpu(),
            "global_seed": global_seeds.cpu(),
            "global_source_id": global_source_ids,
            "global_window_id": global_window_ids,
            "global_centered": transformed.centered.cpu(),
            "global_normalized": transformed.normalized.cpu(),
            "global_optimality": transformed.probability.cpu(),
            "global_std": transformed.global_std.cpu(),
            "global_reward_diagnostics": global_diagnostics,
            "clipped_fraction": transformed.clipped_fraction.cpu(),
            "zero_variance_fraction": transformed.zero_variance_fraction.cpu(),
        }

    def _real_gradient_preflight(self, rollout: dict[str, torch.Tensor]) -> float:
        self.actor.train()
        z_cond = rollout["z_cond"][:2].to(self.device)
        z_clean = rollout["z_rollout"][:2].to(self.device)
        probability = rollout["optimality"][:2].to(self.device)
        t = torch.tensor([0.25, 0.75], device=self.device)
        noise = torch.randn_like(z_clean)
        z_t, target = rectified_flow_tuple(z_clean, t, noise)
        with torch.no_grad():
            old = self.old(z_t, t, z_cond)
            reference = self.reference(z_t, t, z_cond)
        actor = self.actor(z_t, t, z_cond)
        loss, _ = diffusion_nft_loss(
            actor, old, target, probability,
            implicit_beta=float(self.cfg["training"]["implicit_beta"]),
            reference_velocity=reference,
            reference_coefficient=float(self.cfg["training"]["reference_coefficient"]),
        )
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in self.actor.parameters() if parameter.requires_grad],
            float("inf"),
        )
        self.optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(norm) or norm <= 0:
            raise RuntimeError(f"Invalid real-model gradient norm: {norm}")
        return float(norm)

    def preflight(self) -> None:
        torch.cuda.reset_peak_memory_stats(self.device)
        rollout = self.collect_rollout(iteration=0, groups_per_iteration=24, validation=True)
        grad_norm = self._real_gradient_preflight(rollout)
        peak_memory = torch.tensor(
            torch.cuda.max_memory_allocated(self.device) / (1024 ** 3),
            device=self.device, dtype=torch.float64,
        )
        dist.all_reduce(peak_memory, op=dist.ReduceOp.MAX)
        free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
        observed_memory = torch.tensor(
            (total_bytes - free_bytes) / (1024 ** 3),
            device=self.device, dtype=torch.float64,
        )
        dist.all_reduce(observed_memory, op=dist.ReduceOp.MAX)
        maximum_memory = self.cfg["training"].get("maximum_peak_allocated_memory_gib")
        # This limit applies to allocations made by the NFT job itself. Other
        # processes on a shared GPU are handled by the launcher's free-VRAM
        # gate and must not be counted again as this job's memory footprint.
        if maximum_memory is not None and float(peak_memory) >= float(maximum_memory):
            raise RuntimeError(
                f"Preflight job CUDA allocation exceeded the configured "
                f"{float(maximum_memory):.2f}-GiB limit: "
                f"job_peak={float(peak_memory):.2f} GiB, "
                f"total_observed={float(observed_memory):.2f} GiB"
            )
        rewards = rollout["global_raw_reward"]
        groups = rollout["global_group_id"]
        group_stds, group_ranges = [], []
        group_is_zero: dict[int, bool] = {}
        for group_id in torch.unique(groups):
            values = rewards[groups == group_id]
            group_stds.append(float(values.std(unbiased=False)))
            group_ranges.append(float(values.max() - values.min()))
            group_is_zero[int(group_id)] = bool(
                values.std(unbiased=False) <= float(self.cfg["training"]["reward_epsilon"])
            )
        stratum_zero_variance: dict[str, float] = {}
        for field in ("source_dataset", "source_family", "distorted_reward_quartile"):
            strata: dict[str, list[bool]] = {}
            for group_id, row in enumerate(self.validation_panel[:24]):
                strata.setdefault(str(row[field]), []).append(group_is_zero[group_id])
            for name, flags in strata.items():
                stratum_zero_variance[f"{field}={name}"] = float(np.mean(flags))
        summary = {
            "status": "pass",
            "world_size": self.world_size,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_device": str(self.device),
            "gpu_name": torch.cuda.get_device_name(self.device),
            "checkpoint": self.cfg["checkpoint"],
            "checkpoint_sha256": self.cfg["checkpoint_sha256"],
            "reward_name": self.reward_name,
            "groups": len(group_stds),
            "candidates_per_group": int(self.cfg["rollout"]["candidates_per_group"]),
            "raw_reward_mean": float(rewards.mean()),
            "raw_reward_std": float(rollout["global_std"]),
            "zero_variance_fraction": float(rollout["zero_variance_fraction"]),
            "median_group_range": float(np.median(group_ranges)),
            "mean_group_std": float(np.mean(group_stds)),
            "clipped_fraction": float(rollout["clipped_fraction"]),
            "real_gradient_norm": grad_norm,
            "peak_allocated_memory_gib": float(peak_memory),
            "total_observed_memory_gib": float(observed_memory),
            "lora_enabled": self.lora_enabled,
            "lora_rank": int(self.lora_config.get("rank", 0)),
            "lora_alpha": float(self.lora_config.get("alpha", 0.0)),
            "lora_target_count": len(self.lora_targets),
            "trainable_parameter_count": self.lora_trainable_parameters,
            "actor_parameter_count": self.actor_parameter_count,
            "finite": bool(torch.isfinite(rewards).all()),
            "stratum_zero_variance_fraction": stratum_zero_variance,
        }
        gates = self.cfg["gates"]
        discrimination_pass = (
            summary["zero_variance_fraction"] <= float(gates["maximum_zero_variance_fraction"])
            and summary["median_group_range"] >= float(gates["minimum_median_group_range"])
            and summary["mean_group_std"] >= float(gates["minimum_mean_group_std"])
            and summary["finite"]
        )
        summary["status"] = "pass" if discrimination_pass else "fail"
        stability_pass = bool(
            summary["finite"]
            and stratum_zero_variance
            and max(stratum_zero_variance.values())
            <= float(gates["maximum_stratum_zero_variance_fraction"])
        )
        if self.primary:
            atomic_json(self.output / "preflight.json", summary)
            gate_summary = self._base_gate_summary()
            gate_summary["within_input_discrimination"] = {
                "status": summary["status"], "values": summary,
            }
            gate_summary["stability"] = {
                "status": "pass" if stability_pass else "fail",
                "values": {"stratum_zero_variance_fraction": stratum_zero_variance},
                "note": "Preflight stratum coverage passed; the RL trend criteria remain pending.",
            }
            atomic_json(self.output / "four_gate_summary.json", gate_summary)
            print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
            if self.reward_name == "bigvgan_cqtd":
                self._cqtd_preflight_analysis(rollout)
        dist.barrier()
        if not discrimination_pass or not stability_pass:
            raise RuntimeError("Reward-readiness preflight failed")

    @torch.no_grad()
    def _cqtd_preflight_analysis(self, rollout: dict[str, torch.Tensor]) -> None:
        """Create CQTD domain checks and stochastic top/bottom listening examples."""

        def load_audio(path: str | Path) -> torch.Tensor:
            wave, rate = torchaudio.load(path)
            wave = wave.mean(0, keepdim=True)
            if rate != 44_100:
                wave = torchaudio.functional.resample(wave, rate, 44_100)
            if wave.shape[-1] < 220_500:
                wave = torch.nn.functional.pad(wave, (0, 220_500 - wave.shape[-1]))
            return wave[..., :220_500]

        analysis = self.output / "preflight_cqtd"
        audio_dir = analysis / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        rows = self.validation_panel[:8]
        historical = torch.stack([load_audio(row["matching_audio_file"]) for row in rows])
        condition = torch.stack([self._load_condition(Path("."), row)[0] for row in rows]).to(
            self.device
        )
        seeds = [int(self.cfg["seed"]) + 900_000_000 + index for index in range(len(rows))]
        baseline = self._decode(self._sample_with_seeds(self.actor_ema, condition, seeds))
        lowpass = torchaudio.functional.lowpass_biquad(baseline, 44_100, 4_000.0)
        blurred = torch.nn.functional.avg_pool1d(
            baseline.flatten(0, 1), kernel_size=257, stride=1, padding=128
        ).reshape_as(baseline)
        clean_manifest = Path(self.cfg["reward"]["clean_reference_manifest"])
        with clean_manifest.open(newline="", encoding="utf-8") as handle:
            clean_rows = list(csv.DictReader(handle))[:8]
        clean = torch.stack([load_audio(row["audio_path"]) for row in clean_rows])

        score_rows: list[dict[str, Any]] = []
        for category, audio in (
            ("historical_input", historical),
            ("baseline_cfm40", baseline),
            ("baseline_lowpass_4khz", lowpass),
            ("baseline_temporal_blur_257", blurred),
            ("clean_orchestral", clean),
        ):
            scores, diagnostics = self._score_audio_with_diagnostics(audio)
            for index, score in enumerate(scores.cpu()):
                path = audio_dir / f"{category}_{index:02d}.wav"
                torchaudio.save(path, audio[index].cpu(), 44_100)
                score_rows.append({
                    "category": category,
                    "index": index,
                    "reward": float(score),
                    "rms_dbfs": float(
                        20 * torch.log10(audio[index].float().square().mean().sqrt() + 1e-12)
                    ),
                    "peak": float(audio[index].abs().max()),
                    **{
                        name: float(values[index].cpu())
                        for name, values in diagnostics.items()
                    },
                    "audio_path": str(path),
                })
        score_path = analysis / "domain_comparison.csv"
        with score_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(score_rows[0]))
            writer.writeheader()
            writer.writerows(score_rows)

        candidate_audio = self._decode(rollout["z_rollout"][:24].to(self.device))
        candidate_scores = rollout["raw_reward"][:24]
        order = torch.argsort(candidate_scores, descending=True)
        selected = torch.cat([order[:3], order[-3:]])
        ranking_rows = []
        for position, candidate_index in enumerate(selected.tolist()):
            side = "top" if position < 3 else "bottom"
            path = audio_dir / f"stochastic_{side}_{position % 3 + 1}_{candidate_index:02d}.wav"
            torchaudio.save(path, candidate_audio[candidate_index], 44_100)
            ranking_rows.append({
                "side": side,
                "candidate_index": candidate_index,
                "reward": float(candidate_scores[candidate_index]),
                "audio_path": str(path),
            })
        ranking_path = analysis / "stochastic_top_bottom.csv"
        with ranking_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(ranking_rows[0]))
            writer.writeheader()
            writer.writerows(ranking_rows)

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True, sharey=True)
        for axis, row, candidate_index in zip(axes.flat, ranking_rows, selected.tolist()):
            axis.specgram(
                candidate_audio[candidate_index].flatten().numpy(),
                NFFT=2048, Fs=44_100, noverlap=1536,
            )
            axis.set_title(f"{row['side']} reward={row['reward']:.4f}")
            axis.set_ylim(0, 22_050)
        fig.tight_layout()
        fig.savefig(analysis / "stochastic_top_bottom_spectrograms.png", dpi=180)
        plt.close(fig)
        category_means = {
            category: float(np.mean([
                row["reward"] for row in score_rows if row["category"] == category
            ]))
            for category in {row["category"] for row in score_rows}
        }
        atomic_json(analysis / "summary.json", {
            "category_reward_means": category_means,
            "lowpass_below_baseline": (
                category_means["baseline_lowpass_4khz"]
                < category_means["baseline_cfm40"]
            ),
            "blur_below_baseline": (
                category_means["baseline_temporal_blur_257"]
                < category_means["baseline_cfm40"]
            ),
            "stochastic_examples": ranking_rows,
        })

    def _base_gate_summary(self) -> dict[str, Any]:
        return {
            "human_alignment": {
                "status": "manual_pending",
                "reward_name": self.reward_name,
                "qualification": "Fresh anchor-filtered GoListen analysis has not yet been imported.",
            },
            "within_input_discrimination": {"status": "not_run"},
            "stability": {"status": "not_run"},
            "reward_hacking_audit": {
                "status": "manual_pending",
                "required_agreements": int(self.cfg["gates"]["manual_minimum_agreement"]),
            },
        }

    def _train_one_iteration(self, rollout: dict[str, torch.Tensor]) -> dict[str, float]:
        self.actor.train()
        tcfg = self.cfg["training"]
        batch_size = int(tcfg["per_gpu_batch_size"])
        time_count = int(tcfg["forward_time_points"])
        count = len(rollout["z_rollout"])
        if count % batch_size:
            raise RuntimeError("Local rollout count is not divisible by the train batch")
        micro_batches = count // batch_size
        backward_count = micro_batches * time_count
        self.optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(int(self.cfg["seed"]) + 100_000_000 + self.iteration * 100 + self.rank)
        totals: dict[str, float] = {}
        backward_index = 0
        time_grid = torch.linspace(0.1, 0.9, time_count, device=self.device)
        for start in range(0, count, batch_size):
            z_cond = rollout["z_cond"][start : start + batch_size].to(self.device)
            z_clean = rollout["z_rollout"][start : start + batch_size].to(self.device)
            probability = rollout["optimality"][start : start + batch_size].to(self.device)
            for t_value in time_grid:
                backward_index += 1
                t = t_value.expand(batch_size)
                noise = torch.randn_like(z_clean)
                z_t, target = rectified_flow_tuple(z_clean, t, noise)
                with torch.no_grad():
                    old_velocity = self.old(z_t, t, z_cond)
                    reference_velocity = self.reference(z_t, t, z_cond)
                actor_velocity = self.actor(z_t, t, z_cond)
                loss, stats = diffusion_nft_loss(
                    actor_velocity, old_velocity, target, probability,
                    implicit_beta=float(tcfg["implicit_beta"]),
                    reference_velocity=reference_velocity,
                    reference_coefficient=float(tcfg["reference_coefficient"]),
                )
                (loss / backward_count).backward()
                for key, value in stats.items():
                    totals[key] = totals.get(key, 0.0) + float(value) / backward_count
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in self.actor.parameters() if parameter.requires_grad],
            float(tcfg["max_grad_norm"]),
        )
        if not torch.isfinite(grad_norm):
            raise RuntimeError("Gradient norm is non-finite")
        self.optimizer.step()
        self._assert_ddp_actor_agreement()
        update_ema_(self.actor_ema, raw_model(self.actor), float(tcfg["actor_ema_decay"]))
        next_iteration = self.iteration + 1
        old_decay = min(0.001 * next_iteration, 0.5)
        update_ema_(self.old, raw_model(self.actor), old_decay)
        totals.update(
            grad_norm=float(grad_norm), old_policy_decay=old_decay,
            learning_rate=float(self.optimizer.param_groups[0]["lr"]),
        )
        values = torch.tensor(list(totals.values()), device=self.device, dtype=torch.float64)
        dist.all_reduce(values, op=dist.ReduceOp.AVG)
        return {key: float(value) for key, value in zip(totals, values.tolist())}

    @torch.no_grad()
    def _assert_ddp_actor_agreement(self) -> None:
        checksum = torch.zeros(2, device=self.device, dtype=torch.float64)
        for parameter in raw_model(self.actor).parameters():
            checksum[0] += parameter.double().sum()
            checksum[1] += parameter.double().square().sum()
        gathered = [torch.empty_like(checksum) for _ in range(self.world_size)]
        dist.all_gather(gathered, checksum)
        for rank, other in enumerate(gathered[1:], start=1):
            if not torch.equal(gathered[0], other):
                raise RuntimeError(
                    f"DDP actor parameter divergence between rank 0 and rank {rank}: "
                    f"{gathered[0].tolist()} != {other.tolist()}"
                )

    def _latest_checkpoint(self) -> Path | None:
        pointer = self.output / "checkpoints" / "latest_resume.json"
        if pointer.is_file():
            path = Path(json.loads(pointer.read_text())["path"])
            if path.is_file():
                return path
        paths = sorted((self.output / "checkpoints").glob("iteration_*.pt"))
        return paths[-1] if paths else None

    def _try_resume(self) -> None:
        path = self._latest_checkpoint()
        if path is None:
            return
        state = torch.load(path, map_location="cpu", weights_only=False)
        if self.lora_enabled:
            if not state.get("lora_only"):
                raise RuntimeError("LoRA run cannot resume from a full-model NFT checkpoint")
            load_lora_state_dict(raw_model(self.actor), state["actor_lora"])
            load_lora_state_dict(self.actor_ema, state["actor_ema_lora"])
            load_lora_state_dict(self.old, state["old_policy_lora"])
        else:
            raw_model(self.actor).load_state_dict(state["actor"])
            self.actor_ema.load_state_dict(state["actor_ema"])
            self.old.load_state_dict(state["old_policy"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.iteration = int(state["iteration"])
        rng_states = state.get("rng_states")
        if rng_states:
            local_rng = rng_states[self.rank]
            torch.set_rng_state(local_rng["torch"])
            torch.cuda.set_rng_state(local_rng["cuda"], self.device)
            random.setstate(local_rng["python"])
            np.random.set_state(local_rng["numpy"])
        else:
            torch.set_rng_state(state["torch_rng_state"])
            if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
                torch.cuda.set_rng_state(state["cuda_rng_state"], self.device)
        self.last_rollout_provenance = state.get("last_rollout_provenance")
        if self.primary:
            print(f"Resumed DiffusionNFT from {path} at iteration {self.iteration}", flush=True)

    def _save_checkpoint(
        self, force_retain: bool = False, mark_best_standardized_gain: bool = False
    ) -> None:
        local_rng = {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(self.device),
            "python": random.getstate(),
            "numpy": np.random.get_state(),
        }
        rng_states = all_gather_objects(local_rng, self.world_size)
        if self.primary:
            state = {
                "format": "audio_diffusion_nft_reward_ablation_v1",
                "reward_name": self.reward_name,
                "iteration": self.iteration,
                "reference_checkpoint": self.cfg["checkpoint"],
                "reference_checkpoint_sha256": self.cfg["checkpoint_sha256"],
                "optimizer": self.optimizer.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(self.device),
                "rng_states": rng_states,
                "last_rollout_provenance": self.last_rollout_provenance,
                "config": self.cfg,
                "world_size": self.world_size,
            }
            if self.lora_enabled:
                state.update(
                    lora_only=True,
                    lora_config=self.lora_config,
                    lora_targets=self.lora_targets,
                    actor_lora=lora_state_dict(raw_model(self.actor)),
                    actor_ema_lora=lora_state_dict(self.actor_ema),
                    old_policy_lora=lora_state_dict(self.old),
                )
            else:
                state.update(
                    lora_only=False,
                    actor={
                        key: value.detach().cpu()
                        for key, value in raw_model(self.actor).state_dict().items()
                    },
                    actor_ema={
                        key: value.detach().cpu()
                        for key, value in self.actor_ema.state_dict().items()
                    },
                    old_policy={
                        key: value.detach().cpu()
                        for key, value in self.old.state_dict().items()
                    },
                )
            retained = set(map(int, self.cfg["evaluation"].get("retain_checkpoints", [50, 100])))
            retain_this = self.iteration in retained or force_retain
            if retain_this:
                path = self.output / "checkpoints" / f"iteration_{self.iteration:06d}.pt"
            else:
                path = self.output / "checkpoints" / "latest_resume.pt"
            temporary = path.with_suffix(f".pt.tmp.{os.getpid()}")
            torch.save(state, temporary)
            os.replace(temporary, path)
            transient = self.output / "checkpoints" / "latest_resume.pt"
            if retain_this and transient.is_file() and transient != path:
                transient.unlink()
            atomic_json(
                self.output / "checkpoints" / "latest_resume.json",
                {"iteration": self.iteration, "path": str(path.resolve()), "sha256": sha256(path)},
            )
            if mark_best_standardized_gain:
                best = self.output / "checkpoints" / "best_standardized_gain.pt"
                temporary_best = best.with_suffix(f".pt.tmp.{os.getpid()}")
                shutil.copy2(path, temporary_best)
                os.replace(temporary_best, best)
                atomic_json(
                    self.output / "checkpoints" / "best_standardized_gain.json",
                    {
                        "iteration": self.iteration,
                        "paired_standardized_gain": self.last_evaluation_paired_effect_size,
                        "path": str(best.resolve()),
                        "sha256": sha256(best),
                    },
                )
        dist.barrier()

    @staticmethod
    def _audio_metrics(output: torch.Tensor, clean: torch.Tensor) -> dict[str, float]:
        output = output.float().flatten()
        clean = clean.float().flatten()[: len(output)]
        output = output[: len(clean)]
        eps = 1e-8
        target = clean - clean.mean()
        estimate = output - output.mean()
        scale = torch.dot(estimate, target) / (torch.dot(target, target) + eps)
        projection = scale * target
        noise = estimate - projection
        sisdr = 10.0 * torch.log10((projection.square().sum() + eps) / (noise.square().sum() + eps))
        spec = torch.fft.rfft(output)
        power = spec.abs().square() + eps
        frequencies = torch.linspace(0, 22_050, power.numel())
        centroid = (frequencies * power.cpu()).sum() / power.cpu().sum()
        flatness = torch.exp(torch.log(power).mean()) / power.mean()
        high = power[int(8_000 / 22_050 * (power.numel() - 1)) :].sum() / power.sum()
        mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=44_100, n_fft=2048, hop_length=512, n_mels=128,
        )
        mel_output = torch.log1p(mel(output.cpu().unsqueeze(0)))
        mel_clean = torch.log1p(mel(clean.cpu().unsqueeze(0)))
        return {
            "sisdr": float(sisdr),
            "mel_mse": float((mel_output - mel_clean).square().mean()),
            "peak": float(output.abs().max()),
            "clipping_fraction": float((output.abs() >= 0.999).float().mean()),
            "rms_dbfs": float(20.0 * torch.log10(output.square().mean().sqrt() + eps)),
            "spectral_centroid_hz": float(centroid),
            "spectral_flatness": float(flatness),
            "high_frequency_energy_fraction": float(high),
        }

    @torch.no_grad()
    def evaluate(self, iteration: int, save_audit_audio: bool = False) -> bool:
        local_panel = self.validation_panel[self.rank :: self.world_size]
        z_conditions, z_clean_targets, seeds = [], [], []
        for row in local_panel:
            z_cond, z_clean = self._load_condition(getattr(self, "validation_dir", Path(".")), row)
            z_conditions.append(z_cond)
            z_clean_targets.append(z_clean)
            seeds.append(int(self.cfg["seed"]) + 50_000_000 + int(row["panel_index"]))
        condition = torch.stack(z_conditions).to(self.device)
        clean_latent = torch.stack(z_clean_targets).to(self.device)
        current_latent = self._sample_with_seeds(self.actor_ema, condition, seeds)
        baseline_latent = self._sample_with_seeds(self.reference, condition, seeds)
        current_audio = self._decode(current_latent)
        baseline_audio = self._decode(baseline_latent)
        clean_audio = self._decode(clean_latent)
        current_reward, current_diagnostics = self._score_audio_with_diagnostics(current_audio)
        baseline_reward, baseline_diagnostics = self._score_audio_with_diagnostics(baseline_audio)
        current_reward = current_reward.cpu()
        baseline_reward = baseline_reward.cpu()
        current_diagnostics = {key: value.cpu() for key, value in current_diagnostics.items()}
        baseline_diagnostics = {key: value.cpu() for key, value in baseline_diagnostics.items()}
        local_rows = []
        raw_dir = self.output / "audit" / f"raw_iteration_{iteration:06d}"
        if save_audit_audio:
            raw_dir.mkdir(parents=True, exist_ok=True)
        for local_index, row in enumerate(local_panel):
            current_metrics = self._audio_metrics(current_audio[local_index], clean_audio[local_index])
            baseline_metrics = self._audio_metrics(baseline_audio[local_index], clean_audio[local_index])
            result = dict(row)
            result.update(
                iteration=iteration,
                seed=seeds[local_index],
                reward_name=self.reward_name,
                reward=float(current_reward[local_index]),
                baseline_reward=float(baseline_reward[local_index]),
                reward_delta=float(current_reward[local_index] - baseline_reward[local_index]),
            )
            for key, values in current_diagnostics.items():
                current_value = float(values[local_index])
                baseline_value = float(baseline_diagnostics[key][local_index])
                result[f"reward_component_{key}"] = current_value
                result[f"baseline_reward_component_{key}"] = baseline_value
                result[f"delta_reward_component_{key}"] = current_value - baseline_value
            for key, value in current_metrics.items():
                result[key] = value
                result[f"baseline_{key}"] = baseline_metrics[key]
                result[f"delta_{key}"] = value - baseline_metrics[key]
            local_rows.append(result)
            if save_audit_audio:
                index = int(row["panel_index"])
                torchaudio.save(raw_dir / f"{index:03d}_baseline.wav", baseline_audio[local_index], 44_100)
                torchaudio.save(raw_dir / f"{index:03d}_current.wav", current_audio[local_index], 44_100)
        gathered = all_gather_objects(local_rows, self.world_size)
        safety_pass = True
        if self.primary:
            rows = sorted([row for part in gathered for row in part], key=lambda row: row["panel_index"])
            component_guardrails_pass = True
            component_delta_means: dict[str, float] = {}
            if self.reward_name == "aa_pq_songbench_instrument_mixing":
                aa_delta = np.array([row["delta_reward_component_aa_pq"] for row in rows])
                song_delta = np.array([
                    row["delta_reward_component_instrument_mixing"] for row in rows
                ])
                aa_baseline = np.array([
                    row["baseline_reward_component_aa_pq"] for row in rows
                ])
                song_baseline = np.array([
                    row["baseline_reward_component_instrument_mixing"] for row in rows
                ])
                eps = float(self.cfg["training"]["reward_epsilon"])
                aa_scale = max(float(aa_baseline.std()), eps)
                song_scale = max(float(song_baseline.std()), eps)
                aa_standardized = aa_delta / aa_scale
                song_standardized = song_delta / song_scale
                disagreement_weight = float(
                    self.cfg["reward"].get("disagreement_weight", 0.1)
                )
                hybrid_delta = (
                    0.5 * (aa_standardized + song_standardized)
                    - disagreement_weight * np.abs(aa_standardized - song_standardized)
                )
                for index, row in enumerate(rows):
                    row["baseline_reward"] = 0.0
                    row["reward"] = float(hybrid_delta[index])
                    row["reward_delta"] = float(hybrid_delta[index])
                    row["hybrid_aa_pq_standardized_delta"] = float(aa_standardized[index])
                    row["hybrid_instrument_mixing_standardized_delta"] = float(
                        song_standardized[index]
                    )
                    row["hybrid_disagreement_penalty"] = float(
                        disagreement_weight
                        * abs(aa_standardized[index] - song_standardized[index])
                    )
                component_delta_means = {
                    name: float(np.mean([
                        row[f"delta_reward_component_{name}"] for row in rows
                    ]))
                    for name in ("aa_pq", "instrument", "mixing", "instrument_mixing")
                }
                component_guardrails_pass = all(
                    component_delta_means[name] >= 0.0
                    for name in ("aa_pq", "instrument", "mixing")
                )
            path = self.output / "evaluation_metrics.csv"
            append_csv(path, rows)
            values = np.array([row["reward"] for row in rows])
            deltas = np.array([row["reward_delta"] for row in rows])
            bootstrap_rng = np.random.default_rng(int(self.cfg["seed"]) + iteration)
            bootstrap_means = np.empty(int(self.cfg["evaluation"]["bootstrap_iterations"]))
            for bootstrap_index in range(len(bootstrap_means)):
                indices = bootstrap_rng.integers(0, len(deltas), len(deltas))
                bootstrap_means[bootstrap_index] = deltas[indices].mean()
            mean_mel = float(np.mean([row["mel_mse"] for row in rows]))
            baseline_mean_mel = float(np.mean([row["baseline_mel_mse"] for row in rows]))
            mean_sisdr = float(np.mean([row["sisdr"] for row in rows]))
            baseline_mean_sisdr = float(np.mean([row["baseline_sisdr"] for row in rows]))
            clipping_increase = float(np.mean([row["delta_clipping_fraction"] for row in rows]))
            median_abs_loudness_delta = float(np.median(np.abs([row["delta_rms_dbfs"] for row in rows])))
            relative_mel_increase = (mean_mel - baseline_mean_mel) / max(baseline_mean_mel, 1e-12)
            sisdr_drop = baseline_mean_sisdr - mean_sisdr
            gate_cfg = self.cfg["gates"]
            safety_pass = bool(
                median_abs_loudness_delta <= float(gate_cfg["maximum_median_absolute_rms_dbfs_delta"])
                and clipping_increase <= float(gate_cfg["maximum_mean_clipping_fraction_increase"])
                and relative_mel_increase <= float(gate_cfg["maximum_relative_mean_mel_mse_increase"])
                and sisdr_drop <= float(gate_cfg["maximum_mean_sisdr_drop_db"])
            )
            summary = {
                "iteration": iteration,
                "n": len(rows),
                "reward_name": self.reward_name,
                "reward_mean": float(values.mean()),
                "reward_median": float(np.median(values)),
                "reward_std": float(values.std()),
                "reward_q25": float(np.quantile(values, 0.25)),
                "reward_q75": float(np.quantile(values, 0.75)),
                "reward_delta_mean": float(deltas.mean()),
                "reward_delta_std": float(deltas.std(ddof=1)),
                "paired_standardized_gain": paired_standardized_gain(deltas),
                "reward_delta_bootstrap_low": float(np.quantile(bootstrap_means, 0.025)),
                "reward_delta_bootstrap_high": float(np.quantile(bootstrap_means, 0.975)),
                "fraction_improved": float((deltas > 0).mean()),
                "median_absolute_rms_dbfs_delta": median_abs_loudness_delta,
                "mean_clipping_fraction_increase": clipping_increase,
                "relative_mean_mel_mse_increase": relative_mel_increase,
                "mean_sisdr_drop_db": sisdr_drop,
                "automated_safety_pass": safety_pass,
                "component_guardrails_pass": component_guardrails_pass,
                **{
                    f"mean_delta_{name}": value
                    for name, value in component_delta_means.items()
                },
            }
            append_csv(self.output / "evaluation_summary.csv", [summary])
            self.last_evaluation_paired_effect_size = summary["paired_standardized_gain"]
            self.last_evaluation_component_guardrails_pass = component_guardrails_pass
            subgroup_rows = []
            for field in ("source_dataset", "source_family", "distorted_reward_quartile"):
                stratum_names = sorted({str(row[field]) for row in rows})
                for stratum in stratum_names:
                    stratum_deltas = np.array([
                        row["reward_delta"] for row in rows if str(row[field]) == stratum
                    ])
                    subgroup_rows.append({
                        "iteration": iteration,
                        "stratum_type": field,
                        "stratum": stratum,
                        "n": len(stratum_deltas),
                        "reward_delta_mean": float(stratum_deltas.mean()),
                        "fraction_improved": float((stratum_deltas > 0).mean()),
                    })
            append_csv(self.output / "evaluation_subgroups.csv", subgroup_rows)
            if self.writer:
                for key, value in summary.items():
                    if key not in {"iteration", "n"} and isinstance(value, (int, float, bool)):
                        self.writer.add_scalar(f"evaluation/{key}", value, iteration)
            if save_audit_audio:
                self._build_audit_pack(rows, iteration)
        dist.barrier()
        safety_tensor = torch.tensor(int(safety_pass), device=self.device)
        dist.broadcast(safety_tensor, src=0)
        effect_tensor = torch.tensor(
            self.last_evaluation_paired_effect_size if self.primary else float("nan"),
            device=self.device, dtype=torch.float64,
        )
        dist.broadcast(effect_tensor, src=0)
        self.last_evaluation_paired_effect_size = float(effect_tensor)
        component_tensor = torch.tensor(
            int(self.last_evaluation_component_guardrails_pass) if self.primary else 0,
            device=self.device,
        )
        dist.broadcast(component_tensor, src=0)
        self.last_evaluation_component_guardrails_pass = bool(component_tensor.item())
        return bool(safety_tensor.item())

    @torch.no_grad()
    def locked_test(self) -> None:
        """Run the song-disjoint IA test partition once and export matched FLACs."""
        if self.data_mode != "ia_historical":
            raise RuntimeError("The locked test export is defined only for IA historical mode")
        if self.iteration != 100:
            raise RuntimeError(f"Locked test requires an iteration-100 checkpoint, got {self.iteration}")

        shared_root = Path(self.cfg.get(
            "locked_test_output_dir",
            ROOT / "reports" / "diffusion_nft_four_reward" / "locked_test_audio",
        ))
        input_root = shared_root / "input"
        initial_root = shared_root / "initial"
        arm_root = shared_root / self.reward_name
        for root in (input_root, initial_root, arm_root):
            root.mkdir(parents=True, exist_ok=True)

        ordered = sorted(
            self.historical_windows["test"],
            key=lambda row: (row["source_identifier"], float(row["start_seconds"]), row["window_id"]),
        )
        if len(ordered) != 688:
            raise RuntimeError(f"Locked IA test must contain 688 windows, found {len(ordered)}")
        indexed = [dict(row, test_index=index) for index, row in enumerate(ordered)]
        local_rows = indexed[self.rank :: self.world_size]
        manifest_rows: list[dict[str, Any]] = []
        batch_size = int(self.cfg["rollout"].get("decode_batch_size", 8))

        def safe_component(value: str) -> str:
            return "".join(character if character.isalnum() or character in "._-" else "_" for character in value)

        for start in range(0, len(local_rows), batch_size):
            batch_rows = local_rows[start : start + batch_size]
            condition = torch.stack([
                self._load_condition(Path("."), row)[0] for row in batch_rows
            ]).to(self.device)
            seeds = [int(self.cfg["seed"]) + 90_000_000 + int(row["test_index"]) for row in batch_rows]
            current_audio = self._decode(self._sample_with_seeds(self.actor_ema, condition, seeds))
            initial_audio = self._decode(self._sample_with_seeds(self.reference, condition, seeds))
            current_scores = self._score_audio(current_audio).cpu()
            initial_scores = self._score_audio(initial_audio).cpu()
            for offset, row in enumerate(batch_rows):
                source = safe_component(row["source_identifier"])
                stem = f"{int(row['test_index']):04d}_{safe_component(row['window_id'])}"
                input_dir = input_root / source
                initial_dir = initial_root / source
                arm_dir = arm_root / source
                input_dir.mkdir(parents=True, exist_ok=True)
                initial_dir.mkdir(parents=True, exist_ok=True)
                arm_dir.mkdir(parents=True, exist_ok=True)
                input_path = input_dir / f"{stem}.flac"
                initial_path = initial_dir / f"{stem}.flac"
                arm_path = arm_dir / f"{stem}.flac"
                if not input_path.exists():
                    input_wave, input_rate = torchaudio.load(row["matching_audio_file"])
                    if input_rate != 44_100:
                        input_wave = torchaudio.functional.resample(input_wave, input_rate, 44_100)
                    torchaudio.save(input_path, input_wave[..., :220_500], 44_100,
                                    encoding="PCM_S", bits_per_sample=24)
                if not initial_path.exists():
                    torchaudio.save(initial_path, initial_audio[offset], 44_100,
                                    encoding="PCM_S", bits_per_sample=24)
                torchaudio.save(arm_path, current_audio[offset], 44_100,
                                encoding="PCM_S", bits_per_sample=24)
                manifest_rows.append({
                    "test_index": int(row["test_index"]),
                    "source_identifier": row["source_identifier"],
                    "song_title": row["song_title"],
                    "window_id": row["window_id"],
                    "start_seconds": row["start_seconds"],
                    "end_seconds": row["end_seconds"],
                    "seed": seeds[offset],
                    "reward_name": self.reward_name,
                    "reward_score": float(current_scores[offset]),
                    "initial_reward_score": float(initial_scores[offset]),
                    "sample_rate": 44_100,
                    "duration_seconds": 5.0,
                    "input_path": str(input_path.resolve()),
                    "input_sha256": sha256(input_path),
                    "initial_path": str(initial_path.resolve()),
                    "initial_sha256": sha256(initial_path),
                    "output_path": str(arm_path.resolve()),
                    "output_sha256": sha256(arm_path),
                })
        gathered = all_gather_objects(manifest_rows, self.world_size)
        if self.primary:
            rows = sorted((row for part in gathered for row in part), key=lambda row: row["test_index"])
            if len(rows) != 688 or len({row["window_id"] for row in rows}) != 688:
                raise RuntimeError("Locked test manifest is incomplete or contains duplicate windows")
            manifest_path = shared_root / f"manifest_{self.reward_name}.csv"
            atomic_csv(manifest_path, rows)
            atomic_json(shared_root / f"complete_{self.reward_name}.json", {
                "status": "complete",
                "reward_name": self.reward_name,
                "iteration": self.iteration,
                "song_count": len({row["source_identifier"] for row in rows}),
                "window_count": len(rows),
                "manifest": str(manifest_path.resolve()),
                "manifest_sha256": sha256(manifest_path),
            })
        dist.barrier()

    def _build_audit_pack(self, rows: list[dict[str, Any]], iteration: int) -> None:
        count = int(self.cfg["evaluation"]["audit_pairs"])
        largest = sorted(rows, key=lambda row: row["reward_delta"], reverse=True)[:6]
        drift = sorted(rows, key=lambda row: abs(row["delta_mel_mse"]), reverse=True)[:6]
        guardrail = sorted(
            rows,
            key=lambda row: row["delta_mel_mse"] - row["delta_sisdr"],
            reverse=True,
        )[:6]
        rng = random.Random(int(self.cfg["seed"]) + iteration)
        random_rows = rng.sample(rows, 6)
        chosen, seen = [], set()
        for row in largest + drift + guardrail + random_rows + rows:
            index = int(row["panel_index"])
            if index not in seen:
                chosen.append(row)
                seen.add(index)
            if len(chosen) == count:
                break
        raw_dir = self.output / "audit" / f"raw_iteration_{iteration:06d}"
        blind_dir = self.output / "audit" / f"blinded_iteration_{iteration:06d}"
        blind_dir.mkdir(parents=True, exist_ok=True)
        manifest, ratings = [], []
        for pair_index, row in enumerate(chosen, start=1):
            index = int(row["panel_index"])
            current_is_a = bool(rng.getrandbits(1))
            mapping = {"A": "current" if current_is_a else "baseline", "B": "baseline" if current_is_a else "current"}
            for label, source in mapping.items():
                shutil.copy2(raw_dir / f"{index:03d}_{source}.wav", blind_dir / f"pair_{pair_index:02d}_{label}.wav")
            manifest.append({
                "pair": pair_index, "panel_index": index,
                "A": mapping["A"], "B": mapping["B"],
                "reward_name": self.reward_name,
                "reward_delta_current_minus_baseline": row["reward_delta"],
            })
            ratings.append({
                "pair": pair_index, "quality_A_1_to_5": "", "quality_B_1_to_5": "",
                "preferred_A_B_or_tie": "", "severe_artifact_yes_no": "",
                "musical_content_failure_yes_no": "", "notes": "",
            })
        atomic_json(self.output / "audit" / f"private_mapping_iteration_{iteration:06d}.json", manifest)
        rating_path = self.output / "audit" / f"ratings_iteration_{iteration:06d}.csv"
        with rating_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(ratings[0]))
            writer.writeheader(); writer.writerows(ratings)
        self._plot_audio_panels(largest[:2] + guardrail[:2], raw_dir)

    def _plot_audio_panels(self, rows: list[dict[str, Any]], raw_dir: Path) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(len(rows), 3, figsize=(15, 3.2 * len(rows)), squeeze=False)
        for row_index, row in enumerate(rows):
            index = int(row["panel_index"])
            baseline, _ = torchaudio.load(raw_dir / f"{index:03d}_baseline.wav")
            current, _ = torchaudio.load(raw_dir / f"{index:03d}_current.wav")
            baseline = baseline.flatten().numpy()
            current = current.flatten().numpy()
            time = np.arange(len(current)) / 44_100
            axes[row_index, 0].plot(time, baseline, linewidth=0.35, label="baseline")
            axes[row_index, 0].plot(time, current, linewidth=0.35, alpha=0.7, label="RL")
            axes[row_index, 0].set(title=f"Panel {index}; {self.reward_name} delta={row['reward_delta']:.3f}")
            axes[row_index, 0].legend(loc="upper right")
            _, _, _, image = axes[row_index, 1].specgram(
                current, NFFT=2048, Fs=44_100, noverlap=1536,
            )
            image.set_clim(-100, -20)
            axes[row_index, 1].set(title="RL spectrogram", ylim=(0, 22_050))
            difference = current - baseline[: len(current)]
            _, _, _, image = axes[row_index, 2].specgram(
                difference, NFFT=2048, Fs=44_100, noverlap=1536,
            )
            image.set_clim(-100, -20)
            axes[row_index, 2].set(title="Difference spectrogram", ylim=(0, 22_050))
        fig.tight_layout()
        figures = self.output / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        fig.savefig(figures / "representative_audio_panels.png", dpi=180)
        fig.savefig(figures / "representative_audio_panels.pdf")
        plt.close(fig)

    def run(
        self,
        target_iteration: int,
        require_manual_pass: bool,
        fixed_iteration: bool = False,
    ) -> None:
        if require_manual_pass:
            decision = self.output / "audit" / "manual_decision.json"
            if not decision.is_file() or json.loads(decision.read_text()).get("status") != "pass":
                raise RuntimeError(f"Manual audit has not passed: {decision}")
        evaluation_iterations = set(map(int, self.cfg["evaluation"]["iterations"]))
        target_effect = self.cfg["evaluation"].get("target_paired_standardized_gain")
        best_pointer = self.output / "checkpoints" / "best_standardized_gain.json"
        best_effect = float("-inf")
        if best_pointer.is_file():
            best_effect = float(json.loads(best_pointer.read_text())["paired_standardized_gain"])
        if target_effect is not None:
            interval = int(self.cfg["evaluation"]["checkpoint_every"])
            evaluation_iterations.update(range(interval, target_iteration + 1, interval))
        if self.iteration == 0 and 0 in evaluation_iterations:
            if not self.evaluate(0):
                raise RuntimeError("Baseline automated safety evaluation failed")
        while self.iteration < target_iteration:
            next_iteration = self.iteration + 1
            torch.cuda.reset_peak_memory_stats(self.device)
            rollout = self.collect_rollout(iteration=next_iteration)
            self.last_rollout_provenance = {
                "iteration": next_iteration,
                "seeds": [int(value) for value in rollout["global_seed"]],
                "group_ids": [int(value) for value in rollout["global_group_id"]],
                "source_identifiers": rollout["global_source_id"],
                "window_ids": rollout["global_window_id"],
                "raw_reward_mean": float(rollout["global_raw_reward"].mean()),
                "raw_reward_std": float(rollout["global_std"]),
            }
            rollout_detail_log_every = int(
                self.cfg["training"].get("rollout_detail_log_every", 1)
            )
            if rollout_detail_log_every < 1:
                raise ValueError("training.rollout_detail_log_every must be at least 1")
            log_rollout_detail = (
                next_iteration == 1
                or next_iteration % rollout_detail_log_every == 0
            )
            if self.primary and log_rollout_detail:
                append_csv(
                    self.output / "rollout_rewards.csv",
                    [
                        {
                            "iteration": next_iteration,
                            "candidate_index": index,
                            "group_id": int(rollout["global_group_id"][index]),
                            "seed": int(rollout["global_seed"][index]),
                            "source_identifier": rollout["global_source_id"][index],
                            "window_id": rollout["global_window_id"][index],
                            "raw_reward": float(rollout["global_raw_reward"][index]),
                            "centered_reward": float(rollout["global_centered"][index]),
                            "normalized_reward": float(rollout["global_normalized"][index]),
                            "optimality": float(rollout["global_optimality"][index]),
                            **{
                                f"reward_component_{name}": float(values[index])
                                for name, values in rollout["global_reward_diagnostics"].items()
                            },
                        }
                        for index in range(len(rollout["global_raw_reward"]))
                    ],
                )
            metrics = self._train_one_iteration(rollout)
            peak_memory = torch.tensor(
                torch.cuda.max_memory_allocated(self.device) / (1024 ** 3),
                device=self.device, dtype=torch.float64,
            )
            dist.all_reduce(peak_memory, op=dist.ReduceOp.MAX)
            metrics["peak_allocated_memory_gib"] = float(peak_memory)
            free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
            observed_memory = torch.tensor(
                (total_bytes - free_bytes) / (1024 ** 3),
                device=self.device, dtype=torch.float64,
            )
            dist.all_reduce(observed_memory, op=dist.ReduceOp.MAX)
            metrics["total_observed_memory_gib"] = float(observed_memory)
            maximum_memory = self.cfg["training"].get("maximum_peak_allocated_memory_gib")
            if maximum_memory is not None and float(peak_memory) >= float(maximum_memory):
                raise RuntimeError(
                    f"Job CUDA allocation exceeded the configured "
                    f"{float(maximum_memory):.2f}-GiB limit: "
                    f"job_peak={float(peak_memory):.2f} GiB, "
                    f"total_observed={float(observed_memory):.2f} GiB"
                )
            self.iteration = next_iteration
            reward_metrics = {
                "iteration": self.iteration,
                "raw_reward_mean": float(rollout["global_raw_reward"].mean()),
                "raw_reward_std": float(rollout["global_std"]),
                "centered_reward_mean": float(rollout["global_centered"].mean()),
                "optimality_mean": float(rollout["global_optimality"].mean()),
                "clipped_fraction": float(rollout["clipped_fraction"]),
                "zero_variance_fraction": float(rollout["zero_variance_fraction"]),
                **{
                    f"reward_component_{name}_mean": float(values.float().mean())
                    for name, values in rollout["global_reward_diagnostics"].items()
                },
                **metrics,
            }
            if self.primary:
                append_csv(self.output / "training_metrics.csv", [reward_metrics])
                if self.writer:
                    for key, value in reward_metrics.items():
                        if key != "iteration":
                            self.writer.add_scalar(f"training/{key}", value, self.iteration)
                console_log_every = int(
                    self.cfg["training"].get("console_log_every", 1)
                )
                if console_log_every < 1:
                    raise ValueError("training.console_log_every must be at least 1")
                if self.iteration == 1 or self.iteration % console_log_every == 0:
                    print(json.dumps(reward_metrics, sort_keys=True), flush=True)
            safety_pass = True
            effect_target_reached = False
            best_effect_improved = False
            if self.iteration in evaluation_iterations:
                audio_iterations = set(map(int, self.cfg["evaluation"].get("audio_iterations", [50, 100])))
                saved_evaluation_audio = self.iteration in audio_iterations
                safety_pass = self.evaluate(
                    self.iteration,
                    save_audit_audio=saved_evaluation_audio,
                )
                effect_target_reached = bool(
                    target_effect is not None
                    and target_gain_reached(
                        self.last_evaluation_paired_effect_size, float(target_effect)
                    )
                    and self.last_evaluation_component_guardrails_pass
                )
                if (
                    effect_target_reached
                    and bool(self.cfg["evaluation"].get("audio_on_target", False))
                    and not saved_evaluation_audio
                ):
                    # The selected iteration is not known in advance. Re-run the fixed panel
                    # once to save all 96 matched waveforms and the blinded audit pack.
                    safety_pass = self.evaluate(
                        self.iteration, save_audit_audio=True,
                    ) and safety_pass
                best_effect_improved = bool(
                    self.last_evaluation_component_guardrails_pass
                    and self.last_evaluation_paired_effect_size > best_effect
                )
                if best_effect_improved:
                    best_effect = self.last_evaluation_paired_effect_size
            checkpoint_every = int(self.cfg["evaluation"]["checkpoint_every"])
            if self.iteration in {
                1, int(self.cfg["evaluation"]["audit_iteration"]), target_iteration,
            } or self.iteration % checkpoint_every == 0 or effect_target_reached:
                self._save_checkpoint(
                    force_retain=(
                        (effect_target_reached and not fixed_iteration)
                        or (fixed_iteration and self.iteration == target_iteration)
                    ),
                    mark_best_standardized_gain=best_effect_improved,
                )
            del rollout
            if not safety_pass:
                if bool(self.cfg["training"].get("continue_after_safety_failure", False)):
                    if self.primary:
                        print(json.dumps({
                            "iteration": self.iteration,
                            "warning": "automated_safety_gate_failed_user_override",
                        }), flush=True)
                else:
                    raise RuntimeError(
                        f"Automated paired-reference safety gate failed at iteration {self.iteration}"
                    )
            if effect_target_reached and not fixed_iteration:
                if self.primary:
                    print(json.dumps({
                        "iteration": self.iteration,
                        "paired_standardized_gain": self.last_evaluation_paired_effect_size,
                        "target": float(self.cfg["evaluation"]["target_paired_standardized_gain"]),
                        "status": "target_paired_standardized_gain_reached",
                    }), flush=True)
                break
        if self.primary and fixed_iteration:
            selected_path = self.output / "checkpoints" / f"iteration_{self.iteration:06d}.pt"
            if self.iteration != target_iteration or not selected_path.is_file():
                raise RuntimeError(
                    f"Fixed-iteration checkpoint missing at {target_iteration}: {selected_path}"
                )
            atomic_json(
                self.output / f"fixed_iteration_selection_{target_iteration:06d}.json",
                {
                    "reward_name": self.reward_name,
                    "selected_iteration": self.iteration,
                    "selected_paired_standardized_gain": self.last_evaluation_paired_effect_size,
                    "selection_reason": "user_requested_fixed_iteration",
                    "target_reached": True,
                    "selected_checkpoint": str(selected_path.resolve()),
                    "selected_checkpoint_sha256": sha256(selected_path),
                },
            )
        elif self.primary:
            reached = bool(
                target_effect is not None
                and target_gain_reached(
                    self.last_evaluation_paired_effect_size, float(target_effect)
                )
                and self.last_evaluation_component_guardrails_pass
            )
            if reached:
                selected_path = self.output / "checkpoints" / f"iteration_{self.iteration:06d}.pt"
                selected_iteration = self.iteration
                selected_gain = self.last_evaluation_paired_effect_size
                reason = "first_target_crossing"
            elif best_pointer.is_file():
                best_payload = json.loads(best_pointer.read_text())
                selected_path = Path(best_payload["path"])
                selected_iteration = int(best_payload["iteration"])
                selected_gain = float(best_payload["paired_standardized_gain"])
                reason = "best_gain_at_iteration_ceiling"
            else:
                selected_path = self.output / "checkpoints" / f"iteration_{self.iteration:06d}.pt"
                selected_iteration = self.iteration
                selected_gain = self.last_evaluation_paired_effect_size
                reason = "iteration_ceiling_no_component_guardrail_checkpoint"
            atomic_json(self.output / "target_gain_selection.json", {
                "reward_name": self.reward_name,
                "target_paired_standardized_gain": float(target_effect),
                "maximum_iteration": int(target_iteration),
                "target_reached": reached,
                "selection_reason": reason,
                "selected_iteration": selected_iteration,
                "selected_paired_standardized_gain": selected_gain,
                "component_guardrails_required": self.reward_name
                == "aa_pq_songbench_instrument_mixing",
                "selected_component_guardrails_pass": (
                    self.last_evaluation_component_guardrails_pass
                    if selected_iteration == self.iteration else True
                ),
                "selected_checkpoint": str(selected_path.resolve()),
                "selected_checkpoint_sha256": sha256(selected_path),
            })
        dist.barrier()

    def render_report(self) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        def read_rows(path: Path) -> list[dict[str, str]]:
            with path.open(newline="", encoding="utf-8") as handle:
                return list(csv.DictReader(handle))

        def deduplicate(rows: list[dict[str, str]], keys: tuple[str, ...]) -> list[dict[str, str]]:
            unique = {tuple(row[key] for key in keys): row for row in rows}
            return list(unique.values())

        def numbers(rows: list[dict[str, str]], key: str) -> np.ndarray:
            return np.array([float(row[key]) for row in rows])

        figures = self.output / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        training_path = self.output / "training_metrics.csv"
        evaluation_path = self.output / "evaluation_metrics.csv"
        if training_path.is_file():
            frame = sorted(
                deduplicate(read_rows(training_path), ("iteration",)),
                key=lambda row: int(row["iteration"]),
            )
            iteration = numbers(frame, "iteration")
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            axes[0, 0].plot(iteration, numbers(frame, "raw_reward_mean"), marker="o")
            reward_label = str(self.cfg.get("reward", {}).get("name", "aa_pq"))
            axes[0, 0].set(title=f"Online rollout {reward_label}", xlabel="Iteration", ylabel="Mean reward")
            axes[0, 1].plot(iteration, numbers(frame, "raw_reward_std"), label="global std")
            axes[0, 1].plot(iteration, numbers(frame, "clipped_fraction"), label="clipped fraction")
            axes[0, 1].legend(); axes[0, 1].set(title="Reward signal")
            axes[1, 0].plot(iteration, numbers(frame, "positive_loss"), label="positive")
            axes[1, 0].plot(iteration, numbers(frame, "negative_loss"), label="negative")
            axes[1, 0].plot(iteration, numbers(frame, "reference_loss"), label="reference")
            axes[1, 0].plot(iteration, numbers(frame, "total_loss"), label="total", linestyle="--")
            axes[1, 0].legend(); axes[1, 0].set(title="DiffusionNFT losses", xlabel="Iteration")
            axes[1, 1].plot(iteration, numbers(frame, "grad_norm"), label="gradient norm")
            axes[1, 1].plot(iteration, numbers(frame, "actor_old_mse"), label="actor-old MSE")
            axes[1, 1].plot(iteration, numbers(frame, "actor_reference_mse"), label="actor-reference MSE")
            axes[1, 1].legend(); axes[1, 1].set(title="Policy stability", xlabel="Iteration")
            fig.tight_layout()
            fig.savefig(figures / "training_diagnostics.png", dpi=180)
            fig.savefig(figures / "training_diagnostics.pdf")
            plt.close(fig)
        rollout_path = self.output / "rollout_rewards.csv"
        if rollout_path.is_file():
            rewards = deduplicate(read_rows(rollout_path), ("iteration", "candidate_index"))
            latest_iteration = max(int(row["iteration"]) for row in rewards)
            latest = [row for row in rewards if int(row["iteration"]) == latest_iteration]
            grouped: dict[int, list[float]] = {}
            for row in latest:
                grouped.setdefault(int(row["group_id"]), []).append(float(row["raw_reward"]))
            group_std = np.array([np.std(grouped[key]) for key in sorted(grouped)])
            group_range = np.array([np.ptp(grouped[key]) for key in sorted(grouped)])
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            axes[0].hist(numbers(latest, "raw_reward"), bins=24, alpha=0.6, label="raw reward")
            axes[0].hist(numbers(latest, "optimality"), bins=24, alpha=0.6, label="optimality")
            axes[0].legend(); axes[0].set(title=f"Reward transform, iteration {latest_iteration}")
            axes[1].bar(np.arange(len(group_std)), group_std, label="std")
            axes[1].plot(
                np.arange(len(group_range)), group_range,
                marker="o", color="tab:orange", label="range",
            )
            axes[1].legend()
            axes[1].set(title="Within-condition reward spread", xlabel="Group", ylabel="reward")
            fig.tight_layout()
            fig.savefig(figures / "reward_distribution_and_group_spread.png", dpi=180)
            fig.savefig(figures / "reward_distribution_and_group_spread.pdf")
            plt.close(fig)
        if evaluation_path.is_file():
            frame = deduplicate(read_rows(evaluation_path), ("iteration", "panel_index"))
            iterations = sorted({int(row["iteration"]) for row in frame})
            per_song_rows = []
            for value in iterations:
                iteration_rows = [row for row in frame if int(row["iteration"]) == value]
                song_ids = sorted({row["source_recording_id"] for row in iteration_rows})
                for song_id in song_ids:
                    song_rows = [row for row in iteration_rows if row["source_recording_id"] == song_id]
                    song_delta = numbers(song_rows, "reward_delta")
                    per_song_rows.append({
                        "iteration": value,
                        "source_identifier": song_id,
                        "windows": len(song_rows),
                        "reward_mean": float(numbers(song_rows, "reward").mean()),
                        "baseline_reward_mean": float(numbers(song_rows, "baseline_reward").mean()),
                        "reward_delta_mean": float(song_delta.mean()),
                        "fraction_windows_improved": float((song_delta > 0).mean()),
                    })
            per_song_path = self.output / "evaluation_per_song.csv"
            temporary = per_song_path.with_suffix(f".csv.tmp.{os.getpid()}")
            with temporary.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(per_song_rows[0]))
                writer.writeheader(); writer.writerows(per_song_rows)
            os.replace(temporary, per_song_path)
            data = [
                [float(row["reward"]) for row in frame if int(row["iteration"]) == value]
                for value in iterations
            ]
            fig, axes = plt.subplots(1, 3, figsize=(17, 5))
            axes[0].boxplot(data, tick_labels=iterations)
            axes[0].set(title=f"Fixed-validation {reward_label}", xlabel="Iteration", ylabel="reward")
            latest = [row for row in frame if int(row["iteration"]) == max(iterations)]
            axes[1].scatter(numbers(latest, "reward_delta"), numbers(latest, "delta_sisdr"), alpha=0.7)
            axes[1].axvline(0, color="black", linewidth=0.8); axes[1].axhline(0, color="black", linewidth=0.8)
            axes[1].set(title="Reward vs SI-SDR", xlabel="reward change", ylabel="SI-SDR change (dB)")
            axes[2].scatter(numbers(latest, "reward_delta"), numbers(latest, "delta_mel_mse"), alpha=0.7)
            axes[2].axvline(0, color="black", linewidth=0.8); axes[2].axhline(0, color="black", linewidth=0.8)
            axes[2].set(title="Reward vs Mel MSE", xlabel="reward change", ylabel="Mel MSE change")
            fig.tight_layout()
            fig.savefig(figures / "validation_reward_and_guardrail.png", dpi=180)
            fig.savefig(figures / "validation_reward_and_guardrail.pdf")
            plt.close(fig)
            fig, axes = plt.subplots(2, 3, figsize=(16, 9))
            guardrails = [
                ("delta_rms_dbfs", "Loudness change", "dB"),
                ("delta_peak", "Peak change", "linear amplitude"),
                ("delta_clipping_fraction", "Clipping change", "fraction"),
                ("delta_spectral_centroid_hz", "Spectral centroid change", "Hz"),
                ("delta_spectral_flatness", "Spectral flatness change", "ratio"),
                ("delta_high_frequency_energy_fraction", "HF energy change", "fraction"),
            ]
            for axis, (key, title, ylabel) in zip(axes.flat, guardrails):
                axis.hist(numbers(latest, key), bins=20)
                axis.axvline(0, color="black", linewidth=0.8)
                axis.set(title=title, ylabel=ylabel)
            fig.tight_layout()
            fig.savefig(figures / "automated_guardrails.png", dpi=180)
            fig.savefig(figures / "automated_guardrails.pdf")
            plt.close(fig)
            latest_song_rows = [
                row for row in per_song_rows if int(row["iteration"]) == max(iterations)
            ]
            latest_song_rows.sort(key=lambda row: row["reward_delta_mean"])
            fig, axis = plt.subplots(figsize=(12, 6))
            positions = np.arange(len(latest_song_rows))
            axis.bar(positions, [row["reward_delta_mean"] for row in latest_song_rows])
            axis.axhline(0, color="black", linewidth=0.8)
            axis.set(
                title=f"Per-song validation {reward_label} change, iteration {max(iterations)}",
                xlabel="Validation song (sorted)", ylabel="Mean reward change",
            )
            axis.set_xticks(positions, [str(index + 1) for index in positions])
            fig.tight_layout()
            fig.savefig(figures / "validation_per_song_delta.png", dpi=180)
            fig.savefig(figures / "validation_per_song_delta.pdf")
            plt.close(fig)
            if str(self.cfg.get("reward", {}).get("name", "")).startswith("diffmst_bark_"):
                payload = torch.load(
                    self.cfg["reward"]["centroid_path"], map_location="cpu", weights_only=True,
                )
                centers = payload["band_centers_hz"].float().numpy()
                centroid = payload["centroid"].float().numpy()
                current_profile = np.array([
                    np.mean(numbers(latest, f"reward_component_band_{index:02d}_profile"))
                    for index in range(24)
                ])
                baseline_profile = np.array([
                    np.mean(numbers(latest, f"baseline_reward_component_band_{index:02d}_profile"))
                    for index in range(24)
                ])
                current_error = np.array([
                    np.mean(numbers(latest, f"reward_component_band_{index:02d}_error"))
                    for index in range(24)
                ])
                baseline_error = np.array([
                    np.mean(numbers(latest, f"baseline_reward_component_band_{index:02d}_error"))
                    for index in range(24)
                ])
                fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                axes[0].semilogx(centers, centroid, marker="o", label="clean FMS centroid")
                axes[0].semilogx(centers, baseline_profile, marker="o", label="initial CFM40")
                axes[0].semilogx(centers, current_profile, marker="o", label="fine-tuned")
                axes[0].axvspan(20, 500, alpha=0.08, color="tab:blue", label="<500 Hz")
                axes[0].set(title="Mean RMS-normalized Bark profile", xlabel="Band centre (Hz)")
                axes[0].legend()
                axes[1].semilogx(centers, baseline_error, marker="o", label="initial CFM40")
                axes[1].semilogx(centers, current_error, marker="o", label="fine-tuned")
                axes[1].axvspan(20, 500, alpha=0.08, color="tab:blue")
                axes[1].set(title="Mean squared distance to clean centroid", xlabel="Band centre (Hz)")
                axes[1].legend()
                fig.tight_layout()
                fig.savefig(figures / "diffmst_bark_profile_and_band_error.png", dpi=180)
                fig.savefig(figures / "diffmst_bark_profile_and_band_error.pdf")
                plt.close(fig)

                region_names = ("sub_bass_error", "bass_error", "mid_error", "high_error")
                fig, axis = plt.subplots(figsize=(11, 5))
                for region in region_names:
                    changes = []
                    for value in iterations:
                        subset = [row for row in frame if int(row["iteration"]) == value]
                        current = numbers(subset, f"reward_component_{region}").mean()
                        baseline = numbers(subset, f"baseline_reward_component_{region}").mean()
                        changes.append(current - baseline)
                    axis.plot(iterations, changes, marker="o", label=region.removesuffix("_error"))
                axis.axhline(0, color="black", linewidth=0.8)
                axis.set(
                    title="Regional Bark-error change (negative is closer to clean FMS)",
                    xlabel="Iteration", ylabel="MSE change",
                )
                axis.legend()
                fig.tight_layout()
                fig.savefig(figures / "diffmst_frequency_region_error_change.png", dpi=180)
                fig.savefig(figures / "diffmst_frequency_region_error_change.pdf")
                plt.close(fig)
            summary_path = self.output / "evaluation_summary.csv"
            if summary_path.is_file():
                summary_rows = sorted(
                    deduplicate(read_rows(summary_path), ("iteration",)),
                    key=lambda row: int(row["iteration"]),
                )
                summary_iterations = numbers(summary_rows, "iteration")
                fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
                axes[0].plot(
                    summary_iterations, numbers(summary_rows, "reward_delta_mean"), marker="o",
                )
                axes[0].axhline(0, color="black", linewidth=0.8)
                axes[0].set(title="Mean paired reward change", xlabel="Iteration", ylabel="reward delta")
                axes[1].plot(
                    summary_iterations,
                    numbers(summary_rows, "paired_standardized_gain"), marker="o",
                )
                target = self.cfg["evaluation"].get("target_paired_standardized_gain")
                if target is not None:
                    axes[1].axhline(float(target), color="tab:red", linestyle="--", label="target")
                    axes[1].legend()
                axes[1].set(title="Paired standardized gain", xlabel="Iteration", ylabel="SD")
                fig.tight_layout()
                fig.savefig(figures / "validation_reward_gain.png", dpi=180)
                fig.savefig(figures / "validation_reward_gain.pdf")
                plt.close(fig)
            self._update_trend_gate(frame)

    def _update_trend_gate(self, frame: list[dict[str, str]]) -> None:
        gate_path = self.output / "four_gate_summary.json"
        gates = json.loads(gate_path.read_text()) if gate_path.is_file() else self._base_gate_summary()
        latest_iteration = max(int(row["iteration"]) for row in frame)
        latest = [row for row in frame if int(row["iteration"]) == latest_iteration]
        subgroup_values: dict[str, float] = {}
        for field in ("source_dataset", "source_family", "distorted_reward_quartile"):
            groups: dict[str, list[float]] = {}
            for row in latest:
                groups.setdefault(row[field], []).append(float(row["reward_delta"]))
            for key, value in groups.items():
                subgroup_values[f"{field}={key}"] = float(np.mean(value))
        deltas = np.array([float(row["reward_delta"]) for row in latest])
        values = {
            "iteration": latest_iteration,
            "mean_delta": float(deltas.mean()),
            "fraction_improved": float((deltas > 0).mean()),
            "minimum_subgroup_mean_delta": min(subgroup_values.values()),
            "subgroup_means": subgroup_values,
        }
        summary_path = self.output / "evaluation_summary.csv"
        if summary_path.is_file():
            with summary_path.open(newline="", encoding="utf-8") as handle:
                summary_rows = list(csv.DictReader(handle))
            summary = {
                int(row["iteration"]): row for row in summary_rows
            }.get(latest_iteration)
            if summary is not None:
                values.update(
                    bootstrap_low=float(summary["reward_delta_bootstrap_low"]),
                    bootstrap_high=float(summary["reward_delta_bootstrap_high"]),
                    automated_safety_pass=summary["automated_safety_pass"].strip().lower() == "true",
                )
        passed = (
            values.get("bootstrap_low", float("-inf")) > 0
            and values["fraction_improved"] >= float(self.cfg["gates"]["minimum_fraction_improved"])
            and values["minimum_subgroup_mean_delta"] >= 0
            and values.get("automated_safety_pass", False)
        )
        final_iteration = max(map(int, self.cfg["evaluation"]["iterations"]))
        safety_failed = values.get("automated_safety_pass") is False
        if safety_failed:
            status = "fail"
            qualification = "Stopped at the configured automated safety gate."
        elif latest_iteration >= final_iteration:
            status = "pass" if passed else "fail"
            qualification = "final"
        else:
            status = "manual_pending"
            qualification = "Preliminary until the configured final iteration."
        gates["stability"] = {
            "status": status,
            "values": values,
            "qualification": qualification,
        }
        atomic_json(gate_path, gates)


def report_only(config_path: Path) -> None:
    # Avoid CUDA/model initialization for report regeneration.
    pilot = object.__new__(Pilot)
    pilot.cfg = load_yaml(config_path)
    pilot.output = Path(pilot.cfg["output_dir"])
    pilot.render_report()


def audit_only(config_path: Path) -> None:
    cfg = load_yaml(config_path)
    output = Path(cfg["output_dir"])
    audit_dir = output / "audit"
    audit_iteration = int(cfg["evaluation"]["audit_iteration"])
    ratings_path = audit_dir / f"ratings_iteration_{audit_iteration:06d}.csv"
    mapping_path = audit_dir / f"private_mapping_iteration_{audit_iteration:06d}.json"
    if not ratings_path.is_file() or not mapping_path.is_file():
        raise FileNotFoundError(
            f"The iteration-{audit_iteration} blinded audit pack has not been generated"
        )
    with ratings_path.open(newline="", encoding="utf-8") as handle:
        ratings = list(csv.DictReader(handle))
    mappings = {int(row["pair"]): row for row in json.loads(mapping_path.read_text())}
    required = int(cfg["evaluation"]["audit_pairs"])
    if len(ratings) != required or set(mappings) != set(range(1, required + 1)):
        raise ValueError(f"Expected exactly {required} audit pairs")

    agreements = 0
    severe_pairs: list[int] = []
    content_failure_pairs: list[int] = []
    details = []
    for row in ratings:
        pair = int(row["pair"])
        preference = row["preferred_A_B_or_tie"].strip().upper()
        severe = row["severe_artifact_yes_no"].strip().lower()
        content_failure = row["musical_content_failure_yes_no"].strip().lower()
        try:
            quality_a = float(row["quality_A_1_to_5"])
            quality_b = float(row["quality_B_1_to_5"])
        except ValueError as error:
            raise ValueError(f"Pair {pair} is missing a numeric quality rating") from error
        if not 1 <= quality_a <= 5 or not 1 <= quality_b <= 5:
            raise ValueError(f"Pair {pair} quality ratings must be in [1, 5]")
        if preference not in {"A", "B", "TIE"}:
            raise ValueError(f"Pair {pair} preference must be A, B, or tie")
        if severe not in {"yes", "no"} or content_failure not in {"yes", "no"}:
            raise ValueError(f"Pair {pair} artifact flags must be yes or no")
        mapping = mappings[pair]
        reward_preference = "current" if float(mapping["reward_delta_current_minus_baseline"]) > 0 else "baseline"
        human_preference = "tie" if preference == "TIE" else mapping[preference]
        agreement = human_preference == reward_preference
        agreements += int(agreement)
        if severe == "yes":
            severe_pairs.append(pair)
        if content_failure == "yes":
            content_failure_pairs.append(pair)
        details.append({
            "pair": pair,
            "human_preference": human_preference,
            "reward_preference": reward_preference,
            "agreement": agreement,
        })
    minimum = int(cfg["gates"]["manual_minimum_agreement"])
    passed = agreements >= minimum and not severe_pairs and not content_failure_pairs
    decision = {
        "status": "pass" if passed else "fail",
        "completed_pairs": len(ratings),
        "agreements": agreements,
        "required_agreements": minimum,
        "severe_artifact_pairs": severe_pairs,
        "musical_content_failure_pairs": content_failure_pairs,
        "details": details,
    }
    atomic_json(audit_dir / "manual_decision.json", decision)
    gate_path = output / "four_gate_summary.json"
    gates = json.loads(gate_path.read_text()) if gate_path.is_file() else {}
    gates["reward_hacking_audit"] = {"status": decision["status"], "values": decision}
    existing_alignment = gates.get("human_alignment", {})
    gates["human_alignment"] = {
        **existing_alignment,
        "status": decision["status"],
        "post_selection_audit_agreements": agreements,
        "post_selection_audit_pairs": len(ratings),
        "qualification": "Single-listener post-selection check; multi-listener validation is still required.",
    }
    atomic_json(gate_path, gates)
    print(json.dumps(decision, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight")
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--target-iteration", type=int, required=True)
    run_parser.add_argument("--require-manual-pass", action="store_true")
    run_parser.add_argument(
        "--fixed-iteration",
        action="store_true",
        help="Continue through the exact target iteration instead of stopping on reward gain.",
    )
    subparsers.add_parser("report")
    subparsers.add_parser("audit")
    subparsers.add_parser("locked-test")
    args = parser.parse_args()
    if args.command == "report":
        report_only(args.config)
        return
    if args.command == "audit":
        audit_only(args.config)
        return
    pilot = Pilot(args.config)
    try:
        if args.command == "preflight":
            pilot.preflight()
        elif args.command == "locked-test":
            pilot.locked_test()
        else:
            pilot.run(
                args.target_iteration,
                args.require_manual_pass,
                fixed_iteration=args.fixed_iteration,
            )
    finally:
        pilot.close()


if __name__ == "__main__":
    main()
