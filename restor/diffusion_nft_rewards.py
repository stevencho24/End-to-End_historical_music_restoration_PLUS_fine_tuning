"""Reference-free reward adapters used by the audio DiffusionNFT ablations."""

from __future__ import annotations

import importlib
import importlib.util
import hashlib
import math
import sys
import yaml
from pathlib import Path
from typing import Protocol

import torch
import torch.nn.functional as F
import torchaudio


class RewardScorer(Protocol):
    name: str

    def score(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]: ...


def temporal_mean_l2(hidden: torch.Tensor) -> torch.Tensor:
    if hidden.ndim != 3:
        raise ValueError("MERT hidden state must be [batch,time,features]")
    return F.normalize(hidden.mean(dim=1).float(), dim=1)


def exact_knn_mean_cosine(query: torch.Tensor, bank: torch.Tensor, k: int = 10) -> torch.Tensor:
    """Mean exact top-k cosine similarity for already normalized vectors."""
    if query.ndim != 2 or bank.ndim != 2 or query.shape[1] != bank.shape[1]:
        raise ValueError("query and bank must be [N,D] and share D")
    if not 0 < k <= len(bank):
        raise ValueError(f"invalid k={k} for bank size {len(bank)}")
    return (query @ bank.T).topk(k, dim=1, largest=True, sorted=True).values.mean(1)


def _hz_to_bark_traunmuller(frequency: float) -> float:
    bark = (26.81 * float(frequency)) / (1960.0 + float(frequency)) - 0.53
    if bark < 2.0:
        bark += 0.15 * (2.0 - bark)
    elif bark > 20.1:
        bark += 0.22 * (bark - 20.1)
    return bark


def _bark_to_hz_traunmuller(barks: torch.Tensor) -> torch.Tensor:
    # Match Diff-MST's vendored torchaudio prototype implementation exactly,
    # including its mutually exclusive low/high correction branches.
    barks = barks.clone()
    low = barks < 2.0
    high = barks > 20.1
    if bool(low.any()):
        barks[low] = (barks[low] - 0.3) / 0.85
    elif bool(high.any()):
        barks[high] = (barks[high] + 4.422) / 1.22
    return 1960.0 * ((barks + 0.53) / (26.28 - barks))


def diffmst_bark_filterbank(
    *,
    sample_rate: int = 44_100,
    fft_size: int = 32_768,
    n_bands: int = 24,
    f_min: float = 20.0,
    f_max: float = 20_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Diff-MST's Traunmueller triangular Bark bank and band centres."""
    if sample_rate != 44_100 or fft_size != 32_768 or n_bands != 24:
        raise ValueError("The published Diff-MST Bark configuration is 44.1 kHz/32768 FFT/24 bands")
    if f_min != 20.0 or f_max != 20_000.0:
        raise ValueError("The published Diff-MST Bark limits are 20 Hz and 20 kHz")
    all_frequencies = torch.linspace(0, sample_rate // 2, fft_size // 2 + 1)
    bark_points = torch.linspace(
        _hz_to_bark_traunmuller(f_min),
        _hz_to_bark_traunmuller(f_max),
        n_bands + 2,
    )
    frequency_points = _bark_to_hz_traunmuller(bark_points)
    differences = frequency_points[1:] - frequency_points[:-1]
    slopes = frequency_points.unsqueeze(0) - all_frequencies.unsqueeze(1)
    down = -slopes[:, :-2] / differences[:-1]
    up = slopes[:, 2:] / differences[1:]
    bank = torch.maximum(torch.zeros(1), torch.minimum(down, up))
    if bool((bank.max(dim=0).values == 0).any()):
        raise RuntimeError("Diff-MST Bark filterbank contains an empty band")
    return bank, frequency_points[1:-1]


def rms_normalize_dbfs(audio: torch.Tensor, target_dbfs: float = -23.0) -> torch.Tensor:
    """Normalize each waveform independently without modifying stored audio."""
    if audio.ndim == 3:
        audio = audio.mean(1)
    if audio.ndim != 2:
        raise ValueError("audio must be [batch,time] or [batch,channels,time]")
    target = 10.0 ** (float(target_dbfs) / 20.0)
    rms = audio.float().square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
    return audio.float() * (target / rms)


def diffmst_bark_spectrum(
    audio: torch.Tensor,
    filterbank: torch.Tensor | None = None,
    *,
    target_rms_dbfs: float = -23.0,
) -> torch.Tensor:
    """Official Diff-MST mono Bark transform after reward-only RMS normalization."""
    normalized = rms_normalize_dbfs(audio, target_rms_dbfs)
    if filterbank is None:
        filterbank, _ = diffmst_bark_filterbank()
    filterbank = filterbank.to(device=normalized.device, dtype=normalized.dtype)
    spectrum = torch.stft(
        normalized,
        n_fft=32_768,
        hop_length=8_192,
        return_complex=True,
        window=torch.hann_window(32_768, device=normalized.device, dtype=normalized.dtype),
    ).abs().mean(dim=-1)
    return torch.log(spectrum @ filterbank + 1e-8)


def diffmst_bark_weights(
    band_centers_hz: torch.Tensor,
    weighting: str,
    *,
    low_cutoff_hz: float = 500.0,
    low_weight: float = 2.0,
) -> torch.Tensor:
    if weighting == "uniform":
        return torch.ones_like(band_centers_hz)
    if weighting == "low500_2x":
        return torch.where(
            band_centers_hz < float(low_cutoff_hz),
            torch.full_like(band_centers_hz, float(low_weight)),
            torch.ones_like(band_centers_hz),
        )
    raise ValueError("Diff-MST Bark weighting must be uniform or low500_2x")


def diffmst_bark_reward(
    profiles: torch.Tensor,
    centroid: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if profiles.ndim != 2 or centroid.shape != profiles.shape[1:] or weights.shape != centroid.shape:
        raise ValueError("Expected profiles [B,24] with matching centroid and weights")
    squared_error = (profiles - centroid).square()
    distance = (squared_error * weights).sum(1) / weights.sum()
    return -distance, squared_error


def cqt_normalized_patches(cqt: object, audio: torch.Tensor) -> torch.Tensor:
    """Official matrix CQT -> [B,10,31,192] normalized octave patches."""
    if audio.ndim == 2:
        audio = audio[:, None, :]
    coefficients = cqt.fwd(audio.float())
    magnitude = torch.log1p(coefficients.abs()).squeeze(1)
    reduced = F.adaptive_avg_pool1d(magnitude, 256)
    if reduced.shape[1:] != (120, 256):
        raise RuntimeError(f"unexpected reduced CQT shape {tuple(reduced.shape)}")
    by_octave = reduced.reshape(len(reduced), 10, 12, 256)
    patches = by_octave.unfold(-1, 16, 8).permute(0, 1, 3, 2, 4).flatten(-2)
    return F.normalize(patches, dim=-1)


class AAPQReward:
    name = "aa_pq"

    def __init__(self, device: torch.device, batch_size: int = 8, **_: object):
        from audiobox_aesthetics.infer import initialize_predictor

        self.device = device
        self.batch_size = batch_size
        self.model = initialize_predictor()

    def score(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        values: list[float] = []
        cpu_audio = audio.detach().float().cpu()
        for start in range(0, len(cpu_audio), self.batch_size):
            payload = [
                {"path": waveform, "sample_rate": 44_100}
                for waveform in cpu_audio[start : start + self.batch_size]
            ]
            values.extend(float(item["PQ"]) for item in self.model.forward(payload))
        result = torch.tensor(values, device=self.device, dtype=torch.float32)
        return result, {}


class MERTReward:
    name = "mert"

    def __init__(
        self,
        device: torch.device,
        bank_path: str | Path,
        centroids_path: str | Path | None = None,
        batch_size: int = 8,
        model_name: str = "m-a-p/MERT-v1-330M",
        hidden_state_index: int = 24,
        k: int = 10,
        **_: object,
    ):
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        self.device = device
        self.batch_size = int(batch_size)
        self.hidden_state_index = int(hidden_state_index)
        self.k = int(k)
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(
            model_name, trust_remote_code=True, local_files_only=True
        )
        self.model = AutoModel.from_pretrained(
            model_name, trust_remote_code=True, local_files_only=True
        ).eval().requires_grad_(False).to(device)
        payload = torch.load(bank_path, map_location="cpu", weights_only=True)
        bank = payload["embeddings"] if isinstance(payload, dict) else payload
        self.bank = F.normalize(bank.float(), dim=1).to(device)
        self.global_centroid = F.normalize(self.bank.mean(0, keepdim=True), dim=1)
        self.centroids = None
        if centroids_path:
            centroids = torch.load(centroids_path, map_location="cpu", weights_only=True)
            if isinstance(centroids, dict):
                centroids = centroids["centroids"]
            self.centroids = F.normalize(centroids.float(), dim=1).to(device)
        self.resampler = torchaudio.transforms.Resample(44_100, 24_000).to(device)

    @torch.inference_mode()
    def _embed(self, audio: torch.Tensor) -> torch.Tensor:
        output: list[torch.Tensor] = []
        mono = audio.detach().float().to(self.device)
        if mono.ndim == 3:
            mono = mono.mean(1)
        for start in range(0, len(mono), self.batch_size):
            wave = self.resampler(mono[start : start + self.batch_size])
            # Five-second inputs have equal length; the feature extractor's
            # normalization is kept identical to official MERT inference.
            inputs = self.processor(
                [row.detach().cpu().numpy() for row in wave],
                sampling_rate=24_000,
                return_tensors="pt",
                padding=True,
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            hidden_states = self.model(**inputs, output_hidden_states=True).hidden_states
            output.append(temporal_mean_l2(hidden_states[self.hidden_state_index]))
        return torch.cat(output)

    def score(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        embedding = self._embed(audio)
        reward = exact_knn_mean_cosine(embedding, self.bank, self.k)
        diagnostics = {
            "global_centroid_similarity": (embedding @ self.global_centroid.T).squeeze(1),
        }
        if self.centroids is not None:
            diagnostics["kmeans_centroid_similarity"] = (embedding @ self.centroids.T).max(1).values
        return reward, diagnostics


class CQTReward:
    name = "cqt"

    def __init__(
        self,
        device: torch.device,
        bank_dir: str | Path,
        official_repo: str | Path,
        batch_size: int = 4,
        k: int = 10,
        **_: object,
    ):
        repo = str(Path(official_repo).resolve())
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from cqt_nsgt_pytorch import CQT_nsgt

        self.device = device
        self.batch_size = int(batch_size)
        self.k = int(k)
        self.cqt = CQT_nsgt(
            10, 12, mode="matrix", fs=44_100, audio_len=220_500,
            device=device, dtype=torch.float32, verbose=False,
        )
        self.banks = []
        for octave in range(10):
            payload = torch.load(
                Path(bank_dir) / f"cqt_patch_bank_octave_{octave:02d}.pt",
                map_location="cpu", weights_only=True,
            )
            bank = payload["patches"] if isinstance(payload, dict) else payload
            if bank.ndim != 2 or bank.shape[1] != 192:
                raise RuntimeError(f"invalid CQT patch bank for octave {octave}")
            self.banks.append(F.normalize(bank.float(), dim=1).to(device))

    @torch.inference_mode()
    def score(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        outputs = []
        audio = audio.detach().float().to(self.device)
        for start in range(0, len(audio), self.batch_size):
            patches = cqt_normalized_patches(self.cqt, audio[start : start + self.batch_size])
            per_octave = []
            for octave, bank in enumerate(self.banks):
                query = patches[:, octave].reshape(-1, 192)
                cosine = exact_knn_mean_cosine(query, bank, self.k)
                # Squared L2 distance between unit vectors is 2 - 2*cosine.
                per_octave.append((-2.0 + 2.0 * cosine).reshape(len(patches), -1).mean(1))
            outputs.append(torch.stack(per_octave, dim=1).mean(1))
        return torch.cat(outputs), {}


class DiffMSTBarkReward:
    """Distance to an RMS-normalized clean-orchestra Diff-MST Bark centroid."""

    def __init__(
        self,
        device: torch.device,
        centroid_path: str | Path,
        centroid_sha256: str,
        reference_manifest: str | Path,
        reference_manifest_sha256: str,
        official_repo: str | Path,
        official_commit: str,
        weighting: str = "uniform",
        target_rms_dbfs: float = -23.0,
        low_cutoff_hz: float = 500.0,
        low_weight: float = 2.0,
        batch_size: int = 8,
        **_: object,
    ):
        self.device = device
        self.batch_size = int(batch_size)
        self.target_rms_dbfs = float(target_rms_dbfs)
        self.weighting = str(weighting)
        if self.weighting not in {"uniform", "low500_2x"}:
            raise ValueError("Diff-MST Bark weighting must be uniform or low500_2x")
        if self.target_rms_dbfs != -23.0:
            raise ValueError("The frozen Diff-MST reward uses -23 dBFS RMS normalization")
        if float(low_cutoff_hz) != 500.0 or float(low_weight) != 2.0:
            raise ValueError("The low-weighted arm is frozen at 2x below 500 Hz")

        centroid_path = Path(centroid_path).resolve()
        reference_manifest = Path(reference_manifest).resolve()
        official_repo = Path(official_repo).resolve()
        for path, expected in (
            (centroid_path, str(centroid_sha256)),
            (reference_manifest, str(reference_manifest_sha256)),
        ):
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise RuntimeError(f"Diff-MST asset SHA-256 mismatch: {path}")
        head = (official_repo / ".git" / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            head = (official_repo / ".git" / head.split(" ", 1)[1]).read_text().strip()
        if head != str(official_commit):
            raise RuntimeError(f"Diff-MST commit mismatch: {head}")

        payload = torch.load(centroid_path, map_location="cpu", weights_only=True)
        required = {"centroid", "profiles", "band_centers_hz", "window_ids"}
        if not isinstance(payload, dict) or not required.issubset(payload):
            raise RuntimeError("Invalid Diff-MST Bark centroid cache")
        centroid = payload["centroid"].float().reshape(-1)
        profiles = payload["profiles"].float()
        centers = payload["band_centers_hz"].float().reshape(-1)
        if centroid.shape != (24,) or profiles.shape != (3798, 24) or centers.shape != (24,):
            raise RuntimeError(
                f"Unexpected Diff-MST cache shapes: {centroid.shape}, {profiles.shape}, {centers.shape}"
            )
        if not all(torch.isfinite(value).all() for value in (centroid, profiles, centers)):
            raise RuntimeError("Diff-MST Bark cache contains nonfinite values")
        if payload.get("official_commit") != str(official_commit):
            raise RuntimeError("Diff-MST cache was built from a different official commit")
        if payload.get("reference_manifest_sha256") != str(reference_manifest_sha256):
            raise RuntimeError("Diff-MST cache reference-manifest hash mismatch")
        filterbank, expected_centers = diffmst_bark_filterbank()
        torch.testing.assert_close(centers, expected_centers, atol=1e-5, rtol=1e-6)
        self.filterbank = filterbank.to(device)
        self.centroid = centroid.to(device)
        self.band_centers_hz = centers.to(device)
        weights = diffmst_bark_weights(
            centers,
            self.weighting,
            low_cutoff_hz=float(low_cutoff_hz),
            low_weight=float(low_weight),
        )
        self.weights = weights.to(device)
        self.name = f"diffmst_bark_{self.weighting}"

    @torch.inference_mode()
    def score(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        audio = audio.detach().float().to(self.device)
        rewards = []
        profiles = []
        squared_errors = []
        for start in range(0, len(audio), self.batch_size):
            profile = diffmst_bark_spectrum(
                audio[start : start + self.batch_size],
                self.filterbank,
                target_rms_dbfs=self.target_rms_dbfs,
            )
            reward, error = diffmst_bark_reward(profile, self.centroid, self.weights)
            rewards.append(reward)
            profiles.append(profile)
            squared_errors.append(error)
        reward = torch.cat(rewards)
        profile = torch.cat(profiles)
        error = torch.cat(squared_errors)
        diagnostics: dict[str, torch.Tensor] = {
            "distance": -reward,
            "low_below_500_error": error[:, self.band_centers_hz < 500.0].mean(1),
        }
        ranges = {
            "sub_bass_error": self.band_centers_hz < 120.0,
            "bass_error": (self.band_centers_hz >= 120.0) & (self.band_centers_hz < 500.0),
            "mid_error": (self.band_centers_hz >= 500.0) & (self.band_centers_hz < 4_000.0),
            "high_error": self.band_centers_hz >= 4_000.0,
        }
        for name, mask in ranges.items():
            if not bool(mask.any()):
                raise RuntimeError(f"Diff-MST diagnostic range is empty: {name}")
            diagnostics[name] = error[:, mask].mean(1)
        for index in range(24):
            diagnostics[f"band_{index:02d}_profile"] = profile[:, index]
            diagnostics[f"band_{index:02d}_error"] = error[:, index]
        return reward, diagnostics


def mean_cv_predictions(fold_predictions: list[torch.Tensor]) -> torch.Tensor:
    if len(fold_predictions) != 3:
        raise ValueError("QAMA Mean CV requires exactly folds 1, 2, and 3")
    if any(value.shape != fold_predictions[0].shape for value in fold_predictions):
        raise ValueError("QAMA fold prediction shapes differ")
    return torch.stack(fold_predictions).mean(0)


def cqtd_reward_from_outputs(
    outputs: list[torch.Tensor],
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Official LSGAN generator loss per CQTD scale, negated as an NFT reward."""

    if len(outputs) != 3:
        raise ValueError("MS-SB-CQTD reward requires exactly three scale outputs")
    losses = []
    for output in outputs:
        if output.ndim < 2 or not torch.isfinite(output).all():
            raise ValueError("CQTD outputs must be finite batched tensors")
        losses.append((1.0 - output).square().mean(dim=tuple(range(1, output.ndim))))
    return -torch.stack(losses, dim=1).sum(1), losses


class QAMAReward:
    name = "qama"

    def __init__(
        self,
        device: torch.device,
        official_repo: str | Path,
        ssl_checkpoint: str | Path,
        fold_checkpoints: list[str],
        batch_size: int = 8,
        **_: object,
    ):
        repo = str(Path(official_repo).resolve())
        if repo not in sys.path:
            sys.path.insert(0, repo)
        import fairseq
        from mos_predictors import QAMA

        if len(fold_checkpoints) != 3:
            raise ValueError("QAMA requires the three official CV folds")
        ssl_models, _, _ = fairseq.checkpoint_utils.load_model_ensemble_and_task(
            [str(ssl_checkpoint)]
        )
        ssl_model = ssl_models[0]
        ssl_model.remove_pretraining_modules()
        self.models = []
        for path in fold_checkpoints:
            model = QAMA(ssl_model, 768).to(device)
            model.load_state_dict(torch.load(path, map_location=device))
            self.models.append(model.eval().requires_grad_(False))
        self.device = device
        self.batch_size = int(batch_size)
        self.resampler = torchaudio.transforms.Resample(44_100, 16_000).to(device)

    @torch.inference_mode()
    def score(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mono = audio.detach().float().to(self.device)
        if mono.ndim == 3:
            mono = mono.mean(1)
        predictions = [[] for _ in self.models]
        for start in range(0, len(mono), self.batch_size):
            wave = self.resampler(mono[start : start + self.batch_size])
            for target, model in zip(predictions, self.models):
                target.append(model(wave[:, None, :]).float())
        folds = [torch.cat(values) for values in predictions]
        return mean_cv_predictions(folds), {
            f"fold_{index + 1}": value for index, value in enumerate(folds)
        }


class HAAQINetReward:
    name = "haaqi_net"

    def __init__(
        self,
        device: torch.device,
        official_repo: str | Path,
        model_checkpoint: str | Path,
        beats_checkpoint: str | Path,
        config_path: str | Path,
        hearing_levels: list[float] | tuple[float, ...] = (0, 0, 0, 0, 0, 0, 0, 0),
        reference_spl_db: float = 65.0,
        batch_size: int = 8,
        **_: object,
    ):
        if len(hearing_levels) != 8 or any(float(value) != 0.0 for value in hearing_levels):
            raise ValueError("HAAQI-Net generic quality inference requires eight zero-dB hearing-loss values")
        if float(reference_spl_db) != 65.0:
            raise ValueError("HAAQI-Net generic quality inference requires the official 65-dB reference SPL")
        repo = Path(official_repo).resolve()
        source = str((repo / "src").resolve())
        if source not in sys.path:
            sys.path.insert(0, source)
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from BEATs import BEATs, BEATsConfig
        from HAAQI_Net import haaqi_net

        config = yaml.safe_load(Path(config_path).read_text())
        checkpoint = torch.load(beats_checkpoint, map_location="cpu", weights_only=False)
        beats = BEATs(BEATsConfig(checkpoint["cfg"]))
        beats.load_state_dict(checkpoint["model"])
        if isinstance(config.get("model"), dict):
            model_cfg = config["model"]
        else:
            model_cfg = {
                key: config[key]
                for key in ("input_size", "hidden_size", "num_layers", "dropout", "linear_output", "act_fn")
            }
        self.beats = beats.eval().requires_grad_(False).to(device)
        self.model = haaqi_net(**model_cfg)
        model_state = torch.load(model_checkpoint, map_location="cpu", weights_only=False)
        self.model.load_state_dict(model_state["model"])
        self.model.eval().requires_grad_(False).to(device)
        self.device = device
        self.batch_size = int(batch_size)
        self.resampler = torchaudio.transforms.Resample(44_100, 16_000).to(device)
        self.hearing_levels = torch.tensor(hearing_levels, dtype=torch.float32, device=device)
        self.reference_spl_db = float(reference_spl_db)

    @torch.inference_mode()
    def score(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mono = audio.detach().float().to(self.device)
        if mono.ndim == 3:
            mono = mono.mean(1)
        outputs = []
        for start in range(0, len(mono), self.batch_size):
            wave = self.resampler(mono[start : start + self.batch_size])
            hearing = self.hearing_levels[None].expand(len(wave), -1)
            representation = self.beats.extract_features(wave)[0]
            _, average, *_ = self.model(representation.permute(0, 2, 1), hearing)
            outputs.append(average.reshape(-1).float())
        return torch.cat(outputs), {}


def kaiser_bessel_derived_window(
    length: int, alpha: float = 4.0, *, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Return the symmetric KBD window used by the MDCT NIAC implementation.

    ``alpha=4`` is the conventional long-block MDCT value.  Mahé et al. name
    the Kaiser--Bessel apodization but do not report its shape parameter, so it
    is explicit (and checkpointed) instead of being hidden in a library default.
    """
    if length <= 0 or length % 2:
        raise ValueError("KBD window length must be a positive even integer")
    half = length // 2
    prototype = torch.kaiser_window(
        half + 1, periodic=False, beta=float(alpha) * math.pi,
        dtype=torch.float64, device=device,
    )
    left = torch.sqrt(torch.cumsum(prototype[:-1], 0) / prototype.sum())
    return torch.cat((left, left.flip(0)))


def mdct_matrix(length: int, *, device: torch.device | str = "cpu") -> torch.Tensor:
    """Equation (2) of Mahé et al., returned as [N/2, N]."""
    if length <= 0 or length % 2:
        raise ValueError("MDCT length must be a positive even integer")
    n = torch.arange(length, dtype=torch.float64, device=device)
    f = torch.arange(length // 2, dtype=torch.float64, device=device)[:, None]
    return (2.0 / math.sqrt(length)) * torch.cos(
        (2.0 * math.pi / length)
        * (n[None] + 0.5 + length / 4.0)
        * (f + 0.5)
    )


def _finite_autocorrelation(signal: torch.Tensor) -> torch.Tensor:
    """Unnormalised deterministic autocorrelation R_s(tau), tau >= 0."""
    length = signal.numel()
    n_fft = 1 << (2 * length - 1).bit_length()
    spectrum = torch.fft.rfft(signal, n=n_fft)
    return torch.fft.irfft(spectrum.abs().square(), n=n_fft)[:length]


class NIACReward:
    """Analytic Non-Intrusive Audio Clarity index of Mahé et al.

    The music settings from Sec. 3.2 are used: 32-kHz mono, 32-ms MDCT
    windows, 50% overlap, 256-ms NIAC blocks, and averaging over 4096 ms.
    Equations (6), (8), and the exact variance in (9) are evaluated directly;
    the quadratic approximation in Eq. (10) is not used.
    """

    name = "niac"

    def __init__(
        self,
        device: torch.device,
        sample_rate: int = 32_000,
        frame_ms: float = 32.0,
        block_ms: float = 256.0,
        averaging_ms: float = 4096.0,
        kbd_alpha: float = 4.0,
        batch_size: int = 1,
        **_: object,
    ):
        if int(sample_rate) != 32_000 or float(frame_ms) != 32.0:
            raise ValueError("Published NIAC music evaluation uses 32 kHz and 32-ms frames")
        if float(block_ms) != 256.0 or float(averaging_ms) != 4096.0:
            raise ValueError("Published NIAC music setting uses T=256 ms averaged over 4096 ms")
        self.device = device
        self.sample_rate = int(sample_rate)
        self.frame_length = int(round(self.sample_rate * float(frame_ms) / 1000.0))
        self.hop_length = self.frame_length // 2
        self.block_length = int(round(self.sample_rate * float(block_ms) / 1000.0))
        self.averaging_length = int(round(self.sample_rate * float(averaging_ms) / 1000.0))
        self.kbd_alpha = float(kbd_alpha)
        self.batch_size = int(batch_size)
        if self.frame_length % 2 or self.block_length % self.hop_length:
            raise RuntimeError("NIAC frame/block lengths are incompatible with 50% overlap")
        self.frames_per_block = 1 + (self.block_length - self.frame_length) // self.hop_length
        self.blocks_per_average = self.averaging_length // self.block_length
        self.resampler = torchaudio.transforms.Resample(44_100, self.sample_rate).to(device)

        # C is exactly the paper's MDCT basis.  The sparse fold P maps its N
        # columns onto an orthonormal DCT-IV basis, allowing Eq. (9) to be
        # evaluated without materialising an (Nt*Nf)^2 covariance matrix.
        transform = mdct_matrix(self.frame_length, device=device)
        bins = self.frame_length // 2
        dct_n = torch.arange(bins, dtype=torch.float64, device=device)
        dct_f = dct_n[:, None]
        dct4 = math.sqrt(2.0 / bins) * torch.cos(
            math.pi / bins * (dct_n[None] + 0.5) * (dct_f + 0.5)
        )
        fold = dct4.T @ transform
        fold = torch.where(fold.abs() < 1e-10, torch.zeros_like(fold), fold)
        if not torch.allclose(dct4 @ fold, transform, atol=2e-10, rtol=2e-10):
            raise RuntimeError("MDCT folding identity failed")
        nonzero = fold.abs() > 0.5
        if not bool((nonzero.sum(1) == 2).all() and (nonzero.sum(0) == 1).all()):
            raise RuntimeError("Unexpected MDCT folding pattern")
        indices = nonzero.nonzero(as_tuple=False)
        order = torch.argsort(indices[:, 0] * self.frame_length + indices[:, 1])
        indices = indices[order]
        self.fold_source = indices[:, 1].reshape(bins, 2)
        self.fold_sign = fold[indices[:, 0], indices[:, 1]].reshape(bins, 2)
        self.dct4 = dct4
        self.window = kaiser_bessel_derived_window(
            self.frame_length, self.kbd_alpha, device=device
        )

    @torch.inference_mode()
    def _block_score(self, signal: torch.Tensor) -> torch.Tensor:
        signal = signal.to(device=self.device, dtype=torch.float64)
        frames = signal.unfold(0, self.frame_length, self.hop_length)
        if len(frames) != self.frames_per_block:
            raise RuntimeError("NIAC block produced an unexpected number of MDCT frames")
        windowed = frames * self.window
        folded = (
            windowed[:, self.fold_source] * self.fold_sign[None]
        ).sum(-1)
        spectrogram = folded @ self.dct4.T
        observed_l1 = spectrogram.abs().sum()

        autocorrelation = _finite_autocorrelation(signal)
        source = self.fold_source
        signed_window = self.window[source] * self.fold_sign
        bins = self.frame_length // 2
        deltas = torch.arange(
            self.frames_per_block, dtype=torch.long, device=self.device
        )
        covariance_folded = torch.zeros(
            (self.frames_per_block, bins, bins), dtype=torch.float64, device=self.device
        )
        for left in range(2):
            for right in range(2):
                lag = (
                    deltas[:, None, None] * self.hop_length
                    + source[None, :, left, None]
                    - source[None, None, :, right]
                ).abs()
                covariance_folded += (
                    signed_window[:, left, None]
                    * signed_window[None, :, right]
                    * autocorrelation[lag]
                )
        covariance_folded /= self.block_length  # sigma_w^2 = 1/N_s
        covariance = self.dct4 @ covariance_folded @ self.dct4.T
        sigma = covariance[0].diagonal().clamp_min(0).sqrt()
        expected_l1 = math.sqrt(2.0 / math.pi) * self.frames_per_block * sigma.sum()

        denominator = (sigma[:, None] * sigma[None]).clamp_min(torch.finfo(torch.float64).tiny)
        rho = (covariance / denominator).clamp(-1.0, 1.0)
        omega = rho * torch.asin(rho) + torch.sqrt((1.0 - rho.square()).clamp_min(0)) - 1.0
        weights = (self.frames_per_block - deltas).to(torch.float64)
        weights[1:] *= 2.0
        variance = (2.0 / math.pi) * (
            weights[:, None, None] * denominator[None] * omega
        ).sum()
        if not bool(torch.isfinite(variance)) or float(variance) <= 0:
            raise RuntimeError("NIAC analytic variance is non-positive or non-finite")
        z = (expected_l1 - observed_l1) / variance.sqrt()
        return -torch.special.log_ndtr(-z)

    @torch.inference_mode()
    def score(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mono = audio.detach().float().to(self.device)
        if mono.ndim == 3:
            mono = mono.mean(1)
        mono = self.resampler(mono)
        if mono.shape[1] < self.averaging_length:
            mono = F.pad(mono, (0, self.averaging_length - mono.shape[1]))
        # A centred, fixed 4096-ms region avoids dependence on decoder padding.
        offset = (mono.shape[1] - self.averaging_length) // 2
        mono = mono[:, offset : offset + self.averaging_length]
        values = []
        block_values = []
        for waveform in mono:
            scores = torch.stack([
                self._block_score(waveform[start : start + self.block_length])
                for start in range(0, self.averaging_length, self.block_length)
            ])
            values.append(scores.mean())
            block_values.append(scores)
        result = torch.stack(values).float()
        blocks = torch.stack(block_values).float()
        return result, {
            "log_niac": result.clamp_min(torch.finfo(result.dtype).tiny).log(),
            "block_std": blocks.std(1, unbiased=False),
        }


class SongBenchReward:
    """Official SongBench head with MuQ hidden-state 6 features."""

    _DIMENSIONS = {"instrument": 4, "mixing": 5}

    def __init__(
        self,
        device: torch.device,
        official_repo: str | Path,
        checkpoint: str | Path,
        dimension: str,
        model_name: str = "OpenMuQ/MuQ-large-msd-iter",
        model_revision: str | None = None,
        checkpoint_sha256: str | None = None,
        hidden_state_index: int = 6,
        batch_size: int = 8,
        **_: object,
    ):
        from muq import MuQ
        from safetensors.torch import load_file

        dimension = str(dimension).lower()
        if dimension not in {*self._DIMENSIONS, "instrument_mixing"}:
            raise ValueError(
                "SongBench reward dimension must be Instrument, Mixing, or Instrument+Mixing"
            )
        if int(hidden_state_index) != 6:
            raise ValueError("Official SongBench inference uses MuQ hidden state 6")
        repo = Path(official_repo).resolve()
        checkpoint = Path(checkpoint).resolve()
        if checkpoint_sha256:
            digest = hashlib.sha256()
            with checkpoint.open("rb") as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != str(checkpoint_sha256):
                raise RuntimeError("SongBench checkpoint SHA-256 mismatch")
        spec = importlib.util.spec_from_file_location("restor_songbench_model", repo / "model.py")
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load the official SongBench model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.model = module.Generator(
            in_features=1024, ffd_hidden_size=4096, num_classes=7, attn_layer_num=4
        ).to(device).eval()
        state = load_file(str(checkpoint), device="cpu")
        incompatible = self.model.load_state_dict(state, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"SongBench checkpoint mismatch: {incompatible}")
        self.model.requires_grad_(False)
        self.muq = MuQ.from_pretrained(
            model_name, revision=model_revision, local_files_only=True
        ).to(device).eval().requires_grad_(False)
        self.device = device
        self.dimension = dimension
        self.output_index = self._DIMENSIONS.get(dimension)
        self.hidden_state_index = int(hidden_state_index)
        self.batch_size = int(batch_size)
        self.resampler = torchaudio.transforms.Resample(44_100, 24_000).to(device)
        self.name = f"songbench_{dimension}"

    @torch.inference_mode()
    def score(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mono = audio.detach().float().to(self.device)
        if mono.ndim == 3:
            mono = mono.mean(1)
        values = []
        instrument_values = []
        mixing_values = []
        for start in range(0, len(mono), self.batch_size):
            wave = self.resampler(mono[start : start + self.batch_size])
            features = self.muq(wave, output_hidden_states=True)["hidden_states"][
                self.hidden_state_index
            ]
            outputs = self.model(features).float()
            instrument = outputs[:, self._DIMENSIONS["instrument"]]
            mixing = outputs[:, self._DIMENSIONS["mixing"]]
            if self.dimension == "instrument_mixing":
                values.append(0.5 * (instrument + mixing))
            else:
                values.append(outputs[:, int(self.output_index)])
            instrument_values.append(instrument)
            mixing_values.append(mixing)
        return torch.cat(values), {
            "instrument": torch.cat(instrument_values),
            "mixing": torch.cat(mixing_values),
        }


class AAPQSongBenchHybridReward:
    """AA-PQ plus SongBench Instrument/Mixing with rollout-level normalization."""

    name = "aa_pq_songbench_instrument_mixing"

    def __init__(self, device: torch.device, batch_size: int = 8, **kwargs: object):
        self.aa_pq = AAPQReward(device=device, batch_size=batch_size)
        self.songbench = SongBenchReward(
            device=device,
            batch_size=batch_size,
            dimension="instrument_mixing",
            **kwargs,
        )

    def score(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        aa_pq, _ = self.aa_pq.score(audio)
        instrument_mixing, songbench = self.songbench.score(audio)
        # Diagnostic only: NFT independently normalizes both components below.
        raw_equal_mean = 0.5 * (aa_pq + instrument_mixing)
        return raw_equal_mean, {
            "aa_pq": aa_pq,
            "instrument": songbench["instrument"],
            "mixing": songbench["mixing"],
            "instrument_mixing": instrument_mixing,
            "raw_equal_mean": raw_equal_mean,
        }


class BigVGANCQTDReward:
    """Frozen BigVGAN-v2 MS-SB-CQTD least-squares realism reward."""

    name = "bigvgan_cqtd"

    def __init__(
        self,
        device: torch.device,
        official_repo: str | Path,
        config: str | Path,
        checkpoint: str | Path,
        official_commit: str,
        checkpoint_sha256: str,
        config_sha256: str,
        batch_size: int = 4,
        **_: object,
    ):
        repo = Path(official_repo).resolve()
        config_path = Path(config).resolve()
        checkpoint_path = Path(checkpoint).resolve()
        for path, expected in (
            (checkpoint_path, checkpoint_sha256),
            (config_path, config_sha256),
        ):
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise RuntimeError(f"BigVGAN asset hash mismatch: {path}")
        head = (repo / ".git" / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            head = (repo / ".git" / head.split(" ", 1)[1]).read_text().strip()
        if head != official_commit:
            raise RuntimeError(f"BigVGAN commit mismatch: {head}")
        repo_string = str(repo)
        if repo_string not in sys.path:
            sys.path.insert(0, repo_string)
        from discriminators import MultiScaleSubbandCQTDiscriminator
        from env import AttrDict

        cfg = AttrDict(yaml.safe_load(config_path.read_text()))
        expected_scales = ([512, 256, 256], [9, 9, 9], [24, 36, 48])
        observed_scales = (
            list(cfg.cqtd_hop_lengths),
            list(cfg.cqtd_n_octaves),
            list(cfg.cqtd_bins_per_octaves),
        )
        if cfg.sampling_rate != 44_100 or not cfg.use_cqtd_instead_of_mrd:
            raise RuntimeError("Expected official 44.1-kHz BigVGAN-v2 CQTD configuration")
        if observed_scales != expected_scales:
            raise RuntimeError(f"Unexpected CQTD scale configuration: {observed_scales}")
        self.model = MultiScaleSubbandCQTDiscriminator(cfg).to(device)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        incompatible = self.model.load_state_dict(payload["mrd"], strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"BigVGAN CQTD checkpoint mismatch: {incompatible}")
        del payload
        self.model.eval().requires_grad_(False)
        self.device = device
        self.batch_size = int(batch_size)

    @torch.inference_mode()
    def score(self, audio: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mono = audio.detach().float().to(self.device)
        if mono.ndim == 2:
            mono = mono[:, None, :]
        elif mono.ndim == 3:
            mono = mono.mean(1, keepdim=True)
        else:
            raise ValueError("CQTD audio must be [B,T] or [B,C,T]")
        rewards = []
        per_scale: list[list[torch.Tensor]] = [[], [], []]
        logits: list[list[torch.Tensor]] = [[], [], []]
        for start in range(0, len(mono), self.batch_size):
            batch = mono[start : start + self.batch_size]
            outputs = []
            for index, discriminator in enumerate(self.model.discriminators):
                output, _ = discriminator(batch)
                outputs.append(output)
                logits[index].append(output.mean(dim=tuple(range(1, output.ndim))))
            reward, losses = cqtd_reward_from_outputs(outputs)
            rewards.append(reward)
            for index, loss in enumerate(losses):
                per_scale[index].append(loss)
        return torch.cat(rewards), {
            **{
                f"generator_loss_scale_{index}": torch.cat(values)
                for index, values in enumerate(per_scale)
            },
            **{
                f"logit_mean_scale_{index}": torch.cat(values)
                for index, values in enumerate(logits)
            },
        }


def build_reward_scorer(config: dict, device: torch.device) -> RewardScorer:
    reward = config.get("reward", {"name": "aa_pq"})
    name = str(reward.get("name", "aa_pq")).lower().replace("-", "_")
    kwargs = {**reward, "batch_size": config["rollout"]["reward_batch_size"]}
    kwargs.pop("name", None)
    if name == "aa_pq":
        return AAPQReward(device, **kwargs)
    if name == "aa_pq_songbench_instrument_mixing":
        return AAPQSongBenchHybridReward(device, **kwargs)
    if name == "mert":
        return MERTReward(device, **kwargs)
    if name == "cqt":
        return CQTReward(device, **kwargs)
    if name in {"diffmst_bark_uniform", "diffmst_bark_low500_2x"}:
        expected_weighting = name.removeprefix("diffmst_bark_")
        configured_weighting = str(kwargs.pop("weighting", expected_weighting))
        if configured_weighting != expected_weighting:
            raise ValueError(f"Reward {name} cannot select {configured_weighting}")
        return DiffMSTBarkReward(device, weighting=configured_weighting, **kwargs)
    if name == "niac":
        return NIACReward(device, **kwargs)
    if name in {
        "songbench_instrument", "songbench_mixing", "songbench_instrument_mixing"
    }:
        expected_dimension = name.removeprefix("songbench_")
        configured_dimension = str(kwargs.pop("dimension", expected_dimension)).lower()
        if configured_dimension != expected_dimension:
            raise ValueError(f"Reward {name} cannot select {configured_dimension}")
        return SongBenchReward(device, dimension=configured_dimension, **kwargs)
    if name == "bigvgan_cqtd":
        return BigVGANCQTDReward(device, **kwargs)
    if name == "qama" and "adapter_module" not in reward:
        return QAMAReward(device, **kwargs)
    if name == "haaqi_net" and "adapter_module" not in reward:
        return HAAQINetReward(device, **kwargs)
    if name in {"qama", "haaqi_net"}:
        module_name = reward.get("adapter_module")
        class_name = reward.get("adapter_class")
        if not module_name or not class_name:
            raise RuntimeError(
                f"{name} requires its official implementation plus reward.adapter_module "
                "and reward.adapter_class; no substitute metric is permitted"
            )
        cls = getattr(importlib.import_module(str(module_name)), str(class_name))
        return cls(device=device, **kwargs)
    raise ValueError(f"Unknown DiffusionNFT reward: {name}")
