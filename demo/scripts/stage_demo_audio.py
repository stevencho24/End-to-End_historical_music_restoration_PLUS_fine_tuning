#!/usr/bin/env python3
"""Build the small, precomputed web-audio bundle from audited evaluation outputs."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESTOR = Path(os.environ["RESTOR_RESEARCH_ROOT"])
STAGED = RESTOR / "reports/listening_test_table5/golisten_babe2_25/staged_audio"
REWARD_ROOT = RESTOR / "reports/listening_test_table5/golisten_babe2_25/analysis/mosq_objective_alignment/new_reward_five_method_comparison_iteration770/audio"
REWARD_MANIFEST = REWARD_ROOT.parent / "manifest.csv"

HISTORICAL = [
    ("ballet-egyptian", "orchestra_ballet_egyptian_110"),
    ("rigoletto", "orchestra_rigoletto_75"),
    ("hungarian-dance", "orchestra_hungarian_dance_5_95"),
    ("minuetto", "light_minuetto_80"),
    ("scented-violets", "light_scented_violets_50"),
    ("lady-bird", "light_lady_bird_95"),
]

REWARD_COMPARISON = [
    ("blue-danube", "orchestra_blue_danube_155"),
    ("ballet-egyptian", "orchestra_ballet_egyptian_110"),
    ("dance-flutes", "orchestra_dance_flutes_45"),
    ("rigoletto", "orchestra_rigoletto_75"),
    ("hungarian-dance", "orchestra_hungarian_dance_5_95"),
    ("minuetto", "light_minuetto_80"),
    ("scented-violets", "light_scented_violets_50"),
    ("lady-bird", "light_lady_bird_95"),
    ("caravan-105", "light_caravan_100"),
    ("caravan-175", "light_caravan_170"),
]

def run(*args: str) -> None:
    subprocess.run(args, check=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encode(source: Path, output: Path, offset: float | None = None, gain: float = 0.891250938) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if offset is not None:
        command += ["-ss", f"{offset:.3f}"]
    command += ["-i", str(source), "-t", "5.000", "-af", f"volume={gain:.9f}", "-ar", "44100", "-ac", "2", "-codec:a", "libmp3lame", "-b:a", "192k", str(output)]
    run(*command)


def provenance(source: Path) -> str:
    return "research://restor/" + source.relative_to(RESTOR).as_posix()


def probe(path: Path) -> dict[str, object]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels,duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    return {"sample_rate_hz": int(stream["sample_rate"]), "channels": int(stream["channels"]), "duration_seconds": float(stream["duration"])}


def verify_reward_sources() -> None:
    with REWARD_MANIFEST.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 10:
        raise RuntimeError("Expected ten aligned reward-comparison rows")
    directory_for = {
        "input": "input", "base": "base", "aa_pq": "aa_pq",
        "songbench_instrument": "songbench_instrument",
        "songbench_mixing": "songbench_mixing",
        "aa_pq_songbench": "aa_pq_songbench",
    }
    for row in rows:
        for key, directory in directory_for.items():
            source = REWARD_ROOT / directory / f"{row['window_id']}.wav"
            if sha256(source) != row[f"{key}_sha256"]:
                raise RuntimeError(f"Source checksum mismatch: {source}")


def main() -> None:
    records: list[dict[str, object]] = []
    verify_reward_sources()
    web_safety_gain = 0.891250938  # common -1 dB applied after the study's shared gain

    for example_id, window_id in HISTORICAL:
        destinations = {
            "input": (STAGED / window_id / "INPUT.wav", None, web_safety_gain),
            "babe2-p": (STAGED / window_id / "BABE2_PRETRAINED.wav", None, web_safety_gain),
            "babe2-fos": (STAGED / window_id / "BABE2_FMS.wav", None, web_safety_gain),
            "samecfm": (STAGED / window_id / "CFM40.wav", None, web_safety_gain),
        }
        for condition, (source, source_offset, gain) in destinations.items():
            output = ROOT / "public/audio/historical" / example_id / f"{condition}.mp3"
            encode(source, output, source_offset, gain)
            records.append({"example": example_id, "condition": condition, "source": provenance(source), "source_offset_seconds": source_offset or 0, "applied_gain": gain, "output": str(output.relative_to(ROOT)), "sha256": sha256(output), **probe(output)})

    for example_id, window_id in REWARD_COMPARISON:
        destinations = {
            "input": REWARD_ROOT / "input" / f"{window_id}.wav",
            "samecfm": REWARD_ROOT / "base" / f"{window_id}.wav",
            "aa-pq": REWARD_ROOT / "aa_pq" / f"{window_id}.wav",
            "songbench-instrument": REWARD_ROOT / "songbench_instrument" / f"{window_id}.wav",
            "songbench-mixing": REWARD_ROOT / "songbench_mixing" / f"{window_id}.wav",
            "aa-pq-songbench": REWARD_ROOT / "aa_pq_songbench" / f"{window_id}.wav",
        }
        for condition, source in destinations.items():
            output = ROOT / "public/audio/reward-comparison" / example_id / f"{condition}.mp3"
            encode(source, output, gain=web_safety_gain)
            records.append({"example": f"reward-{example_id}", "condition": condition, "source": provenance(source), "source_offset_seconds": 0, "applied_gain": web_safety_gain, "output": str(output.relative_to(ROOT)), "sha256": sha256(output), **probe(output)})

    manifest_dir = ROOT / "data/generated"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "audio-manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    with (manifest_dir / "audio-manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(f"Staged {len(records)} aligned audio assets.")


if __name__ == "__main__":
    main()
