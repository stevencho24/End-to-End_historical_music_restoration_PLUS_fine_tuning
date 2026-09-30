from pathlib import Path

import yaml


def test_exactly_four_portable_reward_configs():
    paths = sorted(Path("config").glob("diffusion_nft_*.yaml"))
    assert len(paths) == 4
    names = set()
    for path in paths:
        text = path.read_text()
        assert "/data/" not in text
        config = yaml.safe_load(text)
        names.add(config.get("reward", {"name": "aa_pq"})["name"])
        assert config["checkpoint"] == "$SAMECFM_TRAINING_CHECKPOINT"
    assert names == {
        "aa_pq", "songbench_instrument", "songbench_mixing",
        "aa_pq_songbench_instrument_mixing",
    }
