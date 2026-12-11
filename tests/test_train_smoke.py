import json
from types import SimpleNamespace

import pytest

from selfdrive.rl import evaluate, train
from selfdrive.rl.hotlap import load_policy


def test_training_smoke_and_refusal_to_overwrite(tmp_path):
    args = ["--name", "smoke", "--steps", "4096", "--envs", "2",
            "--eval-every", "2048", "--runs-dir", str(tmp_path), "--crash-penalty", "75"]
    train.main(args)
    latest = tmp_path / "smoke" / "latest.zip"
    assert latest.exists()
    config = json.loads((tmp_path / "smoke" / "config.json").read_text())
    assert config["crash_penalty"] == 75.0
    assert callable(load_policy(latest))
    assert (tmp_path / "smoke" / "vecnormalize.pkl").exists()
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    tags = set()
    for d in (tmp_path / "smoke" / "tb").iterdir():
        acc = EventAccumulator(str(d))
        acc.Reload()
        tags |= set(acc.Tags()["scalars"])
    assert "rollout/ep_rew_mean" in tags and "rollout/ep_len_mean" in tags
    try:
        train.main(args)
    except SystemExit as e:
        assert "exists" in str(e)
    else:
        raise AssertionError("second run should refuse to overwrite")
    evaluate.main([str(latest), "--out", str(tmp_path / "out.png")])
    assert (tmp_path / "out.png").exists()


def test_resumed_run_does_not_replace_best_with_slower_lap(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import numpy as np

    from selfdrive.rl.hotlap import HotlapResult

    (tmp_path / "best.json").write_text(json.dumps({"lap_time": 100.0, "timesteps": 1}))
    cb = train.HotlapCallback(tmp_path, eval_every=1)
    assert cb.best == 100.0
    saved = []
    cb.model = SimpleNamespace(save=lambda p: saved.append(p.name),
                              logger=SimpleNamespace(record=lambda *a: None))
    cb.num_timesteps = 5
    e = np.empty(0)
    for lap in (101.0, 99.0):
        monkeypatch.setattr(train, "run_hotlap", lambda *a, lap=lap: HotlapResult(lap, False, e, e, e))
        cb._evaluate()
    assert saved == ["latest", "best", "latest"]
    assert json.loads((tmp_path / "best.json").read_text())["lap_time"] == 99.0


TINY = ["--steps", "2048", "--envs", "2", "--eval-every", "100000"]


def test_resume_keeps_the_runs_crash_penalty(tmp_path):
    base = ["--name", "r", "--runs-dir", str(tmp_path)]
    train.main(base + TINY + ["--crash-penalty", "75"])
    cfg = tmp_path / "r" / "config.json"
    before = cfg.read_text()
    train.main(base + TINY + ["--resume"])
    assert cfg.read_text() == before
    ns = SimpleNamespace(resume=True, crash_penalty=None)
    assert train.resolve_crash_penalty(ns, tmp_path / "r") == 75.0
    ns.crash_penalty = 75.0
    assert train.resolve_crash_penalty(ns, tmp_path / "r") == 75.0
    fresh = SimpleNamespace(resume=False, crash_penalty=None)
    assert train.resolve_crash_penalty(fresh, tmp_path / "x") == 300.0


def test_resume_with_a_different_penalty_is_refused(tmp_path):
    base = ["--name", "r", "--runs-dir", str(tmp_path)]
    train.main(base + TINY + ["--crash-penalty", "75"])
    with pytest.raises(SystemExit, match="crash-penalty"):
        train.main(base + TINY + ["--resume", "--crash-penalty", "100"])


def test_resume_of_a_missing_run_leaves_no_directory(tmp_path):
    with pytest.raises(SystemExit, match="cannot resume"):
        train.main(["--name", "nope", "--runs-dir", str(tmp_path), "--resume"] + TINY)
    assert not (tmp_path / "nope").exists()
