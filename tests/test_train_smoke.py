from selfdrive.rl import evaluate, train
from selfdrive.rl.hotlap import load_policy


def test_training_smoke_and_refusal_to_overwrite(tmp_path):
    args = ["--name", "smoke", "--steps", "4096", "--envs", "2",
            "--eval-every", "2048", "--runs-dir", str(tmp_path)]
    train.main(args)
    latest = tmp_path / "smoke" / "latest.zip"
    assert latest.exists()
    assert callable(load_policy(latest))
    try:
        train.main(args)
    except SystemExit as e:
        assert "exists" in str(e)
    else:
        raise AssertionError("second run should refuse to overwrite")
    evaluate.main([str(latest), "--out", str(tmp_path / "out.png")])
    assert (tmp_path / "out.png").exists()
