from selfdrive.rl.hotlap import HotlapResult, run_hotlap
from selfdrive.rl.plot import plot_racing_line
from selfdrive.sim.track import Track
from tests.helpers import obs_follower


def test_plot_writes_png(tmp_path):
    r = run_hotlap(obs_follower)
    plot_racing_line(Track.silverstone(), r, tmp_path / "line.png")
    assert (tmp_path / "line.png").stat().st_size > 10_000


def test_plot_crashed_lap_still_writes_png(tmp_path):
    import numpy as np
    e = np.empty(0)
    plot_racing_line(Track.silverstone(), HotlapResult(None, True, e, e, e), tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 5_000
