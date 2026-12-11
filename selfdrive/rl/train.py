"""PPO training on Silverstone, with a periodic hotlap as the real yardstick."""

from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from selfdrive.render.geometry import format_lap

from .env import DriveEnv
from .hotlap import model_policy, run_hotlap


VECNORM = "vecnormalize.pkl"
GAMMA = 0.99


class HotlapCallback(BaseCallback):
    """Every ``eval_every`` timesteps: hotlap the live policy, log it, save checkpoints."""

    def __init__(self, run_dir: Path, eval_every: int):
        super().__init__()
        self.run_dir = run_dir
        self.eval_every = eval_every
        self.best = self._saved_best()
        self._next = eval_every

    def _saved_best(self) -> float:
        """Fastest lap recorded by an earlier session of this run, else infinity."""
        try:
            return float(json.loads((self.run_dir / "best.json").read_text())["lap_time"])
        except FileNotFoundError:
            return float("inf")

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next:
            self._next = self.num_timesteps + self.eval_every
            self._evaluate()
        return True

    def _evaluate(self) -> None:
        result = run_hotlap(model_policy(self.model))
        self.logger.record("hotlap/crashed", 1 if result.crashed else 0)
        if result.lap_time is None:
            print(f"[{self.num_timesteps:>11,}] hotlap: crashed" if result.crashed
                  else f"[{self.num_timesteps:>11,}] hotlap: no lap", flush=True)
        else:
            self.logger.record("hotlap/lap_time", result.lap_time)
            print(f"[{self.num_timesteps:>11,}] hotlap: {format_lap(result.lap_time)}",
                  flush=True)
            if result.lap_time < self.best:
                self.best = result.lap_time
                self.model.save(self.run_dir / "best")
                (self.run_dir / "best.json").write_text(json.dumps(
                    {"lap_time": result.lap_time, "timesteps": self.num_timesteps}))
        self.model.save(self.run_dir / "latest")
        vec = getattr(self, "training_env", None)
        if isinstance(vec, VecNormalize):
            vec.save(str(self.run_dir / VECNORM))


DEFAULT_CRASH_PENALTY = 300.0


def resolve_crash_penalty(args, run_dir: Path) -> float:
    """Penalty for this session: a resumed run keeps the one in its config.json."""
    if not args.resume:
        return DEFAULT_CRASH_PENALTY if args.crash_penalty is None else args.crash_penalty
    saved = float(json.loads((run_dir / "config.json").read_text())["crash_penalty"])
    if args.crash_penalty is not None and args.crash_penalty != saved:
        raise SystemExit(f"{run_dir} was trained with --crash-penalty {saved:g}; "
                         f"refusing to resume with {args.crash_penalty:g}")
    return saved


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=30_000_000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=500_000)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--resume", action="store_true",
                    help="continue an existing run from its latest.zip; --steps is then "
                         "the number of additional steps")
    ap.add_argument("--crash-penalty", type=float, default=None,
                    help="reward penalty when a wheel leaves the track (default 300; "
                         "50 and 100 never learned to brake); a resumed run keeps its own")
    args = ap.parse_args(argv)

    run_dir = args.runs_dir / args.name
    if run_dir.exists() and not args.resume:
        raise SystemExit(f"{run_dir} exists; pass --resume to continue it or pick another --name")
    if args.resume and not (run_dir / "latest.zip").exists():
        raise SystemExit(f"cannot resume: {run_dir / 'latest.zip'} not found")
    crash_penalty = resolve_crash_penalty(args, run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        config["crash_penalty"] = crash_penalty
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    make_env = functools.partial(DriveEnv, crash_penalty=crash_penalty)
    venv = VecMonitor(SubprocVecEnv([make_env for _ in range(args.envs)]))
    env = venv
    try:
        # Reward normalisation is training-only; observations stay raw.
        stats = run_dir / VECNORM
        if args.resume and stats.exists():
            env = VecNormalize.load(str(stats), venv)
            env.training = True
            env.norm_reward = True
        else:
            env = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=GAMMA)
        if args.resume:
            model = PPO.load(run_dir / "latest", env=env, device="cpu",
                             tensorboard_log=str(run_dir / "tb"))
        else:
            model = PPO("MlpPolicy", env, gamma=GAMMA, n_steps=2048, batch_size=4096,
                        tensorboard_log=str(run_dir / "tb"), device="cpu")
        model.learn(args.steps, callback=HotlapCallback(run_dir, args.eval_every),
                    reset_num_timesteps=not args.resume)
        model.save(run_dir / "latest")
        env.save(str(stats))
    finally:
        env.close()


if __name__ == "__main__":
    main()
