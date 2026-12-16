"""Training wrapper for L20 pen-spin ablations that need spec-level changes.

The standard ``scripts/train/train_rsl_rl.py`` entrypoint supports CLI config
overrides (residual clip, timestep/decimation, etc.) but cannot modify the
hand entity spec (capsule contact proxy, hand mass scaling).  This script
reuses the same task registry, config preparation, runner and checkpoint
semantics, and wraps ``env_cfg.scene.entities["robot"].spec_fn`` before the
environment is built.  It never edits the shared task defaults.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends
from mjlab.tasks.registry import load_rl_cfg  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))

from l20_eval_full import wrap_capsule_proxy, wrap_hand_mass_scale  # noqa: E402

from wuji_mjlab.rl.runner import WujiOnPolicyRunner  # noqa: E402
from wuji_mjlab.utils.task_cfg_utils import prepare_task_cfgs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="LinkerHand_L20_PenSpin")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--max-iterations", type=int, required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--logger", default="tensorboard")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume-run", default=None)
    parser.add_argument("--resume-checkpoint", default=None)
    parser.add_argument("--overrides", nargs="*", default=[])
    parser.add_argument("--capsule-proxy", action="store_true")
    parser.add_argument("--capsule-skip-metacarpals", action="store_true")
    parser.add_argument("--hand-mass-scale", type=float, default=None)
    parser.add_argument(
        "--extra-meta",
        default=None,
        help="Optional JSON file with extra ablation metadata stored in the run dir.",
    )
    args = parser.parse_args()

    env_cfg, agent_cfg = prepare_task_cfgs(args.task, list(args.overrides), play=False)
    env_cfg.scene.num_envs = args.num_envs
    agent_cfg.max_iterations = args.max_iterations
    agent_cfg.save_interval = args.save_interval
    agent_cfg.logger = args.logger
    agent_cfg.upload_model = False
    agent_cfg.run_name = args.run_name
    agent_cfg.seed = args.seed
    env_cfg.seed = args.seed

    ablation_meta = {}
    if args.hand_mass_scale is not None:
        wrap_hand_mass_scale(env_cfg, args.hand_mass_scale)
        ablation_meta["hand_mass_scale"] = args.hand_mass_scale
    if args.capsule_proxy:
        capsule_info = wrap_capsule_proxy(
            env_cfg, skip_metacarpals=args.capsule_skip_metacarpals
        )
        ablation_meta["capsule_proxy_requested"] = capsule_info
        ablation_meta["capsule_skip_metacarpals"] = args.capsule_skip_metacarpals
    ablation_meta["overrides"] = list(args.overrides)
    if args.extra_meta:
        ablation_meta.update(json.loads(Path(args.extra_meta).read_text()))

    if args.device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    configure_torch_backends()

    experiment = agent_cfg.experiment_name
    log_root = Path("logs") / "rsl_rl" / experiment
    log_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{args.run_name}"
    log_dir = log_root / log_dir_name
    log_dir.mkdir(parents=True, exist_ok=False)
    (log_dir / "params").mkdir(parents=True, exist_ok=True)
    dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
    dump_yaml(log_dir / "params" / "agent.yaml", asdict(agent_cfg))
    (log_dir / "ablation_meta.json").write_text(
        json.dumps(ablation_meta, indent=2) + "\n"
    )
    print(f"[INFO] device={device} seed={args.seed} log_dir={log_dir}", flush=True)
    print(f"[INFO] ablation_meta={ablation_meta}", flush=True)

    resume_path = None
    if args.resume_run and args.resume_checkpoint:
        resume_path = (
            Path("logs") / "rsl_rl" / experiment / args.resume_run / args.resume_checkpoint
        )
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        print(f"[INFO] Loading checkpoint: {resume_path}", flush=True)

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
    try:
        vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = WujiOnPolicyRunner(vec_env, asdict(agent_cfg), str(log_dir), device)
        # The spec_fn wrapper has now been called during env construction, so the
        # fitted capsule metadata is available for recording.
        if args.capsule_proxy:
            ablation_meta["capsule_proxy_fitted"] = getattr(
                env_cfg, "_l20_capsule_fitted", None
            )
            (log_dir / "ablation_meta.json").write_text(
                json.dumps(ablation_meta, indent=2) + "\n"
            )
        if resume_path is not None:
            runner.load(str(resume_path))
        runner.learn(
            num_learning_iterations=args.max_iterations, init_at_random_ep_len=True
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
