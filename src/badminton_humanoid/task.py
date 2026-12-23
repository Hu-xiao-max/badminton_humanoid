"""Registers the tasks with mjlab (loaded through the ``mjlab.tasks`` entry point)."""

import os

import torch
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfg import attack_env_cfg, attack_ppo_cfg, badminton_env_cfg, badminton_ppo_cfg


class Runner(VelocityOnPolicyRunner):
  """Exports ONNX with every checkpoint and can start from another task's networks.

  Set WARM_START to a checkpoint to take over its weights but not its optimizer,
  iteration count or curriculum progress (that would be ``--agent.resume``).
  """

  def learn(self, *args, **kwargs):
    path = os.environ.get("WARM_START")
    if path and self.current_learning_iteration == 0:
      state = torch.load(path, map_location=self.device, weights_only=False)
      std = state["actor_state_dict"]["distribution.std_param"]
      std.clamp_(max=0.8)  # Less exploration noise than a run from scratch.
      self.alg.load(state, {"actor": True, "critic": True}, True)
      print(f"[INFO] Warm start from {path}")
    return super().learn(*args, **kwargs)


register_mjlab_task(
  task_id="Badminton-G1",
  env_cfg=badminton_env_cfg(),
  play_env_cfg=badminton_env_cfg(play=True),
  rl_cfg=badminton_ppo_cfg(),
  runner_cls=Runner,
)
register_mjlab_task(
  task_id="Badminton-G1-Attack",
  env_cfg=attack_env_cfg(),
  play_env_cfg=attack_env_cfg(play=True),
  rl_cfg=attack_ppo_cfg(),
  runner_cls=Runner,
)
