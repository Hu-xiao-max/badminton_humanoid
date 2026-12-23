"""Deployment must feed the policy exactly what it saw in training."""

import mujoco
import numpy as np
import pytest
import torch
from badminton_humanoid.arena import build_arena
from badminton_humanoid.env_cfg import attack_env_cfg, badminton_env_cfg
from badminton_humanoid.match import Player
from badminton_humanoid.planner import Plan
from mjlab.envs import ManagerBasedRlEnv


@pytest.fixture(scope="module", params=["basic", "attack"])
def env(request):
  cfg = {"basic": badminton_env_cfg, "attack": attack_env_cfg}[request.param](play=True)
  cfg.scene.num_envs = 2
  cfg.commands["shot"].bank_size = 2000
  cfg.commands["shot"].target_noise = (0.0, 0.0, 0.0)
  cfg.commands["shot"].target_noise_floor = cfg.commands["shot"].time_noise = 0.0
  for name in ("encoder_bias", "foot_friction", "base_com"):
    cfg.events.pop(name, None)
  return ManagerBasedRlEnv(cfg, device="cuda:0" if torch.cuda.is_available() else "cpu")


@pytest.mark.parametrize("index", [0, 1])
def test_observations_match(env, index):
  model = build_arena(2)
  data = mujoco.MjData(model)
  torch.manual_seed(0)
  env.reset()
  player = Player(model, data, index, None, 0.7, env.command_manager.get_term("shot").style)
  shot, robot = env.command_manager.get_term("shot"), env.scene["robot"]
  action_term = env.action_manager.get_term("joint_pos")
  assert list(action_term.target_names) == player.joint_names
  np.testing.assert_allclose(action_term._scale[0].cpu().numpy(), player.scale, rtol=1e-5)
  seen = set()
  for k in range(150):
    if k == 100:
      shot.time_left[:] = shot.recover - 0.2  # Just after a strike: no shuttle to see.
    action = 0.4 * torch.randn(2, len(player.joint_names), device=env.device)
    obs = env.step(action)[0]["actor"][0].cpu().numpy()
    if k % 5:
      continue
    # Put the same state into the deployment model, in this player's half.
    d = robot.data
    pos = shot.base_pos[0].cpu().numpy().astype(float)
    R = player.to_world
    data.qpos[player.q0 : player.q0 + 3] = player.world(pos)
    q_yaw, q = np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q_yaw, R.ravel())
    mujoco.mju_mulQuat(q, q_yaw, d.root_link_quat_w[0].cpu().numpy().astype(float))
    data.qpos[player.q0 + 3 : player.q0 + 7] = q
    data.qpos[player.qadr] = d.joint_pos[0].cpu().numpy()
    data.qvel[player.v0 : player.v0 + 3] = R @ d.root_link_lin_vel_w[0].cpu().numpy()
    data.qvel[player.v0 + 3 : player.v0 + 6] = d.root_link_ang_vel_b[0].cpu().numpy()
    data.qvel[player.vadr] = d.joint_vel[0].cpu().numpy()
    mujoco.mj_forward(model, data)
    player.action = env.action_manager.action[0].cpu().numpy()  # Zero right after a reset.
    player.plan = None
    if shot.active[0]:
      as_np = lambda x: x[0].cpu().numpy().astype(float)
      player.plan = Plan(as_np(shot.hit_pos), as_np(shot.normal), float(shot.speed[0]), float(shot.time_to_hit[0]), None)
    seen.add(player.plan is not None)
    np.testing.assert_allclose(player.observation(), obs, atol=2e-3, err_msg=f"step {k}")
  assert seen == {True, False}
