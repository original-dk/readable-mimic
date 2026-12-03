from copy import deepcopy
import math
import torch

from readable_mimic.func_encoder import FuncEncoder, HEIGHT_SCAN_SHAPE
from readable_mimic.stage3_terrain import ProceduralTerrainAtlas
from readable_mimic.terrain import height_scan
from readable_mimic.train_func_encoder_stage3 import Stage3Critic, compute_gae, ppo_update, save_stage3


def test_procedural_terrain_atlas_covers_continuous_heights_and_scans():
    atlas = ProceduralTerrainAtlas(num_tiles=32, seed=0, device="cpu")
    assert atlas.num_tiles == 32
    assert atlas.tile_boxes.shape[0] == 32 and atlas.tile_boxes.shape[2] == 10
    assert atlas.waypoints.shape[0] == 32 and atlas.waypoints.shape[2] == 3
    assert (atlas.waypoint_counts >= 2).all()

    heights = [b[9] for b in atlas.boxes]
    assert len(heights) > 10
    assert min(heights) < 0.30 and max(heights) > 0.65

    state = (torch.tensor([[0.0, 0.0, 0.78]]).expand(4, -1), torch.eye(3).expand(4, -1, -1))
    scans = height_scan(state, atlas.tile_boxes[:4], HEIGHT_SCAN_SHAPE)
    assert scans.shape == (4, 187) and torch.isfinite(scans).all()


def test_compute_gae_bootstraps_timeouts_and_zeros_terminations():
    rewards = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    values = torch.tensor([[0.5, 0.5], [1.0, 1.0]])
    last_value = torch.tensor([3.0, 3.0])
    # Env 0 terminates at t=1 (no bootstrap); Env 1 times out at t=1 (bootstraps last_value).
    terminations = torch.tensor([[False, False], [True, False]])
    dones = torch.tensor([[False, False], [True, True]])
    adv, ret = compute_gae(rewards, values, last_value, terminations, dones, gamma=0.9, lam=0.5)
    assert math.isclose(adv[1, 0].item(), 2.0 - 1.0, rel_tol=1e-5)
    assert math.isclose(adv[1, 1].item(), 2.0 + 0.9 * 3.0 - 1.0, rel_tol=1e-5)
    torch.testing.assert_close(ret, adv + values)


def test_stage3_ppo_update_and_checkpoint_format(tmp_path):
    arch = {"observation_dim": 12, "history_length": 3, "hidden_dims": (16,), "embed_dim": 16}
    encoder = FuncEncoder(**arch)
    init_encoder = deepcopy(encoder).eval().requires_grad_(False)
    log_std = torch.nn.Parameter(torch.full((32,), math.log(0.12)))
    critic = Stage3Critic(input_dim=20, hidden_dims=(16,))
    optimizer = torch.optim.Adam(list(encoder.parameters()) + [log_std] + list(critic.parameters()), lr=1e-3)

    n = 16
    histories = torch.randn(n, 3, 12)
    goals = torch.randn(n, 3)
    scans = torch.randn(n, 187)
    critic_obs = torch.randn(n, 20)
    with torch.no_grad():
        z_mean = encoder(histories, goals, scans)
        dist = torch.distributions.Normal(z_mean, log_std.exp())
        latents = dist.sample()
        old_logp = dist.log_prob(latents).sum(-1)
    advantages = torch.randn(n)
    returns = torch.randn(n)

    before = encoder.network[0].weight.detach().clone()
    init_before = init_encoder.network[0].weight.detach().clone()
    p_loss, v_loss, a_loss = ppo_update(
        encoder, log_std, critic, init_encoder, optimizer,
        (histories, goals, scans, critic_obs, latents, old_logp, advantages, returns),
        epochs=2, minibatches=2, anchor_coef=0.05,
    )
    assert all(math.isfinite(x) for x in (p_loss, v_loss, a_loss))
    assert not torch.equal(before, encoder.network[0].weight)
    torch.testing.assert_close(init_before, init_encoder.network[0].weight)

    save_stage3(tmp_path, encoder, arch, tmp_path / "teacher.pt", iteration=10)
    saved = torch.load(tmp_path / "last.pt", weights_only=True)
    assert saved["architecture"] == arch and saved["iteration"] == 10
    reloaded = FuncEncoder(**saved["architecture"])
    reloaded.load_state_dict(saved["func_encoder"])
