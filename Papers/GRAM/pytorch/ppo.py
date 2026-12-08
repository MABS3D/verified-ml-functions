"""Appendix D.9 prior-only PPO on the stochastic residual."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .objectives import generalized_advantage, ppo_clipped


class LatentCritic(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, proposal):
        return self.out(proposal.mean(dim=1)).squeeze(-1)


@dataclass(frozen=True)
class Rollout:
    proposal: Tensor
    action: Tensor
    old_log_prob: Tensor
    advantage: Tensor
    value_target: Tensor


@torch.no_grad()
def collect_rollout(model, critic, inputs, valid, *, puzzle_ids=None, trajectories=8,
                    horizon=16, gamma=0.99, lam=0.95, generator=None):
    """Reward the first valid prediction and stop at success or the depth cap."""
    if model.config.placement != "high" or model.config.guidance != "residual":
        raise ValueError("PPO uses the default high-level Gaussian residual")
    if min(trajectories, horizon) < 1:
        raise ValueError("positive trajectory count and horizon required")
    embedding = model.encode(inputs, puzzle_ids).repeat_interleave(trajectories, dim=0)
    tasks = inputs.repeat_interleave(trajectories, dim=0)
    state = model.initial_state(embedding)
    alive = torch.ones(tasks.shape[0], dtype=torch.bool, device=tasks.device)
    proposals, actions, log_probs, rewards, values, stops, used = [], [], [], [], [], [], []
    for t in range(horizon):
        u = model.proposal(state, embedding)
        p = model.prior(u.high)
        noise = p.rsample(generator=generator)
        state = type(state)(model.inject(u.high, noise), u.low)
        solved = valid(model.decode(state).argmax(dim=-1), tasks).bool() & alive
        critic_value = critic(u.high)
        done = solved | ~alive
        if t + 1 == horizon:
            done = torch.ones_like(done)
        proposals.append(u.high)
        actions.append(noise)
        log_probs.append(p.log_prob(noise).sum(dim=(-1, -2)))
        rewards.append(solved.to(critic_value))
        values.append(critic_value)
        stops.append(done)
        used.append(alive)
        alive = ~done
        if not alive.any():
            break
    reward, value, done, mask = (torch.stack(items, dim=1) for items in (rewards, values, stops, used))
    after = torch.cat((value[:, 1:], torch.zeros_like(value[:, :1])), dim=1)
    advantage = generalized_advantage(reward, value, after, done, gamma=gamma, lam=lam)
    return Rollout(
        torch.stack(proposals, dim=1)[mask],
        torch.stack(actions, dim=1)[mask],
        torch.stack(log_probs, dim=1)[mask],
        advantage[mask], (advantage + value)[mask],
    )


def prior_optimizer(model, critic, policy_rate=3e-5, critic_rate=1e-4):
    return torch.optim.Adam([
        {"params": model.prior_head.parameters(), "lr": policy_rate},
        {"params": critic.parameters(), "lr": critic_rate},
    ])


def update_prior(model, critic, optimizer, rollout, *, epochs=2, clip=0.2):
    """Optimize only prior and critic on fixed pre-action proposals."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    stats = []
    for _ in range(epochs):
        prob = model.prior(rollout.proposal).log_prob(rollout.action).sum(dim=(-1, -2))
        policy = -ppo_clipped(prob, rollout.old_log_prob, rollout.advantage, clip=clip).mean()
        critic_loss = (critic(rollout.proposal) - rollout.value_target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        (policy + 0.5 * critic_loss).backward()
        optimizer.step()
        stats.append(torch.stack((policy.detach(), critic_loss.detach())))
    return torch.stack(stats)
