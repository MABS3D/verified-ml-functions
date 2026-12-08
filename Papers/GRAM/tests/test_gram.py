import unittest
from dataclasses import replace

import torch
from torch import nn
from torch.testing import assert_close

from Papers.GRAM.pytorch import GRAM, GRAMConfig, ImageConfig, majority_vote, train_batch
from Papers.GRAM.pytorch.evaluation import (
    ArcTransform, canonical_coloring, compute_at_accuracy, coverage, frechet_distance,
    graph_conflicts, graph_input, graph_valid, inception_score, pass_at_k, queens_valid,
    sudoku_valid,
)
from Papers.GRAM.pytorch.objectives import (
    DiagonalGaussian, act_q_loss, balanced_kl, diagonal_kl, generalized_advantage,
    lprm_loss, ppo_clipped,
)
from Papers.GRAM.pytorch.ppo import LatentCritic, collect_rollout, prior_optimizer, update_prior


def small_config(**overrides):
    base = GRAMConfig(
        4, 4, dim=12, attention_heads=2, ffn_dim=18, blocks=1, refinements=2,
        register_tokens=2, transitions=3, supervision=2, noise_dim=6,
    )
    return replace(base, **overrides)


class GramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)
        self.x = torch.tensor([[1, 3, 2, 1], [3, 1, 1, 2]])
        self.y = torch.tensor([[2, 1, 3, 0], [1, 2, 2, 3]])

    def test_gaussian_formula_and_gradients(self):
        mq, lq, mp, lp = [torch.randn(2, 3, dtype=torch.float64, requires_grad=True) for _ in range(4)]
        q, p = DiagonalGaussian(mq, lq), DiagonalGaussian(mp, lp)
        q_ref = torch.distributions.Normal(mq, (lq / 2).exp())
        p_ref = torch.distributions.Normal(mp, (lp / 2).exp())
        expected = torch.distributions.kl_divergence(q_ref, p_ref)
        actual = diagonal_kl(q, p)
        assert_close(actual, expected)
        assert_close(p.log_prob(q.mean), p_ref.log_prob(q.mean))
        assert_close(q.rsample(torch.ones_like(mq)), mq + q_ref.scale)
        params = (mq, lq, mp, lp)
        direct = torch.autograd.grad(expected.sum(), params, retain_graph=True)
        balanced = balanced_kl(q, p, 0.8)
        assert_close(balanced, expected)
        found = torch.autograd.grad(balanced.sum(), params)
        for g, ref, multiplier in zip(found, direct, (0.2, 0.2, 0.8, 0.8)):
            assert_close(g, multiplier * ref)

    def test_transition_equations_and_weight_sharing(self):
        model = GRAM(small_config(noise_dim=None))
        model.core = nn.Identity()
        e = model.encode(self.x)
        z = model.initial_state(e)
        noise = torch.zeros(1, 2, 4, 12)
        new, (draw,) = model.transition(z, e, standards=noise)
        expected_low = z.low + 2 * (z.high + e)
        u = z.high + expected_low
        assert_close(new.low, expected_low)
        assert_close(new.high[:, :2], u[:, :2])
        assert_close(new.high[:, 2:], u[:, 2:] + draw.prior.mean)

    def test_truncation_and_detached_carry(self):
        model = GRAM(small_config())
        e = model.encode(self.x)
        carry = model.initial_state(e)
        carry = type(carry)(carry.high.clone().requires_grad_(), carry.low.clone().requires_grad_())
        calls = []
        hook = model.core.register_forward_hook(lambda *args: calls.append(torch.is_grad_enabled()))
        standards = torch.randn(3, 1, 2, 4, 6)
        segment = model.training_segment(self.x, self.y, carry, standards=standards)
        hook.remove()
        self.assertEqual(calls, [False] * 6 + [True] * 3)
        with torch.no_grad():
            state = carry
            features = model.target_features(self.y)
            for noise in standards:
                state, _ = model.transition(state, e, features, standards=noise)
            assert_close(segment.carry.high, state.high)
        (segment.ce + segment.kl).sum().backward()
        self.assertIsNone(carry.high.grad)
        self.assertIsNotNone(model.posterior_head.down.weight.grad)
        self.assertIsNotNone(model.prior_head.down.weight.grad)

    def test_full_elbo_matches_explicit_sample_path(self):
        model = GRAM(small_config(transitions=2, supervision=1))
        a = torch.Generator().manual_seed(23)
        b = torch.Generator().manual_seed(23)
        result = model.full_elbo(self.x, self.y, generator=a)
        embedding = model.encode(self.x)
        q_features = model.target_features(self.y)
        z = model.initial_state(embedding)
        kls = []
        for _ in range(2):
            z, (draw,) = model.transition(z, embedding, q_features, generator=b)
            kls.append(diagonal_kl(draw.posterior, draw.prior).sum(dim=(-1, -2)))
        log_prob = model.decode(z).log_softmax(dim=-1).gather(-1, self.y[..., None]).squeeze(-1)
        expected = (log_prob * (self.y != 0)).sum(dim=1) - sum(kls)
        assert_close(result, expected)
        assert_close(model.full_elbo(self.x, self.y, samples=3).shape, result.shape)

    def test_parallel_prior_act_and_voting(self):
        model = GRAM(small_config(lprm_weight=1))
        with torch.no_grad():
            model.halt_head.weight.zero_()
            model.halt_head.bias.copy_(torch.tensor([1.0, 2.0]))
        for variant, depth in ((None, 2), ("single", 1), ("double", 2)):
            result = model.predict(self.x, width=4, act=variant, selector="lprm")
            self.assertEqual(result.candidates.shape, (2, 4, 4))
            self.assertTrue((result.steps == depth).all())
            expected = result.candidates[torch.arange(2), result.scores.argmax(dim=1)]
            assert_close(result.selected, expected)
        answers = torch.tensor([[[1, 1], [2, 2], [1, 2], [2, 2]]])
        assert_close(majority_vote(answers), answers[:, 1])
        assert_close(majority_vote(answers[:, :2]), answers[:, 0])
        self.assertEqual(model.generate(3).shape, (3, 4))

    def test_training_updates_each_supervision_segment(self):
        model = GRAM(small_config(lprm_weight=0.1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before = model.core[0].ff.down.weight.detach().clone()
        losses = train_batch(model, optimizer, self.x, self.y, act=None)
        self.assertTrue(losses.isfinite().all())
        self.assertEqual(losses.shape, (2,))
        self.assertFalse(torch.equal(before, model.core[0].ff.down.weight))
        q = torch.tensor([[0.5, 0.2], [0.2, 0.7]])
        next_q = torch.tensor([[0.1, 0.4], [0.3, 0.8]])
        assert_close(act_q_loss(q, torch.tensor([1, 0]), next_q, terminal=torch.tensor([0, 1]).bool()),
                     torch.tensor([0.29, 0.53]))
        assert_close(lprm_loss(torch.tensor([[0., 0.5], [1., 0.5]]), torch.tensor([0, 1])),
                     torch.tensor([0.25, 0.25]))

    def test_image_and_sudoku_frontends(self):
        img = ImageConfig(4, 6, 1, 2, groups=2)
        model = GRAM(small_config(vocab_size=3, seq_len=24, image=img, transitions=1))
        x = torch.randint(1, 3, (2, 24))
        result = model.training_segment(torch.ones_like(x), x)
        self.assertEqual(result.logits.shape, (2, 24, 3))
        self.assertEqual(result.carry.high.shape, (2, 8, 12))
        self.assertTrue(result.kl.isfinite().all())
        result.ce.mean().backward()
        self.assertIsNotNone(model.patch.conv[0].weight.grad)
        sudoku = GRAM(small_config(sudoku_mlp=True, transitions=1))
        self.assertEqual(sudoku(self.x).shape, self.x.shape)

    def test_low_level_ablation(self):
        model = GRAM(small_config(placement="every-low", low_kl="mean"))
        e = model.encode(self.x)
        z = model.initial_state(e)
        target = model.target_features(self.y)
        one = torch.ones(2, 2, 4, 6)
        zero = torch.zeros_like(one)
        one_state, draws = model.transition(z, e, target, standards=one)
        zero_state, _ = model.transition(z, e, target, standards=zero)
        self.assertEqual(len(draws), 2)
        self.assertFalse(torch.equal(one_state.low, zero_state.low))
        last_low = GRAM(small_config(placement="last-low"))
        e = last_low.encode(self.x)
        _, draws = last_low.transition(last_low.initial_state(e), e)
        self.assertEqual(len(draws), 1)

    def test_ppo_freezes_rest_of_model(self):
        model = GRAM(small_config())
        critic = LatentCritic(model.config.dim)
        optimizer = prior_optimizer(model, critic, 1e-3, 1e-3)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        rollout = collect_rollout(model, critic, self.x, lambda pred, x: (pred == x).all(dim=1),
                                  trajectories=2, horizon=3)
        stats = update_prior(model, critic, optimizer, rollout)
        self.assertTrue(stats.isfinite().all())
        changes = {name for name, p in model.named_parameters() if not torch.equal(p, before[name])}
        self.assertTrue(changes)
        self.assertTrue(all(name.startswith("prior_head.") for name in changes))
        reward = torch.tensor([[0., 1.]])
        value = torch.zeros_like(reward)
        done = torch.tensor([[False, True]])
        assert_close(generalized_advantage(reward, value, value, done), torch.tensor([[0.9405, 1.0]]))
        assert_close(ppo_clipped(torch.tensor([2., -2.]).logsumexp(0).repeat(2),
                                 torch.zeros(2), torch.tensor([1., -1.]))[0], torch.tensor(1.2))

    def test_benchmark_calculations(self):
        sudoku = torch.tensor([((r * 3 + r // 3 + c) % 9) + 2 for r in range(9) for c in range(9)])
        self.assertTrue(sudoku_valid(sudoku))
        bad = sudoku.clone()
        bad[0] = bad[1]
        self.assertFalse(sudoku_valid(bad))
        board = torch.ones(4, 4, dtype=torch.long)
        board[torch.arange(4), torch.tensor([1, 3, 0, 2])] = 2
        self.assertTrue(queens_valid(board.flatten(), 4))
        adjacency = torch.ones(3, 3, dtype=torch.long) - torch.eye(3, dtype=torch.long)
        g = graph_input(adjacency)
        self.assertTrue(graph_valid(g, torch.tensor([3, 4, 5]), 3))
        self.assertEqual(graph_conflicts(g, torch.tensor([3, 3, 5]), 3).item(), 1)
        self.assertEqual(canonical_coloring([5, 4, 5, 3]), (0, 1, 0, 2))
        self.assertEqual(coverage([1, 1, 3], [1, 2]), 0.5)
        self.assertTrue(pass_at_k(torch.tensor([[[3], [2]]]), torch.tensor([[2]])).item())
        grid = torch.tensor([[0, 1, 2], [2, 0, 1]])
        transform = ArcTransform(1, True, (0, 2, 1))
        assert_close(transform.inverse(transform.apply(grid)), grid)
        self.assertAlmostEqual(compute_at_accuracy(1, .1, 4, .9, .5), 2)
        assert_close(inception_score(torch.eye(3)), torch.tensor(3., dtype=torch.float64))
        sample = torch.eye(3)
        assert_close(frechet_distance(sample, sample + 1), torch.tensor(3., dtype=torch.float64))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_forward_and_backward(self):
        model = GRAM(small_config()).cuda()
        x, y = self.x.cuda(), self.y.cuda()
        optimizer = torch.optim.AdamW(model.parameters())
        losses = train_batch(model, optimizer, x, y, act=None)
        self.assertTrue(torch.isfinite(losses).all())
        result = model.predict(x, width=3)
        self.assertEqual(result.candidates.shape, (2, 3, 4))
        self.assertTrue(result.selected.is_cuda)


if __name__ == "__main__":
    unittest.main()
