import math
import random
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.testing import assert_close

from Papers.ARB.pytorch import PERIOD, ArithmeticResidualBlock, Op, ResidueCore, TokenIds
from Papers.ARB.pytorch.core import PRIMES
from Papers.ARB.pytorch.interface import extract_terminal, next_token_nll, staged_loss


IDS = TokenIds(tuple(map(ord, "0123456789")), tuple(map(ord, "+-*/")), ord("="), (ord(" "),))


def rows(*strings, device="cpu"):
    length = max(map(len, strings))
    data = torch.tensor([list(map(ord, s)) + [0] * (length - len(s)) for s in strings], device=device)
    return data, data.new_tensor(list(map(len, strings)))


class ArithmeticResidualBlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_circle_identities_cover_all_residue_pairs(self):
        core = ResidueCore()
        residues = torch.arange(max(PRIMES))
        pairs = torch.cartesian_prod(residues, residues)
        a = pairs[:, :1].remainder(core.primes)
        b = pairs[:, 1:].remainder(core.primes)
        ax, ay = core.points(a).unbind(-1)
        bx, by = core.points(b).unbind(-1)
        for sign in (-1, 1):
            point = torch.stack((ax * bx - ay * sign * by, ay * bx + ax * sign * by), dim=-1)
            assert_close(core.decode_points(point), (a + sign * b).remainder(core.primes))

    def test_decimal_coefficients(self):
        core = ResidueCore()
        numbers = torch.tensor([0, 7, 999, 1000000, PERIOD - 1])
        assert_close(core.encode(core.digits_lsf(numbers)), numbers[:, None].remainder(core.primes))
        self.assertEqual(list(core.parameters()), [])

    def test_all_nonsingular_lane_masks_including_one_remaining(self):
        # Pick the largest valid quotient for each exact divisor.
        bad_products = [
            math.prod(p for i, p in enumerate(PRIMES) if (mask >> i) & 1)
            for mask in range((1 << len(PRIMES)) - 1)
        ]
        b = torch.tensor(bad_products)
        expected = (PERIOD - 1) // b
        a = expected * b
        value, valid = ResidueCore()(a, b, torch.full_like(a, Op.DIV))
        self.assertTrue(valid.all())
        assert_close(value, expected)

    def test_random_operations_and_boundaries(self):
        rng = random.Random(2026)
        cases = [
            (PERIOD - 1, 1, Op.ADD, None), (PERIOD, 0, Op.ADD, None),
            (-1, 0, Op.ADD, None), (2**62, 2**62, Op.MUL, None),
            (PERIOD - 1, 2, Op.MUL, None), (1, 2, Op.SUB, None),
            (7, 0, Op.DIV, None), (5, 2, Op.DIV, None), (0, 7, Op.DIV, 0),
            (999, 999, Op.MUL, 998001), (PERIOD - 1, 1, Op.MUL, PERIOD - 1),
        ]
        for _ in range(250):
            a, b = rng.randrange(PERIOD), rng.randrange(PERIOD)
            op = rng.choice(list(Op))
            if op == Op.ADD:
                v = a + b
            elif op == Op.SUB:
                v = a - b
            elif op == Op.MUL:
                v = a * b
            else:
                v = a // b if b and a % b == 0 else -1
            cases.append((a, b, op, v if 0 <= v < PERIOD else None))
        a, b, op = (torch.tensor(field) for field in zip(*(case[:3] for case in cases)))
        result, valid = ResidueCore()(a, b, op)
        self.assertEqual([x if ok else None for x, ok in zip(result.tolist(), valid.tolist())],
                         [case[3] for case in cases])
        x = torch.arange(20).reshape(4, 5).T
        z, flag = ResidueCore()(x, x, torch.zeros_like(x))
        self.assertTrue(flag.all())
        assert_close(z, 2 * x)

    def test_token_guards_and_teacher_forced_boundaries(self):
        text = ("Solve:  84 / 7 =", "2+2=5", "1 + 2+3=", "-4+5=", "1+2==",
                "x = y", "1 2+3=", "3+4= ", "preceding 1+2=3. 4*5=", "35+23=58")
        x, lens = rows(*text)
        lens[-1] -= 2
        batch = extract_terminal(x, IDS, lens)
        self.assertEqual(batch.syntax.tolist(), [True, False, False, False, False, False,
                                                  False, False, True, True])
        model = ArithmeticResidualBlock(IDS, 8, 128, nn.Linear(8, 128))
        route = model.prepare(x, lens)
        self.assertEqual(route.results.tolist(), [12, 0, 0, 0, 0, 0, 0, 0, 20, 58])
        expected = [(i, int(lens[i]) - 1 + j, j) for i in (0, 8, 9)
                    for j in range(2) if int(lens[i]) - 1 + j < x.shape[1]]
        pairs = list(zip(*(t.tolist() for t in route.active(x.shape[1]))))
        self.assertEqual(pairs, expected)
        before, _, indices = route.active(1, offset=int(lens[-1]))
        self.assertIn(9, before.tolist())
        self.assertEqual(indices[before == 9].tolist(), [1])

    def test_no_trigger_bypasses_frozen_core_and_trainable_paths(self):
        torch.manual_seed(8)
        x, lenses = rows("ordinary text", "2/0=", "1-5=", "2+2=4")
        embed = nn.Embedding(128, 8)
        before_mid = nn.Linear(8, 8)
        after_mid = nn.Linear(8, 8)
        norm = nn.RMSNorm(8)
        base = nn.Linear(8, 128)
        model = ArithmeticResidualBlock(IDS, 8, 128, base)
        with (
            patch.object(model.core, "compute_valid", side_effect=AssertionError("core must be bypassed")),
            patch.object(model.mid.mapping, "forward", side_effect=AssertionError("mid must be bypassed")),
            patch.object(model.final.mapping, "forward", side_effect=AssertionError("final must be bypassed")),
            patch.object(model.head.up, "forward", side_effect=AssertionError("head adapter must be bypassed")),
        ):
            expected = base(norm(after_mid(before_mid(embed(x)))))
            actual = model(x, embed, before_mid, after_mid, norm, prompt_lengths=lenses)
        self.assertTrue(torch.equal(actual, expected))

    def test_residual_and_head_update_only_active_positions_with_gradients(self):
        torch.manual_seed(9)
        x, lens = rows("84/7=12", "padding")
        lens[0] -= 2
        base = nn.Linear(8, 128)
        model = ArithmeticResidualBlock(IDS, 8, 128, base)
        with torch.no_grad():
            model.head.up.weight.fill_(0.1)
        route = model.prepare(x, lens)
        h = torch.randn(2, x.shape[1], 8)
        positions = torch.zeros_like(x, dtype=torch.bool)
        positions[0, 4:6] = True
        y = model.final(model.mid(h, route), route)
        self.assertTrue(torch.equal(y[~positions], h[~positions]))
        self.assertFalse(torch.equal(y[positions], h[positions]))
        logits = model.head(y, route)
        self.assertTrue(torch.equal(logits[~positions], base(y)[~positions]))
        target = torch.full_like(x, ord("1"))
        arithmetic = next_token_nll(logits, target, positions)
        loss = staged_loss(arithmetic.detach(), arithmetic)
        loss.backward()
        for parameter in (model.mid.gate, model.final.gate, model.head.up.weight, model.head.down.weight):
            self.assertGreater(float(parameter.grad.abs().sum()), 0)
        self.assertIsNone(base.weight.grad)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_routes_and_math_match_cpu(self):
        x, lens = rows("84/7=", "999*999=", "7/2=", "7113106/323323=")
        cpu = ArithmeticResidualBlock(IDS, 8, 128, nn.Linear(8, 128))
        expected = cpu.prepare(x, lens)
        result = cpu.cuda().prepare(x.cuda(), lens.cuda())
        assert_close(result.results.cpu(), expected.results)
        self.assertEqual(result.results.tolist(), [12, 998001, 0, 22])
        self.assertEqual(result.valid.tolist(), [True, True, False, True])
