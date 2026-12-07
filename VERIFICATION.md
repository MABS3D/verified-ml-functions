# Verification record

The [current GitHub Actions run list](https://github.com/MABS3D/verified-ml-functions/actions/workflows/verify.yml) records the commit, tool output and result for each public run. Here is what we also checked locally for the first release on 7 December 2026.

| Check | Result | What it covers |
| --- | --- | --- |
| Lean 4.32.2 and Mathlib | All 42 paper groups compiled | The project sources were built in a fresh directory using the nine dependency revisions in the lockfile. |
| Axiom audit | 3,913 declarations checked | This includes 2,674 theorem declarations, counting generated ones. The only transitive axioms found were `propext`, `Classical.choice` and `Quot.sound`. |
| PyTorch with CUDA disabled | 241 passed, 3 skipped | The three skips are two explicit CUDA cases and the native BF16 case. |
| PyTorch with CUDA available | 299 passed, 1 skipped | A GeForce GTX 1070 Ti ran the supported CUDA cases. The native BF16 case requires Ampere or newer. |

We ran the Python tests on a fresh copy of the files selected for release, using PyTorch 2.6.0 with CUDA 12.4, NumPy 2.4.3 and pytest 8.4.2. Some tests create extra cases when CUDA is available. That is why the two runs collected different totals. We did not run these tests on an A100.

## What the numbers mean

Every Lean proof applies to the mathematical objects and hypotheses in its statement. A helper identity and a main result can both produce a theorem declaration, so the count above does not measure how much of a paper has been proved.

The Python tests compare concrete tensors, gradients, or finite examples. A test may use a scalar loop, a separate matrix calculation, an exact finite enumeration, or fixed expected values. The [paper guides](README.md#find-a-paper) say which comparison was made. Passing these tests leaves room for floating-point error, untested inputs and differences on other devices.

For two small examples, see the [explicit attention-head calculation](Papers/GatedAttention/tests/test_gated_attention.py) and the [positive and negative clipping cases in DAPO](Papers/DAPO/tests/test_dapo.py).
