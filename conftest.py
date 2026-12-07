"""Use repeatable inputs even when running a single test from the collection."""
import hashlib
import random

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def seed_example(request):
    seed = int.from_bytes(hashlib.sha256(request.node.nodeid.encode()).digest()[:4], "big")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
