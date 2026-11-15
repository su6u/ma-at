import os

import pytest
import torch

os.environ.setdefault("WANDB_MODE", "disabled")
torch.set_num_threads(2)


@pytest.fixture
def tiny_probe():
    from maat.config import ProbeConfig

    return ProbeConfig(reps={1: 40, 3: 8}, n_canary=8, n_heldout=24, fleet_size=4, focal_lags=(0, 1, 2, 4, 8), grid_every=5)
