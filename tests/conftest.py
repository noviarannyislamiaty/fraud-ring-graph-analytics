import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraudring.config import GeneratorConfig, PipelineConfig  # noqa: E402
from fraudring.generate import generate  # noqa: E402
from fraudring.pipeline import run_pipeline  # noqa: E402

SMALL_RINGS = {"synthetic_identity": 4, "mule_chain": 4, "circular": 4, "bust_out": 4}


def small_gen_cfg(seed=7):
    return GeneratorConfig(seed=seed, n_legit=900, n_rings_per_type=dict(SMALL_RINGS), shared_ip_hubs=10,
                           legit_agents=20, legit_dormant_bursts=25, legit_tight_groups=10, legit_cycle_pairs=20)


@pytest.fixture(scope="session")
def gen_cfg():
    return small_gen_cfg()


@pytest.fixture(scope="session")
def data(gen_cfg):
    return generate(gen_cfg)


@pytest.fixture(scope="session")
def pcfg():
    return PipelineConfig(seed=7)


@pytest.fixture(scope="session")
def result(data, pcfg):
    return run_pipeline(data, pcfg)
