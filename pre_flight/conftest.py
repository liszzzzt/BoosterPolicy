"""Shared pytest setup for the pre-flight checks.

Makes the BoosterPolicy folder importable (so tests can `import mjlab_t2`)
and builds each model once per test session.
"""

import sys
from pathlib import Path

import mujoco
import pytest

BOOSTER_POLICY_ROOT = Path(__file__).resolve().parents[1]
if str(BOOSTER_POLICY_ROOT) not in sys.path:
    sys.path.insert(0, str(BOOSTER_POLICY_ROOT))

from mjlab_t2 import t2_constants as C  # noqa: E402
from mjlab_t2 import t2_model as model_builder  # noqa: E402


@pytest.fixture(scope="session")
def t2_model():
    """The training model built by mjlab_t2/t2_model.py."""
    return model_builder.build_t2_model()


@pytest.fixture(scope="session")
def studio_model():
    """The unmodified Booster Studio model, for comparison."""
    return mujoco.MjModel.from_xml_path(str(C.STUDIO_XML))


@pytest.fixture(scope="session")
def constants():
    return C
