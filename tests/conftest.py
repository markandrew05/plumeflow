import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from plumeflow.synthetic import generate  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory):
    """8-s synthetic plume: eruption onset at 2 s, white cloud beside the plume."""
    d = tmp_path_factory.mktemp("synthetic")
    path = str(d / "plume.mp4")
    truth = generate(path, seconds=8, seed=3, onset_s=2.0, white_cloud=True)
    return path, truth


@pytest.fixture(scope="session")
def steady_video(tmp_path_factory):
    """6-s synthetic plume present from the start (no onset delay)."""
    d = tmp_path_factory.mktemp("steady")
    path = str(d / "plume.mp4")
    truth = generate(path, seconds=6, seed=5)
    return path, truth
