"""Smoke test: the package imports and exposes a version string."""

import ami_dq


def test_version_is_defined():
    assert isinstance(ami_dq.__version__, str)
    assert ami_dq.__version__
