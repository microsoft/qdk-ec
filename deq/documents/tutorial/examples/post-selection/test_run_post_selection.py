"""Exercise the post-selection runner's cross-platform file locks."""

from pathlib import Path

import pytest

from run_post_selection import exclusive_lock


def test_exclusive_lock_rejects_other_holders_until_released(tmp_path: Path):
    path = tmp_path / "runner.lock"
    first = path.open("a")
    with exclusive_lock(first, blocking=False):
        with path.open("a") as second, pytest.raises(BlockingIOError):
            with exclusive_lock(second, blocking=False):
                pass
    first.close()
    with path.open("a") as third, exclusive_lock(third):
        pass
