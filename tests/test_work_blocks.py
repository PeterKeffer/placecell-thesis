from __future__ import annotations

import pytest

from placecell_research.numerics.work_blocks import WORKER_COUNT_ENV_VAR, analysis_worker_count


@pytest.mark.parametrize(
    ("uses_blas", "configured", "expected"),
    [(True, "", 5), (False, "", 20), (True, "3", 3), (False, "3", 3)],
)
def test_only_blas_work_leaves_cores_for_blas_threads(
    monkeypatch, uses_blas, configured, expected
) -> None:
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "20")
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv(WORKER_COUNT_ENV_VAR, configured)
    assert analysis_worker_count(999, uses_blas=uses_blas) == expected
