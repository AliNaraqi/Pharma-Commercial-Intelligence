"""Shared pytest fixtures.

Unlike the synthetic predecessor of this project, tests cannot regenerate their
own data: the inputs are 20 GB of real CMS files. So fixtures attach READ-ONLY
to whatever warehouse exists locally, and any test that needs it is skipped
when no ingest has been run. Pure-function tests - PSI arithmetic, forecast
metrics, the grounding audit, the naming rubric - never touch the warehouse and
always run.
"""
from __future__ import annotations

import pytest

from src import config as cfg
from src.data_acquisition import cms


def _warehouse_ready() -> bool:
    return cfg.DUCKDB_PATH.exists() and bool(cms.ingested_years())


requires_warehouse = pytest.mark.skipif(
    not _warehouse_ready(),
    reason="No local CMS warehouse. Run `python main.py` to build one.",
)


@pytest.fixture(scope="session")
def _views_built():
    """Build the DuckDB views once per session, then release the file.

    Views are just definitions over the Parquet store, so building them is
    cheap and they persist in the .duckdb file for every later connection.
    """
    if not _warehouse_ready():
        pytest.skip("No local CMS warehouse")
    from src.etl.pipeline import build_views, connect

    connection = connect()
    try:
        build_views(connection)
    finally:
        connection.close()
    return True


@pytest.fixture()
def con(_views_built):
    """A short-lived warehouse connection, opened and closed per test.

    Deliberately NOT session-scoped. DuckDB allows only one handle to a
    database file at a time, so a connection held open across the session
    blocks anything else that needs the file - including the integration test
    that runs `main.py` as a subprocess, which failed in the full suite while
    passing in isolation. Opening per test costs milliseconds and removes the
    whole class of ordering-dependent lock failures.
    """
    from src.etl.pipeline import connect

    connection = connect()
    yield connection
    connection.close()


@pytest.fixture()
def years(con) -> list[int]:
    return cms.ingested_years()


@pytest.fixture()
def has_detail(con) -> bool:
    """Whether provider x drug detail exists (targeting needs it)."""
    try:
        con.execute("SELECT 1 FROM fact_provider_drug LIMIT 1")
        return True
    except Exception:
        return False
