import json
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from aa_lib.config import Config, load_config
from aa_lib.frontiercode import Board, add_scores
from aa_lib.tidy import normalize, select_current

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "sample.json"
FIXTURE_DAY = date(2026, 9, 30)
FIXTURE_CONFIG = ROOT / "tests" / "fixtures" / "config.toml"


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config(FIXTURE_CONFIG)


@pytest.fixture(scope="session")
def payload() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text())


@pytest.fixture(scope="session")
def all_rows(payload: dict[str, Any]) -> pl.DataFrame:
    return normalize(payload, FIXTURE_DAY)


@pytest.fixture(scope="session")
def board() -> Board:
    """Scores for two families only, so the rest exercise the nulls."""
    scores = {
        "Opus 5.5": [("low", 14.85, 0.746), ("max", 47.34, 12.821)],
        "GPT-6.1 Sol": [("low", 25.74, 0.341), ("max", 39.65, 1.029)],
    }
    return Board(
        "2.0",
        date(2026, 9, 29),
        [
            {
                "family": family,
                "effort": effort,
                "frontiercode_score": score,
                "frontiercode_cost_usd": cost,
            }
            for family, rows in scores.items()
            for effort, score, cost in rows
        ],
    )


@pytest.fixture(scope="session")
def tidy(all_rows: pl.DataFrame, cfg: Config, board: Board) -> pl.DataFrame:
    return add_scores(select_current(all_rows, cfg.vendors), board)
