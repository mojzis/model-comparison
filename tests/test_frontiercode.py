import json
from datetime import date
from pathlib import Path

import httpx
import polars as pl
import pytest

from aa_lib.frontiercode import (
    Board,
    FrontierCodeError,
    add_scores,
    load_board,
    parse_board,
)

TODAY = date(2026, 12, 22)
PAYLOAD = {
    "models": ["Claude Opus 5.6", "GPT-6 Luna"],
    "efforts": {"Claude Opus 5.6": ["low", "max"], "GPT-6 Luna": ["low"]},
    "data": {
        "Claude Opus 5.6": {
            "low": {"main": {"correct": 0.6106, "new_score": 0.5621, "cost": 1.277}},
            "max": {"main": {"correct": 0.6106, "new_score": 0.5604, "cost": 12.682}},
        },
        "GPT-6 Luna": {
            "low": {"main": {"correct": 0.05, "new_score": 0.0405, "cost": 0.023}}
        },
    },
}


def _html(payload: dict) -> str:
    """The page's shape: one JSON stream split over several escaped JS strings."""
    flight = (
        '{"name":"FrontierCode 2.0 Leaderboard"}["$","$L1",null,{"payload":'
        f"{json.dumps(payload)}}}]"
    )
    cut = len(flight) // 2
    return "".join(
        f"<script>self.__next_f.push([1,{json.dumps(part)}])</script>"
        for part in (flight[:cut], flight[cut:])
    )


def _transport(status: int, text: str = "") -> httpx.MockTransport:
    return httpx.MockTransport(lambda _: httpx.Response(status, text=text))


def _no_network(_: httpx.Request) -> httpx.Response:
    pytest.fail("unexpected network call")


def test_parse_reads_rows_and_version() -> None:
    board = parse_board(_html(PAYLOAD), TODAY)
    assert board.version == "2.0"
    assert len(board.rows) == 3
    assert board.rows[0] == {
        "family": "Opus 5.6",
        "effort": "low",
        "frontiercode_score": 56.21,
        "frontiercode_cost_usd": 1.277,
    }


@pytest.mark.parametrize(
    "html",
    [
        "<html>redesigned</html>",
        _html({"efforts": {}, "data": {}}),
        _html({"efforts": {}, "data": {"GPT-6 Luna": {"low": {"other": {}}}}}),
    ],
    ids=["no-payload", "empty", "renamed-fields"],
)
def test_parse_rejects_unknown_shapes(html: str) -> None:
    with pytest.raises(FrontierCodeError):
        parse_board(html, TODAY)


def test_load_saves_then_reuses_todays_board(tmp_path: Path) -> None:
    first = load_board(
        tmp_path, TODAY, offline=False, transport=_transport(200, _html(PAYLOAD))
    )
    again = load_board(
        tmp_path, TODAY, offline=False, transport=httpx.MockTransport(_no_network)
    )
    assert first is not None
    assert again == first


@pytest.mark.parametrize(
    "transport",
    [_transport(503), _transport(200, "<html>redesigned</html>")],
    ids=["down", "redesigned"],
)
def test_load_falls_back_to_newest_saved_board(
    tmp_path: Path, transport: httpx.MockTransport
) -> None:
    (tmp_path / "2026-12-19.json").write_text('{"version": "1.1", "rows": []}')
    (tmp_path / "2026-12-20.json").write_text('{"version": "2.0", "rows": []}')
    board = load_board(tmp_path, TODAY, offline=False, transport=transport)
    assert board == Board("2.0", date(2026, 12, 20), [])


def test_load_without_any_board_is_none(tmp_path: Path) -> None:
    assert load_board(tmp_path, TODAY, offline=True) is None


def test_add_scores_leaves_unlisted_models_null() -> None:
    df = pl.DataFrame({"family": ["Opus 5.6", "GPT-6.1 Terra"], "effort": ["max"] * 2})
    out = add_scores(df, parse_board(_html(PAYLOAD), TODAY))
    assert out["frontiercode_score"].to_list() == [56.04, None]


def test_add_scores_without_board_adds_null_columns() -> None:
    df = pl.DataFrame({"family": ["Opus 5.6"], "effort": ["max"]})
    out = add_scores(df, None)
    assert out["frontiercode_score"].to_list() == [None]
    assert out["frontiercode_cost_usd"].to_list() == [None]
