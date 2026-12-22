"""Coding scores from Cognition's public FrontierCode leaderboard.

There is no API: the page embeds its data as JSON in the Next.js payload. That can
change without notice, so a failure here never stops the run. The newest saved
snapshot is used instead, and its date is shown on the charts.
"""

import json
import logging
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from aa_lib.files import dated_files, write_text_atomic

FRONTIERCODE_URL = "https://cognition.com/frontiercode"
SCORE = "frontiercode_score"
COST = "frontiercode_cost_usd"
_SCHEMA = {
    "family": pl.String,
    "effort": pl.String,
    SCORE: pl.Float64,
    COST: pl.Float64,
}
_CHUNK = re.compile(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)')
_VERSION = re.compile(r"FrontierCode (\d+(?:\.\d+)*) Leaderboard")
_PAYLOAD = '"payload":'
log = logging.getLogger(__name__)


class FrontierCodeError(RuntimeError):
    """The leaderboard page could not be fetched or no longer has the known shape."""


@dataclass(frozen=True)
class Board:
    version: str | None
    day: date  # when the page was fetched
    rows: list[dict[str, Any]]  # family, effort, score (0-100), cost per task

    def credit(self) -> str:
        v = f" {self.version}" if self.version else ""
        return f"FrontierCode{v} by Cognition"


def _leaderboard(flight: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    for m in re.finditer(re.escape(_PAYLOAD), flight):
        try:
            obj, _ = decoder.raw_decode(flight, m.end())
        except ValueError:
            continue
        if isinstance(obj, dict) and "data" in obj and "efforts" in obj:
            return obj
    msg = "no leaderboard data found in the FrontierCode page"
    raise FrontierCodeError(msg)


def parse_board(html: str, day: date) -> Board:
    """Read every model x effort row of the full task set from the page."""
    flight = "".join(json.loads(c) for c in _CHUNK.findall(html))
    rows = []
    try:
        for model, efforts in _leaderboard(flight)["data"].items():
            for effort, subsets in efforts.items():
                main = subsets["main"]
                rows.append(
                    {
                        "family": model.removeprefix("Claude "),
                        "effort": effort,
                        SCORE: round(main["new_score"] * 100, 2),
                        COST: main["cost"],
                    }
                )
    except (KeyError, TypeError, AttributeError) as exc:
        msg = f"FrontierCode data has an unexpected shape: {exc!r}"
        raise FrontierCodeError(msg) from exc
    if not rows:
        msg = "FrontierCode leaderboard is empty"
        raise FrontierCodeError(msg)
    version = _VERSION.search(flight)
    return Board(version.group(1) if version else None, day, rows)


def _fetch(
    url: str, day: date, timeout_s: float, transport: httpx.BaseTransport | None
) -> Board:
    try:
        with httpx.Client(
            timeout=timeout_s, follow_redirects=True, transport=transport
        ) as client:
            resp = client.get(url).raise_for_status()
    except httpx.HTTPError as exc:
        msg = f"FrontierCode page unavailable: {type(exc).__name__}"
        raise FrontierCodeError(msg) from exc
    return parse_board(resp.text, day)


def load_board(  # noqa: PLR0913 - keyword-only options
    directory: Path,
    today: date,
    *,
    offline: bool,
    url: str = FRONTIERCODE_URL,
    timeout_s: float = 30,
    transport: httpx.BaseTransport | None = None,
) -> Board | None:
    """Today's board, fetched at most once per day; else the newest saved one.

    None only when nothing was ever saved and the page can't be read.
    """
    files = dated_files(directory, ".json")
    if not offline and today not in files:
        try:
            board = _fetch(url, today, timeout_s, transport)
        except FrontierCodeError as exc:
            log.warning("%s; using the newest saved snapshot", exc)
        else:
            text = json.dumps({"version": board.version, "rows": board.rows})
            write_text_atomic(directory / f"{today.isoformat()}.json", text)
            return board
    if not files:
        return None
    day = max(files)
    saved = json.loads(files[day].read_text())
    return Board(saved["version"], day, saved["rows"])


def add_scores(df: pl.DataFrame, board: Board | None) -> pl.DataFrame:
    """Left-join the board's score and cost; models it doesn't list stay null."""
    scores = pl.DataFrame(board.rows if board else [], schema=_SCHEMA)
    return df.join(
        scores.with_columns(pl.col("effort").cast(df.schema["effort"], strict=False)),
        on=["family", "effort"],
        how="left",
        maintain_order="left",
    )
