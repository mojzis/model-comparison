import marimo

__generated_with = "0.25.0"
app = marimo.App(width="full", app_title="AA intelligence vs cost")


@app.cell
def _():
    import logging
    import os
    from datetime import UTC, datetime

    import marimo as mo
    import polars as pl

    from aa_lib.config import load_config
    from aa_lib.fetch import load_or_fetch
    from aa_lib.figures import ladder_figure, main_figure
    from aa_lib.frontiercode import add_scores, load_board
    from aa_lib.page import (
        byline_html,
        changes_link_html,
        changes_page,
        chart_page,
        write_page,
    )
    from aa_lib.tidy import (
        allowlist_warnings,
        change_lines,
        check_schema,
        diff_snapshots,
        load_previous,
        normalize,
        select_current,
        write_tidy,
    )

    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    return (
        UTC,
        add_scores,
        allowlist_warnings,
        byline_html,
        change_lines,
        changes_link_html,
        changes_page,
        chart_page,
        check_schema,
        datetime,
        diff_snapshots,
        ladder_figure,
        load_board,
        load_config,
        load_or_fetch,
        load_previous,
        logging,
        main_figure,
        mo,
        normalize,
        os,
        pl,
        select_current,
        write_page,
        write_tidy,
    )


@app.cell
def _(load_config, mo):
    # 1. Config: vendors, family allowlist, colors, paths (config.toml).
    cfg = load_config(mo.notebook_dir() / "config.toml")
    return (cfg,)


@app.cell
def _(UTC, cfg, datetime, load_or_fetch, logging, os):
    # 2. Fetch: at most one API run per day; AA_OFFLINE=1 uses the newest raw file.
    snapshot = load_or_fetch(
        cfg.raw_dir,
        datetime.now(UTC).date(),
        url=cfg.api_url,
        api_key=os.environ.get("AA_API_KEY"),
        offline=os.environ.get("AA_OFFLINE") == "1",
        timeout_s=cfg.timeout_s,
    )
    logging.getLogger("aa_lib").info(
        "data for %s from %s", snapshot.day, snapshot.source
    )
    fetched = snapshot.day.isoformat()
    _v = snapshot.payload.get("intelligence_index_version")
    index_version = None if _v is None else str(_v)
    return fetched, index_version, snapshot


@app.cell
def _(UTC, cfg, datetime, load_board, os):
    # 2b. Coding scores: Cognition's FrontierCode board. Never fails the run; falls
    # back to the newest saved snapshot.
    board = load_board(
        cfg.frontiercode_dir,
        datetime.now(UTC).date(),
        offline=os.environ.get("AA_OFFLINE") == "1",
        timeout_s=cfg.timeout_s,
    )
    return (board,)


@app.cell
def _(board, fetched, index_version):
    # Where the data came from; every chart and page credits these.
    sources = {"fetched": fetched, "version": index_version, "board": board}
    return (sources,)


@app.cell
def _(normalize, snapshot):
    # 3-4. Normalize: one row per API entry, family/effort parsed from the name.
    all_rows = normalize(snapshot.payload, snapshot.day)
    return (all_rows,)


@app.cell
def _(add_scores, all_rows, board, cfg, select_current):
    # 5. Filter: configured vendors, allowlisted families, reasoning variants,
    # known efforts, Intelligence Index present. Then join the coding scores.
    tidy = add_scores(select_current(all_rows, cfg.vendors), board)
    return (tidy,)


@app.cell
def _(check_schema, tidy):
    # 7. Schema guard: raising here fails `marimo export` (exit 1), and every
    # downstream cell (charts, chart.html) is skipped.
    check_schema(tidy)
    guarded = tidy
    return (guarded,)


@app.cell
def _(cfg, diff_snapshots, guarded, load_previous, snapshot, write_tidy):
    # 6. Persist today's tidy snapshot and diff against the previous one.
    write_tidy(guarded, cfg.tidy_dir, snapshot.day)
    _prev = load_previous(cfg.tidy_dir, snapshot.day)
    prev_label = _prev[0].isoformat() if _prev else "the previous snapshot (none yet)"
    changes = diff_snapshots(_prev[1] if _prev else None, guarded)
    return changes, prev_label


@app.cell
def _(all_rows, allowlist_warnings, cfg, mo):
    _warnings = allowlist_warnings(all_rows, cfg.vendors)
    mo.callout(
        mo.md("**Allowlist check:**\n\n" + "\n".join(f"- {w}" for w in _warnings)),
        kind="warn",
    ) if _warnings else None


@app.cell
def _(
    byline_html, cfg, change_lines, changes, changes_link_html, mo, prev_label, sources
):
    # 8. Header. The change list itself lives on changes.html (next cell).
    lines = change_lines(changes)
    mo.Html(
        f"<h1>{cfg.title}</h1>"
        f"<p>{byline_html(**sources)}</p>"
        f"{changes_link_html(lines, prev_label)}"
    )
    return (lines,)


@app.cell
def _(cfg, changes_page, lines, prev_label, sources, write_page):
    # 8b. Change list page (out/changes.html), written atomically.
    _ = write_page(
        cfg.changes_html,
        changes_page(
            cfg.title,
            **sources,
            change_lines=lines,
            prev_label=prev_label,
        ),
    )


@app.cell
def _(cfg, guarded, main_figure, sources):
    # 9. Main chart.
    main_fig = main_figure(guarded, cfg, **sources)
    main_fig
    return (main_fig,)


@app.cell
def _(cfg, guarded, ladder_figure, sources):
    # 10. Ladder chart.
    ladder_fig = ladder_figure(guarded, cfg, **sources)
    ladder_fig
    return (ladder_fig,)


@app.cell
def _(guarded, mo, pl):
    # 11. Data table (today's tidy frame).
    mo.ui.table(
        guarded.sort("vendor", "family", "effort").with_columns(
            pl.col("effort").cast(pl.String)
        ),
        selection=None,
        page_size=50,
    )


@app.cell
def _(
    cfg, chart_page, ladder_fig, lines, main_fig, mo, prev_label, sources, write_page
):
    # 12. Lightweight shareable page (out/chart.html), written atomically.
    _path = write_page(
        cfg.chart_html,
        chart_page(
            cfg.title,
            [("Intelligence vs cost", main_fig), ("Effort ladder", ladder_fig)],
            **sources,
            change_lines=lines,
            prev_label=prev_label,
        ),
    )
    mo.md(f"Lightweight page written to `{_path.name}`.")


if __name__ == "__main__":
    app.run()
