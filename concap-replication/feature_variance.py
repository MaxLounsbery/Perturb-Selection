#!/usr/bin/env python3
"""Rank netflow CSV features by how much they vary.

Given several CSVs that share the same feature set (e.g. argus output from
different ConCap scenarios), this reports:

  * numerical columns ranked by *between-file* coefficient of variation --
    the std of the per-file means divided by |mean of those means|.  A high
    value means the feature separates the files from each other.  The pooled
    CV (over all rows, ignoring which file they came from) is shown next to
    it for contrast.

  * categorical columns ranked least->most concentrated by the share of their
    most common value, plus a between-file total-variation distance so that
    columns which are constant *within* each file but different *across*
    files (SrcAddr, Inode, ...) are visible rather than looking "uniform".

Columns that are empty everywhere, constant everywhere, have a mean of ~0
(making CV meaningless), or look like per-row identifiers are bucketed
separately instead of polluting the rankings.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import polars as pl

__version__ = "1.0"

# A mean this close to zero makes std/mean meaningless, so we refuse to rank it.
NEAR_ZERO = 1e-12


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #


def collect_paths(inputs: list[str]) -> list[Path]:
    """Expand directories to their *.csv children, keep files as given."""
    paths: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.csv")))
        else:
            paths.append(p)
    seen, unique = set(), []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def load(paths: list[Path]) -> dict[str, pl.DataFrame]:
    """Read every CSV as all-strings, strip padding, and treat '' as null.

    Everything is read as String on purpose: across real argus files a single
    column (Sport, dTtl, SrcWin, ...) infers as Int64 in one file and String in
    another, so per-file inference cannot be trusted.  Types are decided once,
    globally, in classify().
    """
    frames: dict[str, pl.DataFrame] = {}
    for p in paths:
        df = pl.read_csv(p, infer_schema_length=0, has_header=True)
        stripped = pl.col(df.columns).str.strip_chars()
        df = df.with_columns(
            pl.when(stripped == "").then(None).otherwise(stripped).name.keep()
        )
        frames[p.name] = df
    return frames


def common_columns(frames: dict[str, pl.DataFrame]) -> tuple[list[str], dict[str, list[str]]]:
    """Intersect the column sets, preserving first-file order."""
    names = list(frames)
    shared = set(frames[names[0]].columns)
    for n in names[1:]:
        shared &= set(frames[n].columns)
    ordered = [c for c in frames[names[0]].columns if c in shared]
    extras = {
        n: [c for c in df.columns if c not in shared] for n, df in frames.items()
    }
    return ordered, {n: e for n, e in extras.items() if e}


# --------------------------------------------------------------------------- #
# type classification
# --------------------------------------------------------------------------- #


def classify(
    frames: dict[str, pl.DataFrame],
    columns: list[str],
    threshold: float,
    force_numeric: set[str],
    force_categorical: set[str],
) -> tuple[list[str], list[str], list[str], dict[str, float]]:
    """Split columns into (numeric, categorical, empty) using all files at once.

    A column is numeric when at least `threshold` of its non-null values parse
    as floats across the whole corpus.  Also returns the observed parse rate so
    near-miss columns can be reported.
    """
    numeric, categorical, empty = [], [], []
    parse_rates: dict[str, float] = {}

    for col in columns:
        non_null = 0
        parsed = 0
        for df in frames.values():
            s = df[col].drop_nulls()
            non_null += s.len()
            parsed += s.cast(pl.Float64, strict=False).drop_nulls().len()

        if non_null == 0:
            empty.append(col)
            continue

        rate = parsed / non_null
        parse_rates[col] = rate

        if col in force_categorical:
            categorical.append(col)
        elif col in force_numeric or rate >= threshold:
            numeric.append(col)
        else:
            categorical.append(col)

    return numeric, categorical, empty, parse_rates


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #


@dataclass
class NumericStat:
    column: str
    per_file_mean: dict[str, float] = field(default_factory=dict)
    per_file_n: dict[str, int] = field(default_factory=dict)
    between_mean: float = math.nan
    between_std: float = math.nan
    between_cv: float = math.nan
    pooled_mean: float = math.nan
    pooled_std: float = math.nan
    pooled_cv: float = math.nan
    pooled_min: float = math.nan
    pooled_max: float = math.nan
    prevalence: float = math.nan
    n_rows: int = 0
    n_distinct: int = 0
    # ranked | constant | signed | near-zero-mean | one-file
    bucket: str = "ranked"


def _f(value) -> float:
    """Coerce a polars aggregation result to a plain float (nan when null)."""
    return math.nan if value is None else float(value)


def _mean_std(values: list[float]) -> tuple[float, float]:
    """Sample mean and std (ddof=1); std is nan for fewer than 2 values."""
    n = len(values)
    if n == 0:
        return math.nan, math.nan
    mean = sum(values) / n
    if n < 2:
        return mean, math.nan
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(var)


def numeric_stats(
    frames: dict[str, pl.DataFrame], columns: list[str], pooled_weight: str
) -> list[NumericStat]:
    stats = []
    for col in columns:
        st = NumericStat(column=col)
        pooled_parts: list[pl.Series] = []
        # Per-file E[x] and E[x^2] let us build a file-weighted pooled variance
        # without materialising a reweighted copy of every row.
        second_moments: list[float] = []

        for name, df in frames.items():
            s = df[col].cast(pl.Float64, strict=False).drop_nulls()
            s = s.filter(s.is_finite())
            if s.len() == 0:
                continue
            st.per_file_mean[name] = _f(s.mean())
            st.per_file_n[name] = s.len()
            second_moments.append(_f((s**2).mean()))
            pooled_parts.append(s)

        if not pooled_parts:
            st.bucket = "constant"
            stats.append(st)
            continue

        pooled = pl.concat(pooled_parts)
        st.n_rows = pooled.len()
        st.n_distinct = pooled.n_unique()
        st.pooled_min = _f(pooled.min())
        st.pooled_max = _f(pooled.max())
        st.prevalence = _f((pooled != 0).sum()) / pooled.len() if pooled.len() else math.nan

        if pooled_weight == "file":
            means = list(st.per_file_mean.values())
            st.pooled_mean = sum(means) / len(means)
            e_x2 = sum(second_moments) / len(second_moments)
            var = max(e_x2 - st.pooled_mean**2, 0.0)
            # Bessel-style correction on the number of files.
            if len(means) > 1:
                var *= len(means) / (len(means) - 1)
                st.pooled_std = math.sqrt(var)
        else:
            st.pooled_mean = _f(pooled.mean())
            st.pooled_std = _f(pooled.std(ddof=1)) if pooled.len() > 1 else math.nan

        st.between_mean, st.between_std = _mean_std(list(st.per_file_mean.values()))

        if abs(st.pooled_mean) > NEAR_ZERO and not math.isnan(st.pooled_std):
            st.pooled_cv = st.pooled_std / abs(st.pooled_mean)
        if abs(st.between_mean) > NEAR_ZERO and not math.isnan(st.between_std):
            st.between_cv = st.between_std / abs(st.between_mean)

        if st.n_distinct <= 1:
            st.bucket = "constant"
        elif len(st.per_file_mean) < 2 and len(frames) > 1:
            # Only meaningful as a complaint when other files existed to compare to.
            st.bucket = "one-file"
        elif st.pooled_min < 0 < st.pooled_max:
            # CV only means anything on ratio-scale data.  When values straddle
            # zero the mean cancels toward 0 and std/|mean| explodes, ranking a
            # merely-symmetric column above genuinely file-discriminating ones.
            st.bucket = "signed"
        elif abs(st.pooled_mean if len(frames) < 2 else st.between_mean) <= NEAR_ZERO:
            # Bucket on the mean itself, not on the CV being nan: with a single
            # file the between-file std is legitimately nan while the column is
            # perfectly rankable by its pooled CV.
            st.bucket = "near-zero-mean"

        stats.append(st)
    return stats


@dataclass
class CategoricalStat:
    column: str
    top_value: str = ""
    top_share: float = math.nan
    n_distinct: int = 0
    n_rows: int = 0
    per_file_mode: dict[str, str] = field(default_factory=dict)
    n_distinct_modes: int = 0
    between_tvd: float = math.nan
    bucket: str = "ranked"  # ranked | identifier


def _distribution(s: pl.Series) -> dict[str, float]:
    total = s.len()
    counts = s.value_counts()
    vcol, ccol = counts.columns[0], counts.columns[1]
    return {row[vcol]: row[ccol] / total for row in counts.iter_rows(named=True)}


def _mean_pairwise_tvd(dists: list[dict[str, float]]) -> float:
    """Average total-variation distance between every pair of files.

    0.0 means all files show the same value distribution; 1.0 means no file
    shares any value with another.
    """
    if len(dists) < 2:
        return math.nan
    total, pairs = 0.0, 0
    for a, b in combinations(dists, 2):
        keys = set(a) | set(b)
        total += 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)
        pairs += 1
    return total / pairs


def categorical_stats(
    frames: dict[str, pl.DataFrame],
    columns: list[str],
    id_ratio: float,
    id_min_distinct: int,
) -> list[CategoricalStat]:
    stats = []
    for col in columns:
        st = CategoricalStat(column=col)
        parts, dists = [], []

        for name, df in frames.items():
            s = df[col].drop_nulls()
            if s.len() == 0:
                continue
            d = _distribution(s)
            dists.append(d)
            st.per_file_mode[name] = max(d.items(), key=lambda kv: (kv[1], kv[0]))[0]
            parts.append(s)

        if not parts:
            stats.append(st)
            continue

        pooled = pl.concat(parts)
        st.n_rows = pooled.len()
        st.n_distinct = pooled.n_unique()
        pooled_dist = _distribution(pooled)
        st.top_value, st.top_share = max(
            pooled_dist.items(), key=lambda kv: (kv[1], kv[0])
        )
        st.n_distinct_modes = len(set(st.per_file_mode.values()))
        st.between_tvd = _mean_pairwise_tvd(dists)

        if (
            id_ratio > 0
            and st.n_distinct >= id_min_distinct
            and st.n_distinct / st.n_rows >= id_ratio
        ):
            st.bucket = "identifier"

        stats.append(st)
    return stats


# --------------------------------------------------------------------------- #
# formatting
# --------------------------------------------------------------------------- #


def fmt_num(v: float, width: int = 0) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        s = "-"
    elif v == 0:
        s = "0"
    elif abs(v) >= 1e7 or abs(v) < 1e-4:
        s = f"{v:.3e}"
    else:
        s = f"{v:,.4f}".rstrip("0").rstrip(".")
    return s.rjust(width) if width else s


def fmt_pct(v: float, width: int = 0) -> str:
    s = "-" if v is None or math.isnan(v) else f"{v * 100:.1f}%"
    return s.rjust(width) if width else s


def truncate(s: str, n: int | None) -> str:
    """Clip to n characters; n of None means leave it whole."""
    s = str(s)
    if n is None or len(s) <= n:
        return s
    return s[: n - 1] + "…"


def render_table(rows: list[list[str]], headers: list[str], aligns: list[str]) -> str:
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))

    def line(cells: list[str]) -> str:
        out = []
        for cell, w, a in zip(cells, widths, aligns):
            out.append(cell.rjust(w) if a == "r" else cell.ljust(w))
        return "  ".join(out).rstrip()

    sep = ["-" * w for w in widths]
    return "\n".join([line(headers), line(sep), *(line(r) for r in rows)])


def bucket_line(label: str, items: list[str], limit: int | None = 12) -> str:
    """One 'label — N column(s): a, b, c' line; limit of None lists them all."""
    shown = ", ".join(items if limit is None else items[:limit])
    if limit is not None and len(items) > limit:
        shown += f", … (+{len(items) - limit} more)"
    return f"  {label} — {len(items)} column(s): {shown}"


def report(
    frames: dict[str, pl.DataFrame],
    nstats: list[NumericStat],
    cstats: list[CategoricalStat],
    empty: list[str],
    extras: dict[str, list[str]],
    parse_rates: dict[str, float],
    args: argparse.Namespace,
) -> str:
    out: list[str] = []
    total_rows = sum(df.height for df in frames.values())

    # --all turns off every abbreviation at once: table row caps, the bucket and
    # hint "(+N more)" tails, and the column/value width clipping.  None means
    # "no limit" everywhere below.
    full = args.all
    top = 0 if full else args.top
    bucket_limit = None if full else 12
    hint_limit = None if full else 10
    name_width = None if full else 18
    value_width = None if full else 22

    out.append(f"FILES ({len(frames)})")
    file_rows = [[name, f"{df.height:,}"] for name, df in frames.items()]
    file_rows.append(["TOTAL", f"{total_rows:,}"])
    out.append(render_table(file_rows, ["file", "rows"], ["l", "r"]))
    if extras:
        for name, cols in extras.items():
            listed = cols if full else cols[:8]
            tail = "" if full or len(cols) <= 8 else ", …"
            out.append(
                f"  ! {name} has {len(cols)} column(s) not shared by all files "
                f"(ignored): {', '.join(listed)}{tail}"
            )
    out.append("")

    # ---------------- numerical ---------------- #
    single = len(frames) < 2
    ranked = [s for s in nstats if s.bucket == "ranked"]
    # With one file there are no per-file means to compare, so pooled CV is the
    # only ranking available.
    ranked.sort(
        key=lambda s: (
            -1.0
            if math.isnan(s.pooled_cv if single else s.between_cv)
            else (s.pooled_cv if single else s.between_cv)
        ),
        reverse=True,
    )
    shown = ranked[:top] if top else ranked

    basis = "pooled" if single else "between-file"
    out.append(
        f"NUMERICAL — {len(ranked)} ranked column(s), highest {basis} "
        f"variation first"
    )
    if single:
        out.append("  only one file given, so between-file CV is undefined")
    out.append(
        "  between-CV = std(per-file means) / |mean(per-file means)|; "
        f"pooled-CV = std/mean over all rows ({args.pooled_weight}-weighted)"
    )
    out.append(
        "  std-means = std of per-file means (btwn-CV numerator); "
        "prev = share of rows with a nonzero value (a low prev with high btwn-CV "
        "means the CV is inflated by a few rare flows)"
    )
    rows = []
    for i, s in enumerate(shown, 1):
        rows.append(
            [
                str(i),
                truncate(s.column, name_width),
                fmt_pct(s.between_cv),
                fmt_num(s.between_std),
                fmt_pct(s.prevalence),
                fmt_pct(s.pooled_cv),
                fmt_num(s.pooled_mean),
                fmt_num(s.pooled_std),
                fmt_num(s.pooled_min),
                fmt_num(s.pooled_max),
                f"{len(s.per_file_mean)}/{len(frames)}",
            ]
        )
    out.append(
        render_table(
            rows,
            ["#", "column", "btwn-CV", "std-means", "prev", "pooled-CV",
             "mean", "std", "min", "max", "files"],
            ["r", "l", "r", "r", "r", "r", "r", "r", "r", "r", "r"],
        )
    )
    if top and len(ranked) > top:
        out.append(f"  (+{len(ranked) - top} more, use --all or --top 0 for all)")

    if args.per_file:
        out.append("")
        out.append("  per-file means:")
        for s in shown:
            vals = ", ".join(
                f"{n}={fmt_num(v)}" for n, v in s.per_file_mean.items()
            )
            out.append(f"    {s.column}: {vals}")

    for bucket, label in (
        (
            "signed",
            "values straddle zero, CV not meaningful (see --json for std/range)",
        ),
        ("near-zero-mean", "mean ≈ 0, CV undefined"),
        ("constant", "constant across every file"),
        ("one-file", "data in only one file, no between-file CV"),
    ):
        items = [s.column for s in nstats if s.bucket == bucket]
        if items:
            out.append("")
            out.append(bucket_line(label, items, bucket_limit))
    out.append("")

    # ---------------- categorical ---------------- #
    ranked_c = [s for s in cstats if s.bucket == "ranked" and s.n_rows]
    ranked_c.sort(key=lambda s: (s.top_share, s.column))
    shown_c = ranked_c[:top] if top else ranked_c

    out.append(
        f"CATEGORICAL — {len(ranked_c)} ranked column(s), least concentrated first"
    )
    out.append(
        "  share = pooled frequency of the most common value; "
        "btwn-TVD = mean pairwise total-variation distance between files "
        "(1.0 = files share no values)"
    )
    rows = []
    for i, s in enumerate(shown_c, 1):
        rows.append(
            [
                str(i),
                truncate(s.column, name_width),
                truncate(s.top_value, value_width),
                fmt_pct(s.top_share),
                f"{s.n_distinct:,}",
                f"{s.n_distinct_modes}/{len(s.per_file_mode)}",
                fmt_num(s.between_tvd),
            ]
        )
    out.append(
        render_table(
            rows,
            ["#", "column", "top value", "share", "distinct", "file-modes", "btwn-TVD"],
            ["r", "l", "l", "r", "r", "r", "r"],
        )
    )
    if top and len(ranked_c) > top:
        out.append(f"  (+{len(ranked_c) - top} more, use --all or --top 0 for all)")

    if args.per_file:
        out.append("")
        out.append("  per-file most common value:")
        for s in shown_c:
            vals = ", ".join(f"{n}={v!r}" for n, v in s.per_file_mode.items())
            out.append(f"    {s.column}: {vals}")

    ids = [s.column for s in cstats if s.bucket == "identifier"]
    if ids:
        out.append("")
        out.append(
            bucket_line(
                f"identifier-like (≥{args.id_ratio:.0%} distinct), excluded",
                ids,
                bucket_limit,
            )
        )
    if empty:
        out.append("")
        out.append(bucket_line("empty in every file", empty, bucket_limit))

    # near-miss numeric columns are usually the interesting type surprises
    mixed = sorted(
        (c, r)
        for c, r in parse_rates.items()
        if 0.5 <= r < args.numeric_threshold
    )
    if mixed:
        out.append("")
        listed = mixed if hint_limit is None else mixed[:hint_limit]
        tail = "" if hint_limit is None or len(mixed) <= hint_limit else ", …"
        out.append(
            "  mostly-numeric but treated as categorical (use --numeric to force): "
            + ", ".join(f"{c} ({r:.0%} parse)" for c, r in listed)
            + tail
        )
    low_card = [
        s.column for s in nstats if s.bucket == "ranked" and 1 < s.n_distinct <= 5
    ]
    if low_card:
        listed_lc = low_card if hint_limit is None else low_card[:hint_limit]
        tail = "" if hint_limit is None or len(low_card) <= hint_limit else ", …"
        out.append(
            "  numeric with ≤5 distinct values, may be categorical "
            "(use --categorical to force): " + ", ".join(listed_lc) + tail
        )

    return "\n".join(out)


def to_json(
    frames: dict[str, pl.DataFrame],
    nstats: list[NumericStat],
    cstats: list[CategoricalStat],
    empty: list[str],
) -> dict:
    return {
        "files": {name: df.height for name, df in frames.items()},
        "numerical": [
            {
                "column": s.column,
                "bucket": s.bucket,
                "between_cv": None if math.isnan(s.between_cv) else s.between_cv,
                "pooled_cv": None if math.isnan(s.pooled_cv) else s.pooled_cv,
                "between_mean": None if math.isnan(s.between_mean) else s.between_mean,
                "between_std": None if math.isnan(s.between_std) else s.between_std,
                "pooled_mean": None if math.isnan(s.pooled_mean) else s.pooled_mean,
                "pooled_std": None if math.isnan(s.pooled_std) else s.pooled_std,
                "pooled_min": None if math.isnan(s.pooled_min) else s.pooled_min,
                "pooled_max": None if math.isnan(s.pooled_max) else s.pooled_max,
                "prevalence": None if math.isnan(s.prevalence) else s.prevalence,
                "n_rows": s.n_rows,
                "n_distinct": s.n_distinct,
                "per_file_mean": s.per_file_mean,
                "per_file_n": s.per_file_n,
            }
            for s in sorted(
                nstats,
                key=lambda s: (-1 if math.isnan(s.between_cv) else s.between_cv),
                reverse=True,
            )
        ],
        "categorical": [
            {
                "column": s.column,
                "bucket": s.bucket,
                "top_value": s.top_value,
                "top_share": None if math.isnan(s.top_share) else s.top_share,
                "n_distinct": s.n_distinct,
                "n_rows": s.n_rows,
                "n_distinct_modes": s.n_distinct_modes,
                "between_tvd": None if math.isnan(s.between_tvd) else s.between_tvd,
                "per_file_mode": s.per_file_mode,
            }
            for s in sorted(cstats, key=lambda s: (s.top_share, s.column))
        ],
        "empty": empty,
    }


# --------------------------------------------------------------------------- #
# cli
# --------------------------------------------------------------------------- #


DESCRIPTION = """\
Rank netflow CSV features by how much they vary across a set of files.

Give it several CSVs sharing one feature set (e.g. argus output from different
ConCap scenarios).  Numerical columns are ranked by BETWEEN-FILE variation, so
the top of the list is the features that most distinguish your scenarios from
each other -- not merely the features that are noisy inside every file.
Categorical columns follow, least concentrated first.
"""

EPILOG = """\
metrics
  btwn-CV     std(per-file means) / |mean(per-file means)|.  The headline
              ranking.  High = the feature's typical value differs from file to
              file.  Needs at least 2 files.
  pooled-CV   std / mean over all rows at once, ignoring which file each row
              came from.  Shown for contrast: a column can be wild within every
              file (high pooled-CV) yet have the same mean in each (low
              btwn-CV), which means it does not separate your scenarios.
  share       fraction of rows holding a categorical column's most common
              value.  100%% = constant; low = spread over many values.
  btwn-TVD    mean pairwise total-variation distance between the files' value
              distributions.  0 = every file looks the same, 1 = no two files
              share a value.  This is what exposes a column like SrcAddr, which
              looks unremarkable by share yet is entirely file-specific.
  file-modes  distinct per-file most-common values / files with data.

buckets (reported, but kept out of the rankings)
  signed         values straddle zero, so the mean cancels toward 0 and CV
                 explodes; ranking it would be meaningless
  mean =~ 0      CV undefined
  constant       one distinct value across every file
  one-file       data in only a single file, so no between-file comparison
  identifier     categorical and nearly all-distinct (StartTime, sIpId, ...);
                 see --id-ratio
  empty          null or blank in every file

typing
  Every column is read as text and typed once across all files together, since
  a column can infer as Int64 in one file and String in another.  A column is
  numerical only if at least --numeric-threshold of its non-null values parse
  as numbers, so a port column containing 'dstunreach' becomes categorical.
  Blanks count as null, not as a category, and surrounding whitespace is
  stripped.  Override any guess with --numeric / --categorical; the report
  names the columns most likely to want it.

examples
  %(prog)s example/csvs/
      analyze every CSV in a directory

  %(prog)s a.csv b.csv c.csv --per-file
      explicit files, and show the per-file means behind each ranking

  %(prog)s example/csvs/ --top 0 --json out.json
      print every ranked column and save full detail, all buckets included

  %(prog)s example/csvs/ --categorical label,sTos --numeric Sport,Dport
      correct the automatic typing

  %(prog)s example/csvs/ --pooled-weight file --exclude StartTime,LastTime
      stop a 59-row file dominating pooled stats; drop timestamp columns
"""


class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Keep hand-wrapped description/epilog, and append real defaults."""

    def _get_help_string(self, action):
        text = action.help or ""
        # Skip flags and empty-string defaults, where "(default: False)" or
        # "(default: )" is just noise.
        if "%(default)" in text or action.default in (None, False, "", argparse.SUPPRESS):
            return text
        return f"{text} (default: %(default)s)"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=DESCRIPTION,
        epilog=EPILOG,
        formatter_class=lambda prog: HelpFormatter(prog, max_help_position=30),
    )
    p.add_argument(
        "inputs",
        nargs="+",
        metavar="CSV",
        help="CSV files, and/or directories whose *.csv children are read",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    out = p.add_argument_group("output")
    out.add_argument(
        "-a",
        "--all",
        action="store_true",
        help="hold nothing back: every ranked column, every column name in the "
        "bucket and hint lines, and no clipping of long names or values. "
        "Overrides --top",
    )
    out.add_argument(
        "--top",
        type=int,
        default=25,
        metavar="N",
        help="show at most N rows per section; 0 shows all (see also --all, "
        "which additionally expands the '(+N more)' lists)",
    )
    out.add_argument(
        "--per-file",
        action="store_true",
        help="under each table, list every shown column's per-file mean "
        "(numerical) or most common value (categorical)",
    )
    out.add_argument(
        "--json",
        metavar="PATH",
        help="also write the complete result as JSON: every column, every "
        "bucket, per-file means and modes, unaffected by --top",
    )

    stat = p.add_argument_group("statistics")
    stat.add_argument(
        "--pooled-weight",
        choices=("row", "file"),
        default="row",
        help="weight pooled stats per row, or equally per file so a 59-row "
        "file cannot drown out a 1-row one (does not affect btwn-CV, which "
        "is always per-file)",
    )

    typing = p.add_argument_group("column typing and selection")
    typing.add_argument(
        "--numeric-threshold",
        type=float,
        default=1.0,
        metavar="F",
        help="fraction of a column's non-null values that must parse as "
        "numbers for it to be treated as numerical, from 0.0 to 1.0",
    )
    typing.add_argument(
        "--numeric",
        default="",
        metavar="COLS",
        help="comma-separated columns to force as numerical, e.g. Sport,Dport",
    )
    typing.add_argument(
        "--categorical",
        default="",
        metavar="COLS",
        help="comma-separated columns to force as categorical, e.g. label,sTos",
    )
    typing.add_argument(
        "--exclude",
        default="",
        metavar="COLS",
        help="comma-separated columns to drop before any analysis",
    )
    typing.add_argument(
        "--id-ratio",
        type=float,
        default=0.9,
        metavar="F",
        help="categorical columns whose distinct/row ratio reaches this are "
        "bucketed as identifiers instead of ranked; 0 disables the rule",
    )
    typing.add_argument(
        "--id-min-distinct",
        type=int,
        default=20,
        metavar="N",
        help="minimum distinct values before --id-ratio can apply, so small "
        "files do not get their columns written off as identifiers",
    )

    args = p.parse_args(argv)

    if args.top < 0:
        p.error("--top must be 0 or greater")
    if not 0.0 <= args.numeric_threshold <= 1.0:
        p.error("--numeric-threshold must be between 0.0 and 1.0")
    if not 0.0 <= args.id_ratio <= 1.0:
        p.error("--id-ratio must be between 0.0 and 1.0")
    if args.id_min_distinct < 0:
        p.error("--id-min-distinct must be 0 or greater")
    overlap = split_cols(args.numeric) & split_cols(args.categorical)
    if overlap:
        p.error(
            "these columns are in both --numeric and --categorical: "
            + ", ".join(sorted(overlap))
        )

    return args


def split_cols(raw: str) -> set[str]:
    return {c.strip() for c in raw.split(",") if c.strip()}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    paths = collect_paths(args.inputs)
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print(f"error: not a file: {', '.join(missing)}", file=sys.stderr)
        return 1
    if not paths:
        print("error: no CSV files found", file=sys.stderr)
        return 1

    frames = load(paths)
    header_only = [n for n, df in frames.items() if df.height == 0]
    if header_only:
        print(
            f"note: skipping {len(header_only)} file(s) with no data rows: "
            f"{', '.join(header_only)}",
            file=sys.stderr,
        )
    frames = {n: df for n, df in frames.items() if df.height > 0}
    if not frames:
        print("error: every CSV is empty (header only)", file=sys.stderr)
        return 1

    columns, extras = common_columns(frames)
    excluded = split_cols(args.exclude)
    columns = [c for c in columns if c not in excluded]
    if not columns:
        print("error: no columns left to analyze", file=sys.stderr)
        return 1

    numeric, categorical, empty, parse_rates = classify(
        frames,
        columns,
        args.numeric_threshold,
        split_cols(args.numeric),
        split_cols(args.categorical),
    )

    nstats = numeric_stats(frames, numeric, args.pooled_weight)
    cstats = categorical_stats(frames, categorical, args.id_ratio, args.id_min_distinct)

    print(report(frames, nstats, cstats, empty, extras, parse_rates, args))

    if args.json:
        Path(args.json).write_text(
            json.dumps(to_json(frames, nstats, cstats, empty), indent=2)
        )
        print(f"\nwrote {args.json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
