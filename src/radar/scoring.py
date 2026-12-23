"""Explainable company scoring from stored signals.

The score is a pure function of the ``signals`` table and a versioned weight table, so any score
can be reproduced from stored data. Method (version ``v1``):

1. For each company and signal type, take the latest observation per ``source_ref`` (per
   repository, per query, per filing) and aggregate across references: ``sum`` for counters,
   ``max`` for ``sec_form_d`` (amendments restate cumulative amounts, so summing would double
   count).
2. Convert each metric to a mid-rank percentile within the cohort of tracked companies that have
   that metric: ``(average_rank - 0.5) / n * 100``. Ties share a percentile. A metric that fewer
   than ``MIN_COHORT`` (2) companies have cannot be ranked: it is reported but not scored, because
   a comparison with nobody carries no information (scoring it neutrally would drag every
   company with exclusive data toward the middle).
3. Composite = weighted mean of the percentiles over the signals that could be ranked.
   ``coverage`` is the share of total weight that was ranked, so thinly observed companies are
   visible. A company with nothing rankable has no score.

Percentiles are relative: interpret scores only across a meaningful cohort (at least a handful
of comparable companies).
"""

from collections.abc import Mapping

import polars as pl

from src.core.database import Database

SCORE_VERSION = "v1"
MIN_COHORT = 2

DEFAULT_WEIGHTS: Mapping[str, float] = {
    "github_stars_velocity": 0.30,
    "hf_downloads": 0.20,
    "sec_form_d": 0.15,
    "github_stars": 0.10,
    "arxiv_papers": 0.10,
    "arxiv_citations": 0.10,
    "hf_likes": 0.05,
}

_METRICS_SQL = """
WITH latest AS (
    SELECT *
    FROM signals
    QUALIFY row_number() OVER (
        PARTITION BY company_id, signal_type, source_ref
        ORDER BY observed_at DESC, id DESC
    ) = 1
)
SELECT
    c.id AS company_id,
    c.name AS company,
    l.signal_type AS signal_type,
    CASE WHEN l.signal_type = 'sec_form_d' THEN max(l.value) ELSE sum(l.value) END AS value,
    max(l.observed_at) AS observed_at,
    count(*) AS references
FROM latest AS l
JOIN companies AS c ON c.id = l.company_id
GROUP BY c.id, c.name, l.signal_type
ORDER BY c.id, l.signal_type
"""

_COMPONENT_SCHEMA = {
    "company_id": pl.Int64,
    "company": pl.String,
    "signal_type": pl.String,
    "value": pl.Float64,
    "percentile": pl.Float64,
    "cohort_size": pl.UInt32,
    "weight": pl.Float64,
    "contribution": pl.Float64,
}


def load_metrics(db: Database) -> pl.DataFrame:
    """One row per company and signal type: the aggregated latest value."""
    frame = db.query_df(_METRICS_SQL)
    if frame.is_empty():
        return pl.DataFrame(
            schema={
                "company_id": pl.Int64,
                "company": pl.String,
                "signal_type": pl.String,
                "value": pl.Float64,
                "observed_at": pl.Datetime,
                "references": pl.Int64,
            }
        )
    return frame.with_columns(pl.col("value").cast(pl.Float64))


def score_components(
    metrics: pl.DataFrame, weights: Mapping[str, float] = DEFAULT_WEIGHTS
) -> pl.DataFrame:
    """Per-signal percentiles and weighted contributions (the explanation of every score)."""
    if any(weight <= 0 for weight in weights.values()):
        raise ValueError("score weights must be positive")
    if metrics.is_empty():
        return pl.DataFrame(schema=_COMPONENT_SCHEMA)
    weight_frame = pl.DataFrame(
        {"signal_type": list(weights), "weight": [float(w) for w in weights.values()]}
    )
    return (
        metrics.join(weight_frame, on="signal_type", how="inner")
        .with_columns(
            pl.col("value").rank(method="average").over("signal_type").alias("rank"),
            pl.len().over("signal_type").alias("cohort_size"),
        )
        .with_columns(
            pl.when(pl.col("cohort_size") >= MIN_COHORT)
            .then((pl.col("rank") - 0.5) / pl.col("cohort_size") * 100.0)
            .otherwise(None)
            .alias("percentile")
        )
        .with_columns((pl.col("percentile") * pl.col("weight")).alias("contribution"))
        .select(list(_COMPONENT_SCHEMA))
        .sort(["company_id", "signal_type"])
    )


def score_companies(
    components: pl.DataFrame, weights: Mapping[str, float] = DEFAULT_WEIGHTS
) -> pl.DataFrame:
    """Composite score (0-100), coverage and signal counts per company, best first.

    ``score`` is null when none of the company's signals could be ranked.
    """
    schema = {
        "company_id": pl.Int64,
        "company": pl.String,
        "score": pl.Float64,
        "coverage": pl.Float64,
        "signals": pl.UInt32,
        "ranked": pl.UInt32,
        "min_cohort": pl.UInt32,
    }
    if components.is_empty():
        return pl.DataFrame(schema=schema)
    total_weight = float(sum(weights.values()))
    ranked_weight = pl.col("weight").filter(pl.col("percentile").is_not_null()).sum()
    return (
        components.group_by(["company_id", "company"])
        .agg(
            pl.when(ranked_weight > 0)
            .then(pl.col("contribution").sum() / ranked_weight)
            .otherwise(None)
            .alias("score"),
            (ranked_weight / total_weight).alias("coverage"),
            pl.len().alias("signals"),
            pl.col("percentile").is_not_null().sum().alias("ranked"),
            pl.col("cohort_size").min().alias("min_cohort"),
        )
        .sort(["score", "company"], descending=[True, False], nulls_last=True)
        .select(list(schema))
    )
