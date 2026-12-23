"""End-to-end pipeline for the Pharmaceutical Commercial Intelligence Platform.

Runs on real Medicare Part D prescribing claims published by CMS.

Phases
------
    1. Acquisition     resolve CMS catalog -> download -> Parquet -> rollups
    2. ETL             DuckDB views over Parquet + data-quality validation
    3. Forecasting     annual claim volumes, XGBoost panel vs naive baselines
    4. Segmentation    prescriber clustering on behaviour and specialty context
    5. Targeting       peer-benchmark opportunity sizing for a drug
    6. Adaptive        new-release detection, drift monitoring, retrain policy

Usage
-----
    python main.py                      # full run (ingests only missing years)
    python main.py --ingest-only        # just refresh the CMS data
    python main.py --skip-ingest        # models only, reuse local Parquet
    python main.py --years 2022 2023 2024
    python main.py --drug "Eliquis"     # target a specific drug
    python main.py --no-mlflow -v
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone

from src import config as cfg
from src import kpis
from src.adaptive import monitor
from src.data_acquisition import cms
from src.etl.pipeline import connect, run_etl
from src.forecasting.model import run_forecasting
from src.recommendations.targeting import run_targeting, evaluate as eval_targeting
from src.segmentation.cluster import run_segmentation

log = logging.getLogger("pharma_ci")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(message)s", datefmt="%H:%M:%S",
    )
    for noisy in ("mlflow", "urllib3", "alembic", "matplotlib", "requests"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _banner(step: str, n: int, total: int) -> None:
    log.info("")
    log.info("[%d/%d] %s", n, total, step)
    log.info("%s", "-" * 66)


def _fmt_num(x: float) -> str:
    a = abs(x)
    if a >= 1e9:
        return f"{x / 1e9:.2f}B"
    if a >= 1e6:
        return f"{x / 1e6:.1f}M"
    return f"{x:,.0f}"


def run_pipeline(args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    summary: dict = {
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "CMS Medicare Part D Prescribers - by Provider and Drug",
    }
    total = 6

    # ------------------------------------------------------- 1. acquisition
    if args.skip_ingest:
        log.info("[1/%d] Acquisition skipped (--skip-ingest)", total)
        summary["ingest"] = "skipped"
    else:
        _banner("Acquisition: CMS Medicare Part D", 1, total)
        years = args.years or sorted(cms.discover_years())[-cfg.INGEST_YEARS:]
        log.info("Target years: %s", years)
        cms.ingest(years=years, detail_years=cfg.DETAIL_YEARS_RETAINED)
        summary["ingest"] = {"years": years}

    available = cms.ingested_years()
    log.info("Ingested years on disk: %s", available)
    summary["years_available"] = available
    if args.ingest_only:
        summary["duration_s"] = round(time.perf_counter() - started, 1)
        return summary

    # ---------------------------------------------------------------- 2. ETL
    _banner("ETL: views over Parquet + data-quality validation", 2, total)
    report = run_etl(strict=True)
    log.info("Validation: %s", report.summary())
    for w in report.warnings:
        log.warning("  %s", w)
    summary["validation"] = report.summary()
    summary["validation_passed"] = report.ok

    con = connect()
    try:
        # ------------------------------------------------------ 3. forecasting
        if args.skip_forecast:
            log.info("[3/%d] Forecasting skipped (--skip-forecast)", total)
            summary["forecast"] = "skipped"
        else:
            _banner("Forecasting: annual claim volumes (XGBoost panel)", 3, total)
            fc = run_forecasting(con, track=args.track_mlflow)
            base_name, base_wape = fc.best_baseline
            log.info("Train years %s -> holdout %s", fc.train_years, fc.holdout_years)
            log.info("XGBoost  WAPE %.2f%%  MAE %s claims  sMAPE %.2f%%",
                     fc.metrics["xgboost"]["wape"] * 100,
                     _fmt_num(fc.metrics["xgboost"]["mae"]),
                     fc.metrics["xgboost"]["smape"] * 100)
            for name, m in fc.metrics.items():
                if name != "xgboost":
                    log.info("  baseline %-18s WAPE %.2f%%", name, m["wape"] * 100)
            log.info("Beats best baseline %s (%.2f%%): %s",
                     base_name, base_wape * 100, fc.beats_baseline)
            summary["forecast"] = {
                "wape": fc.metrics["xgboost"]["wape"],
                "best_baseline": base_name, "best_baseline_wape": base_wape,
                "beats_baseline": fc.beats_baseline,
                "train_years": fc.train_years, "holdout_years": fc.holdout_years,
            }

        # ----------------------------------------------------- 4. segmentation
        _banner("Segmentation: prescriber behaviour clustering", 4, total)
        seg = run_segmentation(con, track=args.track_mlflow)
        log.info("k=%d selected by silhouette (%.3f) over %s prescribers",
                 seg.k, seg.silhouette, f"{seg.n_providers:,}")
        for r in seg.profiles.itertuples(index=False):
            log.info("  %-34s %8s providers  %5.1f%% of claims  %5.1f%% of cost",
                     r.segment_name, f"{int(r.provider_count):,}",
                     r.claims_share * 100, r.cost_share * 100)
        summary["segmentation"] = {
            "k": seg.k, "silhouette": seg.silhouette, "providers": seg.n_providers}

        # --------------------------------------------------------- 5. targeting
        _banner("Targeting: peer-benchmark opportunity sizing", 5, total)
        tg = run_targeting(con, drug=args.drug)
        ev = eval_targeting(tg)
        log.info("Drug: %s (%d)", tg.drug, tg.year)
        log.info("%s prescribers ranked; %.0f%% of cohorts excluded as unbenchmarkable",
                 f"{int(ev['targets']):,}", ev["cohort_rejection_rate"] * 100)
        log.info("Opportunity: %s claims (%s) | top decile holds %.0f%% of it",
                 _fmt_num(ev["total_opportunity_claims"]),
                 f"${ev['total_opportunity_cost'] / 1e6:,.1f}M",
                 ev["opportunity_in_top_decile"] * 100)
        log.info("Composition: %.0f%% non-adopters, %.0f%% below benchmark",
                 ev["share_non_adopters"] * 100, ev["share_below_benchmark"] * 100)
        summary["targeting"] = {"drug": tg.drug, "year": tg.year,
                                **{k: float(v) for k, v in ev.items()}}

        # ---------------------------------------------------------- 6. adaptive
        _banner("Adaptive: release check, drift, retrain policy", 6, total)
        adaptive = monitor.run_monitoring(con, offline=args.offline)
        rel = adaptive["release"]
        log.info("CMS published %s; ingested through %s",
                 rel["latest_published"], rel["latest_ingested"])
        if rel["new_years"]:
            log.warning("  New CMS years available and not ingested: %s",
                        rel["new_years"])
        for d in adaptive["drift"]:
            level = log.warning if d["status"] != "stable" else log.info
            level("  drift %-18s PSI %.3f (%s), median %s",
                  d["feature"], d["psi"], d["status"],
                  f"{d['median_change']:+.1%}" if d["median_change"] == d["median_change"]
                  else "n/a")
        health = adaptive["model_health"]
        log.info("Model health: %s", health.get("status"))
        decision = adaptive["decision"]
        if decision["should_retrain"]:
            log.warning("RETRAIN INDICATED:")
            for reason in decision["reasons"]:
                log.warning("  - %s", reason)
        else:
            log.info("No retraining indicated.")
        summary["adaptive"] = adaptive

        # --------------------------------------------------------- KPI snapshot
        k = kpis.headline_kpis(con)
        summary["kpis"] = k.to_dict()
        log.info("")
        log.info("National snapshot (%d, Medicare Part D)", k.latest_year)
        log.info("  Claims              %s  (%+.1f%% YoY)",
                 _fmt_num(k.total_claims), k.claims_growth * 100)
        log.info("  Drug cost           $%.1fB  (%+.1f%% YoY)",
                 k.total_cost / 1e9, k.cost_growth * 100)
        log.info("  Prescribers         %s", f"{k.prescribers:,}")
        log.info("  Cost per claim      $%.2f", k.cost_per_claim)
        log.info("  Generic share       %.1f%%", k.generic_share * 100)
        if k.forecast_claims_next_year:
            log.info("  Forecast %d        %s claims (%+.1f%%)",
                     k.latest_year + 1, _fmt_num(k.forecast_claims_next_year),
                     k.forecast_growth * 100)
    finally:
        con.close()

    summary["duration_s"] = round(time.perf_counter() - started, 1)
    (cfg.ARTIFACT_DIR / "run_summary.json").write_text(
        json.dumps(summary, indent=2, default=str))

    log.info("")
    log.info("=" * 66)
    log.info("Pipeline complete in %.1fs", summary["duration_s"])
    log.info("Warehouse : %s", cfg.DUCKDB_PATH)
    log.info("Parquet   : %s", cfg.PARQUET_DIR)
    log.info("Dashboard : streamlit run dashboard/app.py")
    if args.track_mlflow:
        log.info("MLflow    : mlflow ui --backend-store-uri %s", cfg.MLFLOW_TRACKING_URI)
    log.info("=" * 66)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--years", type=int, nargs="+",
                   help=f"CMS years to ingest (default: latest {cfg.INGEST_YEARS})")
    p.add_argument("--drug", type=str, default=None,
                   help="brand name to size targeting opportunity for")
    p.add_argument("--ingest-only", action="store_true",
                   help="download and convert CMS data, then stop")
    p.add_argument("--skip-ingest", action="store_true",
                   help="reuse local Parquet; do not contact CMS")
    p.add_argument("--skip-forecast", action="store_true",
                   help="skip model training (fast run for dashboard iteration)")
    p.add_argument("--no-mlflow", dest="track_mlflow", action="store_false",
                   help="skip MLflow experiment tracking")
    p.add_argument("--offline", action="store_true",
                   help="do not check the CMS catalog for new releases")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _setup_logging(args.verbose)
    try:
        run_pipeline(args)
    except Exception:
        log.exception("Pipeline failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
