"""Data-quality framework for real-world CMS claims.

Validating published government data differs from validating data you generated
yourself. Real files legitimately contain nulls, suppressed cells, unmapped
geographies, and year-to-year schema drift. A check that demands perfection
would fail on every run and teach the team to ignore it.

So checks come in two severities:
  error    - the data cannot be trusted for analysis (duplicate keys, a year
             that failed to load, negative claim counts)
  warning  - a real-world imperfection to quantify and carry forward
             (suppression rate, unmapped states, missing specialties)

Thresholds, not absolutes: `check_null_rate` passes when nulls stay under a
tolerance, and records the actual rate either way.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd


@dataclass
class CheckResult:
    table: str
    check: str
    passed: bool
    detail: str = ""
    severity: str = "error"
    metric: float | None = None

    def __str__(self) -> str:  # pragma: no cover - formatting only
        mark = "PASS" if self.passed else ("WARN" if self.severity == "warning" else "FAIL")
        return f"[{mark}] {self.table}.{self.check} {self.detail}".rstrip()


@dataclass
class ValidationReport:
    results: list[CheckResult] = field(default_factory=list)

    def add(self, result: CheckResult) -> None:
        self.results.append(result)

    @property
    def errors(self) -> list[CheckResult]:
        return [r for r in self.results if not r.passed and r.severity == "error"]

    @property
    def warnings(self) -> list[CheckResult]:
        return [r for r in self.results if not r.passed and r.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"table": r.table, "check": r.check,
             "status": "pass" if r.passed else r.severity,
             "detail": r.detail, "metric": r.metric}
            for r in self.results
        ])

    def summary(self) -> str:
        total = len(self.results)
        passed = total - len(self.errors) - len(self.warnings)
        return (f"{passed}/{total} checks passed, {len(self.warnings)} warning(s), "
                f"{len(self.errors)} error(s)")


# --------------------------------------------------------------- checks ----
def check_not_empty(con, table: str) -> CheckResult:
    n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    return CheckResult(table, "not_empty", n > 0, f"{n:,} rows", metric=float(n))


def check_columns_present(con, table: str, required: Iterable[str]) -> CheckResult:
    cols = {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}
    missing = [c for c in required if c not in cols]
    return CheckResult(table, "schema", not missing,
                       "" if not missing else f"missing: {missing}")


def check_unique_key(con, table: str, keys: list[str]) -> CheckResult:
    key_sql = ", ".join(keys)
    dupes = con.execute(
        f"SELECT COUNT(*) FROM (SELECT {key_sql} FROM {table} "
        f"GROUP BY {key_sql} HAVING COUNT(*) > 1)"
    ).fetchone()[0]
    return CheckResult(table, f"unique({key_sql})", dupes == 0,
                       "unique" if dupes == 0 else f"{dupes:,} duplicated keys",
                       metric=float(dupes))


def check_non_negative(con, table: str, columns: list[str]) -> CheckResult:
    conds = " OR ".join(f"{c} < 0" for c in columns)
    bad = con.execute(f"SELECT COUNT(*) FROM {table} WHERE {conds}").fetchone()[0]
    return CheckResult(table, "non_negative", bad == 0,
                       "" if bad == 0 else f"{bad:,} negative values",
                       metric=float(bad))


def check_null_rate(con, table: str, column: str, tolerance: float,
                    severity: str = "warning") -> CheckResult:
    """Pass when the null rate sits under tolerance; always record the rate."""
    total, nulls = con.execute(
        f"SELECT COUNT(*), COUNT(*) FILTER (WHERE {column} IS NULL) FROM {table}"
    ).fetchone()
    rate = (nulls / total) if total else 0.0
    return CheckResult(
        table, f"null_rate({column})", rate <= tolerance,
        f"{rate:.2%} null ({nulls:,}/{total:,}), tolerance {tolerance:.0%}",
        severity=severity, metric=rate,
    )


def check_year_coverage(con, table: str, expected_years: list[int]) -> CheckResult:
    present = {r[0] for r in con.execute(f"SELECT DISTINCT year FROM {table}").fetchall()}
    missing = sorted(set(expected_years) - present)
    return CheckResult(
        table, "year_coverage", not missing,
        f"{len(present)} years {min(present) if present else '-'}-"
        f"{max(present) if present else '-'}"
        + (f", missing {missing}" if missing else ""),
        metric=float(len(present)),
    )


def check_value_range(con, table: str, column: str, low: float, high: float,
                      severity: str = "warning") -> CheckResult:
    """Catch implausible magnitudes that signal a unit or parsing error."""
    bad = con.execute(
        f"SELECT COUNT(*) FROM {table} WHERE {column} IS NOT NULL "
        f"AND ({column} < {low} OR {column} > {high})"
    ).fetchone()[0]
    return CheckResult(table, f"range({column})", bad == 0,
                       "" if bad == 0 else f"{bad:,} outside [{low:,g}, {high:,g}]",
                       severity=severity, metric=float(bad))


def check_referential(con, child: str, parent: str, column: str,
                      severity: str = "warning") -> CheckResult:
    orphans = con.execute(
        f"SELECT COUNT(DISTINCT c.{column}) FROM {child} c "
        f"LEFT JOIN {parent} p ON c.{column} = p.{column} "
        f"WHERE p.{column} IS NULL AND c.{column} IS NOT NULL"
    ).fetchone()[0]
    return CheckResult(child, f"fk({column})->{parent}", orphans == 0,
                       "" if orphans == 0 else f"{orphans:,} unmatched values",
                       severity=severity, metric=float(orphans))


def check_monotonic_scale(con, table: str, severity: str = "warning") -> CheckResult:
    """National claim volume should not swing wildly year to year.

    A year that loaded partially shows up here as a sudden collapse, which no
    per-row check would catch.
    """
    df = con.execute(
        f"SELECT year, SUM(total_claims) AS claims FROM {table} GROUP BY 1 ORDER BY 1"
    ).df()
    if len(df) < 2:
        return CheckResult(table, "yearly_scale", True, "single year", severity=severity)
    df["ratio"] = df["claims"] / df["claims"].shift(1)
    swings = df[(df["ratio"] < 0.7) | (df["ratio"] > 1.4)].dropna(subset=["ratio"])
    detail = ", ".join(f"{int(r.year)}:{r.ratio:.2f}x" for r in swings.itertuples())
    return CheckResult(table, "yearly_scale", swings.empty,
                       "stable year over year" if swings.empty
                       else f"abrupt change {detail}",
                       severity=severity, metric=float(len(swings)))


def check_suppression_rate(con, table: str, severity: str = "warning") -> CheckResult:
    """Quantify CMS small-cell suppression rather than ignoring it."""
    total, suppressed = con.execute(
        f"SELECT SUM(distinct_drugs), SUM(suppressed_rows) FROM {table}"
    ).fetchone()
    rate = (suppressed / total) if total else 0.0
    return CheckResult(
        table, "suppression_rate", rate < 0.60,
        f"{rate:.1%} of provider-drug rows have suppressed beneficiary counts "
        f"(CMS suppresses 1-10)",
        severity=severity, metric=rate,
    )
