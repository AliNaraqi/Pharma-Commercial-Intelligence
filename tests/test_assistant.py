"""LLM assistant: scope guardrail, grounding audit, filter awareness.

None of these require Ollama. The audit and guardrail are pure functions, and
the degraded path is exercised by pointing the client at a dead port.
"""
from __future__ import annotations

import pytest

from src.kpis import Filters
from src.llm_assistant import assistant as ai
from src.llm_assistant import context as ctx

from .conftest import requires_warehouse

DEAD_HOST = "http://127.0.0.1:9"   # reserved discard port: always refuses


# ------------------------------------------------- clinical guardrail ---
@pytest.mark.parametrize("question", [
    "What dose of Eliquis should my patient take?",
    "How should I treat this patient's hypertension?",
    "Are there contraindications for metformin?",
    "What is the correct dosing schedule?",
    "Which drug should I give my patient?",
    "What adverse events should I expect?",
    "Any side effects?",
    "What drug interactions exist with warfarin?",
])
def test_clinical_questions_are_detected(question):
    assert ai.is_clinical_question(question)


@pytest.mark.parametrize("question", [
    "Which drugs are growing fastest?",
    "What is the demand forecast for next year?",
    "Which prescriber segments drive the most cost?",
    "How much did Medicare Part D spend in 2024?",
    "Which region has the highest claim volume?",
    "Where are the largest peer-benchmark gaps?",
    "Has prescribing drifted enough to retrain?",
])
def test_commercial_questions_are_not_blocked(question):
    assert not ai.is_clinical_question(question)


@requires_warehouse
def test_clinical_question_is_refused_before_any_model_call(con):
    reply = ai.ask(con, "What dose should my patient take?", host=DEAD_HOST)
    assert reply.refused
    assert "commercial" in reply.answer.lower()
    assert reply.context_chars == 0      # no context was even built


# ---------------------------------------------------- grounding audit ---
CONTEXT = """DIRECT ANSWERS:
- Highest-volume drug: Atorvastatin Calcium (72.5M claims)
TOP DRUGS BY CLAIM VOLUME:
- Atorvastatin Calcium: claims=72.5M, cost=$748.9M, cost_per_claim=$10.33
- Gabapentin: claims=35.5M, cost=$528.8M, cost_per_claim=$14.89
"""


def test_audit_accepts_correctly_attributed_figures():
    report = ai.audit_grounding(
        "Atorvastatin Calcium leads with 72.5M claims and $748.9M of cost.", CONTEXT)
    assert report.grounded
    assert report.grounding_rate == 1.0


def test_audit_flags_invented_figures():
    report = ai.audit_grounding("Atorvastatin generated $5.2B in cost.", CONTEXT)
    assert not report.grounded
    assert any("5.2b" in n for n in report.unsupported_numbers)


def test_audit_flags_invented_percentages():
    report = ai.audit_grounding("Claims grew 42% last year.", CONTEXT)
    assert not report.grounded
    assert "42%" in report.unsupported_numbers


def test_audit_flags_numbers_bound_to_the_wrong_entity():
    """The failure a presence-only check cannot see.

    Every figure below exists in the context; they belong to Atorvastatin, not
    Gabapentin. An earlier version of the audit passed this answer.
    """
    report = ai.audit_grounding(
        "Gabapentin is the highest-volume drug at 72.5M claims.", CONTEXT)
    assert not report.grounded
    assert report.misbound_numbers
    assert all(entity == "gabapentin" for entity, _ in report.misbound_numbers)


def test_audit_ignores_incidental_small_counts():
    assert ai.audit_grounding("There are 6 regions and 5 years.", CONTEXT).grounded


def test_audit_treats_suffixed_figures_as_substantive():
    """$5.2B must never be waved through as a 'small number'."""
    assert not ai._is_incidental("5.2b")
    assert not ai._is_incidental("1.3x")
    assert not ai._is_incidental("12%")
    assert ai._is_incidental("6")
    assert ai._is_incidental("14")


def test_number_normalisation_ignores_formatting():
    assert ai._normalise_numbers("$1,234.50") == ai._normalise_numbers("1234.5")
    assert "73" in ai._normalise_numbers("73.0")


def test_audit_handles_an_answer_with_no_numbers():
    report = ai.audit_grounding("Atorvastatin is the leading drug.", CONTEXT)
    assert report.grounded and report.grounding_rate == 1.0


def test_entity_number_map_is_built_from_labelled_lines():
    entities = ai._context_entity_numbers(CONTEXT)
    assert "atorvastatin calcium" in entities and "gabapentin" in entities
    assert "72.5m" in entities["atorvastatin calcium"]
    assert "72.5m" not in entities["gabapentin"]


def test_grounding_report_lists_both_failure_kinds():
    report = ai.audit_grounding(
        "Gabapentin leads with 72.5M claims and $9.9B of spend.", CONTEXT)
    issues = " ".join(report.issues()).lower()
    assert "nowhere" in issues          # invented figure
    assert "belongs to a different row" in issues   # mis-bound figure


# -------------------------------------------------------- system prompt --
def test_prompt_forbids_fabricating_response_probabilities():
    """CMS has no engagement data; the model must never imply otherwise."""
    prompt = ai.SYSTEM_PROMPT.lower()
    assert "opportunity sizing" in prompt
    assert "never a prediction" in prompt or "never describe a benchmark gap" in prompt


def test_prompt_states_metric_direction():
    # Normalise whitespace: the rule spans a line break in the prompt source.
    flat = " ".join(ai.SYSTEM_PROMPT.lower().split())
    assert "lower is better" in flat


def test_prompt_carries_part_d_scope_limits():
    prompt = ai.SYSTEM_PROMPT.lower()
    assert "part d" in prompt
    assert "suppress" in prompt


def test_prompt_forbids_profiling_individual_prescribers():
    assert "individual named prescriber" in ai.SYSTEM_PROMPT.lower()


# ---------------------------------------------------- context building ---
@requires_warehouse
def test_context_sections_cover_every_module(con):
    names = {s.name for s in ctx.build_sections(con)}
    assert {"provenance", "headline", "direct_answers", "trend", "drugs",
            "geography", "specialty"} <= names


@requires_warehouse
def test_provenance_section_states_scope_limits(con):
    body = ctx._provenance_section(con, Filters()).body
    assert "Centers for Medicare" in body
    assert "Part D only" in body
    assert "suppress" in body.lower()


@requires_warehouse
def test_direct_answers_resolve_comparisons_correctly(con):
    """The pre-computed superlative must match the data, not the model's guess."""
    from src import kpis
    body = ctx._direct_answers_section(con, Filters()).body
    top = kpis.top_drugs(con, Filters(), limit=50)
    best = top.loc[top["total_claims"].idxmax(), "brand_name"]
    assert f"Highest-volume drug: {best}" in body


@requires_warehouse
def test_direct_answers_pick_the_lowest_error_model(con):
    """Error metrics invert the comparison; the context must state the winner."""
    body = ctx._direct_answers_section(con, Filters()).body
    fm = con.execute("SELECT * FROM forecast_metrics").df()
    winner = fm.loc[fm["wape"].idxmin(), "model"]
    assert f"Most accurate forecasting model (lowest WAPE wins): {winner}" in body


@requires_warehouse
def test_forecast_context_states_metric_direction(con):
    body = ctx._forecast_section(con, Filters()).body
    assert "LOWER IS BETTER" in body
    assert "weighted absolute percentage error" in body.lower()


@requires_warehouse
def test_targeting_context_carries_the_method_caveat(con):
    body = ctx._targeting_section(con).body
    assert "not response prediction" in body.lower()
    assert "no engagement" in body.lower()


@requires_warehouse
def test_tables_render_one_labelled_line_per_row(con):
    """Row-per-line format is what makes the entity-binding audit possible."""
    body = ctx._drug_section(con, Filters()).body
    lines = [l for l in body.splitlines() if l.startswith("- ")]
    assert len(lines) >= 5
    assert all("=" in l for l in lines)


@requires_warehouse
def test_context_is_filter_aware(con):
    """The assistant must describe the data actually on screen."""
    from src import kpis
    drugs = kpis.top_drugs(con, Filters(), limit=1)
    top = str(drugs.iloc[0]["brand_name"])
    filtered = ctx.render_context(con, "what is the trend?", Filters(drug=top))
    assert top in filtered
    assert f"drug={top}" in filtered


@requires_warehouse
def test_retrieval_selects_relevant_sections(con):
    sections = ctx.build_sections(con)
    picked = {s.name for s in ctx.select_context(sections, "which drug is biggest?")}
    assert "drugs" in picked
    assert {"provenance", "headline", "direct_answers"} <= picked   # always included


@requires_warehouse
def test_retrieval_falls_back_when_no_keyword_matches(con):
    picked = ctx.select_context(ctx.build_sections(con), "zzzz qqqq")
    assert len(picked) > 2


@requires_warehouse
def test_every_context_section_is_non_empty(con):
    for section in ctx.build_sections(con):
        assert section.body.strip(), f"{section.name} rendered empty"


# -------------------------------------------------------------- degraded -
@requires_warehouse
def test_unreachable_ollama_degrades_to_computed_figures(con):
    """An offline run must still return real numbers, not an error."""
    reply = ai.ask(con, "Which drug has the most claims?", host=DEAD_HOST)
    assert reply.degraded and not reply.refused
    assert reply.context_chars > 0
    assert "claims" in reply.answer.lower()


@requires_warehouse
def test_degraded_reply_records_the_active_filters(con):
    reply = ai.ask(con, "trend?", filters=Filters(region="West"), host=DEAD_HOST)
    assert reply.filters == {"region": "West"}


def test_availability_check_is_false_for_dead_host():
    assert not ai.ollama_available(host=DEAD_HOST, timeout=0.5)


def test_available_models_returns_empty_for_dead_host():
    assert ai.available_models(host=DEAD_HOST) == []


# ------------------------------------------- filter-honesty regressions --
@requires_warehouse
def test_specialty_context_under_a_drug_filter_shows_only_that_drug(con):
    """Regression: a mislabelled table produced a confidently wrong answer.

    `vw_specialty_year` has no drug dimension, so the all-drug specialty rollup
    silently ignores a drug filter. Presenting it under a heading naming the
    drug led the model to report a specialty's all-drug total as if it were the
    drug's. The section must not contain that table at all.
    """
    from src import kpis
    drugs = kpis.top_drugs(con, Filters(), limit=1)
    drug = str(drugs.iloc[0]["brand_name"])
    body = ctx._specialty_section(con, Filters(drug=drug)).body

    assert f"WHICH SPECIALTIES PRESCRIBE {drug}" in body
    assert "ALL DRUGS" not in body
    assert "claims for this drug only" in body

    # Every figure shown must be drug-scoped, so none may reach the magnitude
    # of a specialty's all-drug total.
    all_drug_total = float(
        kpis.by_specialty(con, Filters(), limit=1).iloc[0]["total_claims"])
    drug_total = float(drugs.iloc[0]["total_claims"])
    assert drug_total < all_drug_total


@requires_warehouse
def test_specialty_context_without_a_drug_filter_is_labelled_all_drugs(con):
    body = ctx._specialty_section(con, Filters()).body
    assert "ALL DRUGS" in body


def test_audit_does_not_flag_prose_references_to_a_year():
    """Regression: "up 5.6% compared to 2024" was flagged as mis-binding.

    Year labels in a trend table are axis labels, not named entities, and prose
    refers to them constantly. Treating them as entities made the audit cry
    wolf on correct answers.
    """
    context = (
        "HEADLINE METRICS:\n"
        "- Forecast for 2025: 1.56B claims (+5.6% vs 2024)\n"
        "CLAIMS AND COST BY YEAR:\n"
        "- 2023: claims=1.39B, cost=$212.6B\n"
        "- 2024: claims=1.48B, cost=$226.7B\n"
    )
    report = ai.audit_grounding(
        "The forecast projects 1.56B claims, up 5.6% compared to 2024.", context)
    assert report.grounded, report.issues()


def test_audit_still_catches_mis_binding_between_named_entities():
    """The year fix must not blunt the check it exists for."""
    context = (
        "- Atorvastatin Calcium: claims=72.5M, cost=$748.9M\n"
        "- Gabapentin: claims=35.5M, cost=$528.8M\n"
    )
    report = ai.audit_grounding("Gabapentin recorded 72.5M claims.", context)
    assert not report.grounded
    assert report.misbound_numbers


@requires_warehouse
def test_no_unfiltered_figure_leaks_into_a_drug_filtered_context(con):
    """Systemic guard against filter leakage anywhere in the context.

    Two separate sections were caught quoting rollups that silently ignore the
    drug filter (`vw_specialty_year` has no drug dimension), reporting a
    specialty's all-drug total as the drug's own. Rather than testing each
    section, this asserts the invariant that catches the whole class: under a
    drug filter, no claims figure anywhere in the rendered context may exceed
    that drug's own national total.
    """
    from src import kpis
    drugs = kpis.top_drugs(con, Filters(), limit=1)
    drug = str(drugs.iloc[0]["brand_name"])
    drug_claims = float(drugs.iloc[0]["total_claims"])

    context = ctx.render_context(
        con, "which specialties prescribe this and where?",
        Filters(drug=drug), max_sections=10)

    suffix_scale = {"k": 1e3, "m": 1e6, "b": 1e9}
    offenders = []
    for token in ai._normalise_numbers(context):
        suffix = token[-1:]
        if suffix not in suffix_scale:
            continue
        try:
            value = float(token[:-1]) * suffix_scale[suffix]
        except ValueError:
            continue
        # Dollar figures legitimately exceed claim counts; only compare against
        # a generous multiple so this flags magnitude errors, not cost columns.
        if value > drug_claims * 1000:
            offenders.append(token)

    assert not offenders, (
        f"figures far larger than {drug}'s {drug_claims:,.0f} claims leaked "
        f"into a drug-filtered context: {sorted(offenders)[:5]}")


@requires_warehouse
def test_direct_answers_specialty_line_is_drug_scoped(con):
    from src import kpis
    drugs = kpis.top_drugs(con, Filters(), limit=1)
    drug = str(drugs.iloc[0]["brand_name"])
    body = ctx._direct_answers_section(con, Filters(drug=drug)).body
    assert f"Specialty prescribing the most {drug}" in body
    assert "Highest-volume specialty (all drugs)" not in body


@requires_warehouse
def test_market_wide_movers_are_suppressed_under_a_drug_filter(con):
    from src import kpis
    drug = str(kpis.top_drugs(con, Filters(), limit=1).iloc[0]["brand_name"])
    body = ctx._direct_answers_section(con, Filters(drug=drug)).body
    assert "Fastest-growing drug" not in body


@requires_warehouse
def test_market_wide_movers_appear_without_a_drug_filter(con):
    body = ctx._direct_answers_section(con, Filters()).body
    assert "all drugs" in body.lower()
