"""Local commercial-intelligence assistant over real CMS Part D claims.

Grounding contract
------------------
The model is given a context block of numbers the pipeline COMPUTED from CMS
data, and is instructed to use nothing else. Four mechanisms enforce that rather
than merely requesting it:

1. Retrieval - only the relevant computed sections enter the prompt.
2. Filter awareness - the figures are pre-filtered to the drug, specialty,
   region and year the user has selected, so the answer describes the data
   actually on screen.
3. Pre-resolved comparisons - every "best / largest / fastest" question is
   answered in SQL first, so the model paraphrases a stated conclusion instead
   of ranking rows itself.
4. A post-hoc numeric audit catching two distinct failures:
   - *unsupported* figures that appear nowhere in the context, and
   - *mis-bound* figures that exist in the context but are attached to the
     wrong entity.

The second check matters more than it sounds. In testing, the model named the
lowest-ROI item as the highest while every individual number in its answer was
technically "supported" - a presence-only check passed it.

Clinical questions are refused before any model call. If Ollama is unreachable,
the assistant degrades to returning the computed figures rather than erroring.

Everything runs locally. No API keys, no cloud calls, no data leaves the machine.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import requests

from src import config as cfg
from src.kpis import Filters
from src.llm_assistant import context as ctx

SYSTEM_PROMPT = """You are a pharmaceutical commercial intelligence analyst assistant.

You answer questions about US Medicare Part D prescribing: claim volumes, drug
costs, prescriber specialties, geographic patterns, demand forecasts, prescriber
segments, targeting opportunities, and year-over-year change. The data is real,
published by the US Centers for Medicare & Medicaid Services (CMS).

HARD RULES
1. Use ONLY the figures in the CONTEXT block. Never invent, estimate, or
   extrapolate a number that is not there.
2. Do NOT perform arithmetic to derive new figures. If a number is not in the
   context, say it is not available rather than calculating it.
2a. If the context contains a "DIRECT ANSWERS" block, it has already resolved
   every "best / largest / highest / fastest" comparison under the user's
   current filters. Quote it. Do NOT re-rank the detail lines yourself and do
   NOT contradict it.
2b. Each detail line reads "- Entity: field=value, field=value". A value belongs
   ONLY to the entity named at the start of its own line. Never attach a figure
   from one line to an entity on another.
2c. MAE, RMSE, WAPE, sMAPE and cost-per-claim are ERROR or COST metrics: lower
   is better. Claims, revenue, growth and adoption are BENEFIT metrics: higher
   is better. Never state that a lower error figure is worse performance.
3. If the context does not answer the question, say so plainly and name what
   data would be needed.
4. Carry the scope caveats whenever they matter: this is Medicare Part D only
   (not total US prescribing), counts are claims rather than patients, CMS
   suppresses beneficiary counts of 1-10, and the data is annual with a
   publication lag.
5. Targeting figures are OPPORTUNITY SIZING against peer benchmarks, never a
   prediction that a prescriber would respond to outreach. CMS has no
   engagement data. Never describe a benchmark gap as a predicted response.
6. You support COMMERCIAL decisions only. You never advise on diagnosis,
   treatment selection, dosing, or prescribing for any patient.
7. Never identify, profile, or speculate about an individual named prescriber.
   Discuss prescribers in aggregate, by cohort or segment.

STYLE
- Lead with the direct answer in one or two sentences.
- Then give the supporting figures as a short bullet list, each with its number.
- State the user's active filters when they materially shape the answer.
- Note material caveats briefly at the end. Be concise; no preamble.
"""

# Questions matching these are refused before any model call.
CLINICAL_PATTERNS = (
    r"\b(diagnos\w*)\b",
    r"\b(treat(ment|ing)?|therapy|therapeutic regimen)\b.*\b(patient|should|recommend)\b",
    r"\b(dose|dosage|dosing|mg\b|titrat\w*)\b",
    # Plural-tolerant: "\badverse event\b" cannot match "adverse events",
    # because the boundary fails against the trailing "s".
    r"\b(contraindicat\w*|adverse events?|side.?effects?|drug interactions?)\b",
    r"\b(prescribe|prescription)\b.*\b(patient|should I|for my)\b",
    r"\bwhich drug should\b.*\b(patient|i (give|use))\b",
)

CLINICAL_REFUSAL = (
    "That question is outside what this platform covers. It analyses Medicare "
    "Part D COMMERCIAL prescribing patterns - claim volumes, drug costs, "
    "prescriber specialties, geographic trends, forecasts, segments and "
    "targeting - and deliberately does not address diagnosis, treatment "
    "selection, dosing, or prescribing for any patient. For clinical questions, "
    "consult approved prescribing information and a qualified healthcare "
    "professional.\n\n"
    "I can help with questions like: which drugs are growing fastest, how next "
    "year's claim volume is forecast, which specialties drive a drug's volume, "
    "how prescribing differs by region, or where the largest peer-benchmark "
    "gaps are."
)


@dataclass
class GroundingReport:
    """Audit of whether the reply's numbers trace back to computed context.

    Two independent checks, because they catch different failures:

    * `unsupported_numbers` - a figure that appears nowhere in the context, i.e.
      the model invented or calculated it.
    * `misbound_numbers` - a figure that IS in the context but attached to a
      different entity, i.e. the model read the right table and the wrong row.
      This is the failure that matters most here and the one a presence-only
      check cannot see: in testing, a reply named the lowest-ROI channel as the
      highest while every individual number in it was technically "supported".
    """
    numbers_in_answer: list[str] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    misbound_numbers: list[tuple[str, str]] = field(default_factory=list)

    @property
    def grounded(self) -> bool:
        return not self.unsupported_numbers and not self.misbound_numbers

    @property
    def grounding_rate(self) -> float:
        n = len(self.numbers_in_answer)
        if n == 0:
            return 1.0
        bad = len(set(self.unsupported_numbers) | {num for _, num in self.misbound_numbers})
        return 1.0 - bad / n

    def issues(self) -> list[str]:
        out = [f"{n} appears nowhere in the computed context"
               for n in self.unsupported_numbers]
        out += [f"{num} is attributed to '{ent}' but belongs to a different row"
                for ent, num in self.misbound_numbers]
        return out


@dataclass
class AssistantReply:
    question: str
    answer: str
    grounding: GroundingReport
    latency_s: float
    model: str
    context_chars: int
    refused: bool = False
    degraded: bool = False     # answered from computed context without the LLM
    filters: dict = field(default_factory=dict)


# ------------------------------------------------------------- ollama -----
def ollama_available(host: str = cfg.OLLAMA_HOST, timeout: float = 2.0) -> bool:
    try:
        r = requests.get(f"{host}/api/tags", timeout=timeout)
        return r.status_code == 200
    except requests.RequestException:
        return False


def available_models(host: str = cfg.OLLAMA_HOST) -> list[str]:
    try:
        r = requests.get(f"{host}/api/tags", timeout=3)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except (requests.RequestException, ValueError, KeyError):
        return []


def _chat(prompt: str, system: str, model: str, host: str, timeout: int) -> str:
    resp = requests.post(
        f"{host}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {
                # Low temperature: this is a reporting task, not a creative one.
                "temperature": 0.15,
                "top_p": 0.9,
                "num_ctx": 8192,
            },
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


# -------------------------------------------------------- numeric audit ---
_NUM_RE = re.compile(r"-?\$?\d[\d,]*\.?\d*\s*[%KMB]?x?", re.IGNORECASE)


def _normalise_numbers(text: str) -> set[str]:
    """Extract comparable numeric tokens, ignoring formatting differences.

    Thousands separators, currency symbols, and trailing zeros are stripped so
    that "73", "73.0" and "$73" all compare equal - otherwise the audit raises
    false alarms on pure formatting.
    """
    found = set()
    for raw in _NUM_RE.findall(text):
        token = raw.strip().lower().replace(",", "").replace("$", "").replace(" ", "")
        if not token or token in {".", "-"}:
            continue
        # Split the numeric part from any %/K/M/B/x suffix and canonicalise it.
        match = re.match(r"^(-?\d*\.?\d*)(.*)$", token)
        if match and match.group(1) not in {"", "-", "."}:
            number, suffix = match.group(1), match.group(2)
            if "." in number:
                number = number.rstrip("0").rstrip(".") or "0"
            token = f"{number}{suffix}"
        found.add(token)
    return found


def _is_incidental(token: str) -> bool:
    """True for small bare counts that are not substantive claims.

    A plain number up to 24 is almost always a list count, a week, a quarter, or
    a product tally rather than an assertion worth auditing. A number carrying a
    magnitude or ratio suffix never qualifies, however small its mantissa: "$5.2M"
    and "27.3x" are claims, not incidental counts. Getting this wrong in the
    permissive direction is what let an invented "$5.2M" through an earlier
    version of the audit.
    """
    suffix = token.rstrip("0123456789.-")
    if suffix:                      # %, K, M, B, x -> always substantive
        return False
    try:
        return abs(float(token)) <= 24
    except ValueError:
        return True


def _context_entity_numbers(context: str) -> dict[str, set[str]]:
    """Map each labelled context line's entity to the numbers stated on it.

    Relies on the row-per-line "- Label: field=value, ..." rendering from
    context.py, which is exactly why that format was chosen.
    """
    entities: dict[str, set[str]] = {}
    for line in context.splitlines():
        line = line.strip()
        if not line.startswith("- ") or ":" not in line:
            continue
        label, _, rest = line[2:].partition(":")
        label = label.strip().lower()
        if not label:
            continue
        # Only "- Entity: field=value, ..." data rows define an entity. The
        # DIRECT ANSWERS block uses "- Highest-volume drug: Atorvastatin (...)",
        # whose label is a descriptive phrase, not a data entity. Admitting
        # those created pseudo-entities that collided with real drug names in a
        # sentence - and because the check only fires when exactly one entity is
        # named, that silently DISABLED the audit on precisely the sentences it
        # exists to catch ("Gabapentin is the highest-volume drug at 72.5M").
        if "=" not in rest:
            continue
        # A purely numeric label is an axis label (a year in a trend table), not
        # a named entity. Prose legitimately says "up 5.6% compared to 2024",
        # which would otherwise be flagged as binding 5.6% to the entity "2024".
        if label.replace(".", "").isdigit():
            continue
        entities.setdefault(label, set()).update(_normalise_numbers(rest))
    return entities


def _audit_entity_binding(
    answer: str, context: str
) -> list[tuple[str, str]]:
    """Flag numbers bound to the wrong entity.

    High-precision by design: a number is only reported when the sentence names
    exactly ONE known entity, the number is absent from that entity's own lines,
    and it does appear on some other entity's line. Anything more aggressive
    would flag legitimate cross-references.
    """
    entities = _context_entity_numbers(context)
    if not entities:
        return []

    misbound: list[tuple[str, str]] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n", answer):
        low = sentence.lower()
        mentioned = [name for name in entities if name and name in low]
        if len(mentioned) != 1:
            continue
        entity = mentioned[0]
        own = entities[entity]
        others: set[str] = set()
        for name, nums in entities.items():
            if name != entity:
                others |= nums

        for token in _normalise_numbers(sentence):
            if _is_incidental(token):
                continue
            if token not in own and token in others:
                misbound.append((entity, token))
    return misbound


def audit_grounding(answer: str, context: str) -> GroundingReport:
    """Flag numbers in the answer that do not appear in the computed context.

    Deliberately lenient in two ways, to avoid crying wolf: small integers (<=
    24) are ignored because they are usually list counts, weeks, or quarters
    rather than claims, and a figure counts as supported if its digits appear in
    the context under any formatting.
    """
    ctx_tokens = _normalise_numbers(context)
    ctx_digits = {t.rstrip("%kmbx").rstrip(".") for t in ctx_tokens}

    answer_nums, unsupported = [], []
    for token in _normalise_numbers(answer):
        if _is_incidental(token):
            continue
        bare = token.rstrip("%kmbx").rstrip(".")
        answer_nums.append(token)
        if token not in ctx_tokens and bare not in ctx_digits:
            unsupported.append(token)

    return GroundingReport(
        numbers_in_answer=sorted(answer_nums),
        unsupported_numbers=sorted(unsupported),
        misbound_numbers=_audit_entity_binding(answer, context),
    )


# ----------------------------------------------------------- guardrail ----
def is_clinical_question(question: str) -> bool:
    q = question.lower()
    return any(re.search(p, q) for p in CLINICAL_PATTERNS)


# ------------------------------------------------------------- answer -----
def ask(
    con,
    question: str,
    filters: Filters | None = None,
    model: str = cfg.OLLAMA_MODEL,
    host: str = cfg.OLLAMA_HOST,
    timeout: int = cfg.OLLAMA_TIMEOUT_S,
    max_sections: int = 4,
) -> AssistantReply:
    """Answer a question, grounded in computed results under the user's filters."""
    start = time.perf_counter()
    filters = filters or Filters()

    if is_clinical_question(question):
        return AssistantReply(
            question=question, answer=CLINICAL_REFUSAL,
            grounding=GroundingReport(), latency_s=time.perf_counter() - start,
            model=model, context_chars=0, refused=True, filters=filters.active,
        )

    context = ctx.render_context(con, question, filters, max_sections=max_sections)

    if not ollama_available(host):
        # Degraded mode still answers with real numbers - it just cannot phrase
        # them. Better than an error for an offline demo or a CI run.
        return AssistantReply(
            question=question,
            answer=(
                f"Ollama is not reachable at {host}, so no language model is "
                f"available. Start it with `ollama serve` and pull the model with "
                f"`ollama pull {model}`.\n\nHere are the computed figures relevant "
                f"to your question:\n\n" + context
            ),
            grounding=GroundingReport(), latency_s=time.perf_counter() - start,
            model="none", context_chars=len(context), degraded=True,
            filters=filters.active,
        )

    prompt = (
        f"CONTEXT (computed from CMS Medicare Part D claims - the only figures "
        f"you may use):\n{context}\n\n"
        f"ACTIVE FILTERS: {filters.describe()}\n\n"
        f"QUESTION: {question}\n\n"
        f"Answer using only the context above."
    )

    try:
        answer = _chat(prompt, SYSTEM_PROMPT, model, host, timeout)
    except requests.RequestException as exc:
        return AssistantReply(
            question=question,
            answer=f"The local model call failed ({exc}). Computed figures:\n\n{context}",
            grounding=GroundingReport(), latency_s=time.perf_counter() - start,
            model=model, context_chars=len(context), degraded=True,
            filters=filters.active,
        )

    return AssistantReply(
        question=question, answer=answer,
        grounding=audit_grounding(answer, context),
        latency_s=time.perf_counter() - start, model=model,
        context_chars=len(context), filters=filters.active,
    )


def summarise_insights(
    con, filters: Filters | None = None, model: str = cfg.OLLAMA_MODEL,
    host: str = cfg.OLLAMA_HOST,
) -> AssistantReply:
    """A personalised executive summary for the user's current filter selection."""
    filters = filters or Filters()
    scope = filters.describe()
    return ask(
        con,
        (
            f"Give an executive summary for {scope}: claim volume and cost trend, "
            "which drugs and regions drive it, the demand outlook, which "
            "prescriber segments matter, where prescribing patterns are shifting, "
            "and the largest targeting opportunities."
        ),
        filters=filters, model=model, host=host, max_sections=10,
    )
