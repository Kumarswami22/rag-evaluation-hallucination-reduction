from __future__ import annotations

import pytest

from app.core.exceptions import StructuredOutputError
from app.core.text import extract_numbers
from app.generation.prompts import ABSTENTION
from app.hallucination.detector import HallucinationDetector
from app.hallucination.grounding import check_claim, is_absence_statement, passages
from app.schemas.hallucination import ClaimVerdict, HallucinationStatus
from tests.conftest import make_context
from tests.fakes import FakeChatModel

CONTEXTS = [
    make_context(
        "The AQ-310 carries a warranty of 3 years. Its lead engineer is Ilse Verbruggen.", 1, "a.md"
    ),
    make_context(
        "The AQ-350 carries a warranty of 4 years. Its lead engineer is Rafael Okonjo.", 2, "b.md"
    ),
]
QUESTION = "What is the warranty?"


def verdict(number=1, verdict="supported", quote="", source=1):
    return {
        "claim_number": number,
        "quote": quote,
        "source": source,
        "reason": "r",
        "verdict": verdict,
    }


def model(*verdicts, claims=None):
    return FakeChatModel(
        structured={"_Claims": {"claims": claims or []}, "_Verdicts": {"verdicts": list(verdicts)}}
    )


def check(tracer, answer, llm=None, contexts=CONTEXTS):
    return HallucinationDetector(llm, tracer).check(QUESTION, answer, contexts)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1,200.50 euros", {"1200.5"}),
        ("three or 3", {"3"}),
        ("0.38 and 007", {"0.38", "7"}),
        ("the AQ-310 and INC-2023-02", set()),
        ("from -80 to 60", {"-80", "60"}),
        ("minus 28 degrees", {"-28"}),
        ("plus or minus 2 mm", {"2"}),
        ("23% of 5-10", {"23", "5", "10"}),
        ("12.", {"12"}),
    ],
)
def test_extract_numbers(text, expected):
    assert extract_numbers(text) == expected


def test_deterministic_supported_claim_has_a_source(tracer):
    report = check(tracer, "The AQ-310 carries a warranty of 3 years [1].")
    assert report.status is HallucinationStatus.GROUNDED
    assert report.faithfulness_score == 1
    assert report.source_references == ["a.md"]
    assert report.supporting_evidence[0].text == "The AQ-310 carries a warranty of 3 years."
    assert report.method == "deterministic"
    assert not report.flagged


@pytest.mark.parametrize(
    "answer",
    [
        "The AQ-310 carries a warranty of 5 years.",  # number in no source
        "The AQ-310 carries a warranty of 4 years.",  # number belongs to another product
        "The lead engineer of the AQ-310 is Rafael Okonjo.",  # name belongs to another product
        "The AQ-310 does not carry a warranty of 3 years.",  # negated
    ],
)
def test_deterministic_contradictions(tracer, answer):
    report = check(tracer, answer)
    assert report.contradictions == [answer]
    assert report.status is HallucinationStatus.HALLUCINATED
    assert report.flagged


def test_deterministic_unrelated_claim_is_unsupported(tracer):
    report = check(tracer, "Penguins live only in cold Antarctica.")
    assert report.unsupported_claims == ["Penguins live only in cold Antarctica."]
    assert report.claims[0].evidence is None


def test_model_support_needs_a_real_quote(tracer):
    claim = "Customers are covered against faults for a long period."
    made_up = check(tracer, claim, model(verdict(quote="Customers are covered for ages.")))
    assert made_up.claims[0].verdict is ClaimVerdict.UNSUPPORTED
    assert made_up.claims[0].model.quote_verified is False
    real = check(tracer, claim, model(verdict(quote="the aq-310 carries a warranty of 3 years")))
    assert real.claims[0].verdict is ClaimVerdict.SUPPORTED
    assert real.claims[0].checks_agree is False
    assert real.method == "deterministic+model"


def test_invented_number_fails_even_if_the_model_approves(tracer):
    llm = model(verdict(quote="The AQ-310 carries a warranty of 3 years"))
    report = check(tracer, "The AQ-310 carries a warranty of 7 years.", llm)
    assert report.claims[0].deterministic.invented_values == ["7"]
    assert report.claims[0].verdict is ClaimVerdict.UNSUPPORTED


def test_verbatim_claim_survives_a_model_that_misses_it(tracer):
    report = check(
        tracer, "The AQ-310 carries a warranty of 3 years.", model(verdict(verdict="unsupported"))
    )
    assert report.claims[0].verdict is ClaimVerdict.SUPPORTED
    assert report.claims[0].checks_agree is False


def test_model_contradiction_is_reported_with_evidence(tracer):
    quote = "The AQ-350 carries a warranty of 4 years."
    llm = model(verdict(verdict="contradicted", quote=quote, source=2))
    report = check(tracer, "The AQ-350 has the shortest cover.", llm)
    assert report.contradictions == ["The AQ-350 has the shortest cover."]
    assert report.claims[0].evidence.document_name == "b.md"
    assert report.claims[0].support_score == 0


def test_claim_the_model_skipped_is_not_confirmed(tracer):
    report = check(tracer, "Warranties are generous.", model())
    assert report.claims[0].verdict is ClaimVerdict.UNSUPPORTED


def test_compound_answers_are_split_and_extractor_inventions_dropped(tracer):
    llm = model(
        verdict(1, quote="The AQ-310 carries a warranty of 3 years"),
        verdict(2, "unsupported"),
        claims=[
            "The AQ-310 carries a warranty of 3 years.",
            "The AQ-310 is blue.",
            "Bananas are yellow fruit.",
        ],
    )
    report = check(tracer, "The AQ-310 carries a warranty of 3 years and is blue.", llm)
    assert [c.claim for c in report.claims] == [
        "The AQ-310 carries a warranty of 3 years.",
        "The AQ-310 is blue.",
    ]
    assert report.faithfulness_score == 0.5
    assert report.status is HallucinationStatus.PARTIALLY_SUPPORTED


def test_extractor_additions_are_not_blamed_on_the_answer(tracer):
    """Regression: the extractor added a remark and the answer was flagged for it."""
    context = make_context("The Dunmere site covers 8,100 square metres. It has a canteen.")
    question = "What floor area does the Dunmere site cover?"
    llm = model(
        verdict(1, quote="The Dunmere site covers 8,100 square metres"),
        claims=[
            "The Dunmere site covers 8,100 square metres.",
            "The Dunmere site is a significant industrial area.",
        ],
    )
    detector = HallucinationDetector(llm, tracer)
    simple = detector.check(question, "The Dunmere site covers 8,100 square metres [1].", [context])
    assert simple.status is HallucinationStatus.GROUNDED
    assert len(llm.prompts) == 1  # one simple sentence needs verification but no extraction
    compound = "The Dunmere site covers 8,100 square metres, as stated [1]."
    assert detector.check(question, compound, [context]).status is HallucinationStatus.GROUNDED


def test_a_value_the_extractor_drops_is_still_checked(tracer):
    llm = model(
        verdict(1, quote="The AQ-310 carries a warranty of 3 years"),
        verdict(2, "unsupported"),
        claims=["The AQ-310 carries a warranty of 3 years."],
    )
    answer = "The AQ-310 carries a warranty of 3 years. Repairs take 12 weeks."
    report = check(tracer, answer, llm)
    assert report.unsupported_claims == ["Repairs take 12 weeks."]


def test_falls_back_to_deterministic_checks_on_bad_model_output(tracer):
    error = StructuredOutputError("bad")
    llm = FakeChatModel(structured={"_Claims": error, "_Verdicts": error})
    report = check(
        tracer,
        "The AQ-310 carries a warranty of 3 years, the AQ-350 carries a warranty of 4 years.",
        llm,
    )
    assert report.method == "deterministic"


def test_abstention_has_no_claims(tracer):
    llm = model()
    report = check(tracer, ABSTENTION, llm)
    assert report.status is HallucinationStatus.INSUFFICIENT_EVIDENCE
    assert report.faithfulness_score is None
    assert report.flagged
    assert llm.prompts == []


def test_subject_repeated_from_the_question_may_come_from_another_paragraph(tracer):
    """Regression: a correct answer was flagged because the date is far from the cause."""
    context = make_context(
        "The incident, a regional message backlog, began on 4 August 2022. Many people noticed. "
        "Some called support. The root cause was a disk that filled because log retention was set "
        "to 90 days rather than 9."
    )
    detector = HallucinationDetector(None, tracer)
    question = "What caused the regional message backlog in August 2022?"
    right = (
        "The regional message backlog in August 2022 was caused by a disk that "
        "filled because log retention was set to 90 days rather than 9 days."
    )
    assert detector.check(question, right, [context]).status is HallucinationStatus.GROUNDED
    wrong = right.replace("90 days", "60 days")
    assert detector.check(question, wrong, [context]).flagged


def test_wrong_quantity_in_the_question_does_not_confirm_itself(tracer):
    context = make_context(
        "The SM-140 carries a warranty of 3 years. It uses five times the energy."
    )
    report = HallucinationDetector(None, tracer).check(
        "Why does the SM-140 have a five year warranty?",
        "The SM-140 carries a warranty of five years.",
        [context],
    )
    assert report.flagged


def test_subject_may_come_from_the_previous_sentence(tracer):
    context = make_context("The WX-700 is robust. It weighs 2,650 grams.")
    report = check(tracer, "The WX-700 weighs 2650 grams.", contexts=[context])
    assert report.status is HallucinationStatus.GROUNDED


@pytest.mark.parametrize(
    ("name", "grounded"), [("Ilse Verbruggen", True), ("Rafael Okonjo", False)]
)
def test_bare_names_are_checked_together_with_the_question(tracer, name, grounded):
    question = "Who is the lead engineer for the AQ-310?"
    report = HallucinationDetector(None, tracer).check(question, f"{name} [1]", CONTEXTS)
    assert (report.status is HallucinationStatus.GROUNDED) is grounded


def test_an_answer_that_is_only_a_citation_is_not_grounded(tracer):
    report = check(tracer, "[1]")
    assert report.claims == []
    assert report.status is HallucinationStatus.INSUFFICIENT_EVIDENCE
    assert report.flagged


def test_derived_difference_is_not_invented():
    contexts = [
        make_context("Revenue in Q3 was 31.4 million euros."),
        make_context("Revenue in Q4 was 36.8 million euros.", 2),
    ]
    claim = "Revenue rose by 5.4 million euros."
    values = frozenset({"31.4", "36.8", "5.4"})
    assert check_claim(claim, passages(contexts), values)[0].invented_values == []
    assert check_claim(claim, passages(contexts))[0].invented_values == ["5.4"]


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("The documents do not say how many units were sold.", True),
        ("No information is available about the budget.", True),
        ("The budget is not stated.", True),
        ("The GW-900 needs no calibration.", False),
        ("No service credits were paid for INC-2023-05.", False),
        ("Passwords are not changed on a schedule.", False),
        ("The warranty does not cover lightning.", False),
    ],
)
def test_absence_statements(sentence, expected):
    assert is_absence_statement(sentence) is expected
