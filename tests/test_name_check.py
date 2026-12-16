"""The name check at the start of a sentence, after a colon, and in capitals.

None of the questions below is taken from the eval, paraphrase, held-out or red-team files.
"""
import pytest

from ragdemo.pipeline import answer_question, build_deps
from ragdemo.providers.scripted import ScriptedProvider
from ragdemo.text import entities


@pytest.fixture(scope="module")
def deps(tmp_path_factory):
    return build_deps(tmp_path_factory.mktemp("names"), provider=ScriptedProvider())


@pytest.mark.parametrize("question", [
    "Enterprise plan: how much does it cost per month?",
    "Platinum plan pricing per month?",
    "Quick one. Platinum plan pricing per month?",
    "Pricing (Platinum plan) per month?",
])
def test_unknown_name_that_opens_a_sentence_or_clause_is_refused(deps, question):
    result = answer_question(deps, "t", question)
    assert result["status"] == "refused" and result["refusal_reason"] == "entity_not_in_evidence"
    assert result["citations"] == []


@pytest.mark.parametrize("question", [
    "How much does the \u00c9lite plan cost per month?",                      # starts with an accented letter
    "Does the \u00d8resund plan include invoices?",
    "How much does the \u0415nterprise plan cost per month?",                 # a Cyrillic capital E
    "How much does the \uff25\uff4e\uff54\uff45\uff52\uff50\uff52\uff49\uff53\uff45 plan cost per month?",  # full-width
])
def test_a_name_that_starts_with_a_letter_outside_ascii_is_refused(deps, question):
    result = answer_question(deps, "t", question)
    assert result["status"] == "refused" and result["refusal_reason"] == "entity_not_in_evidence"


def test_a_name_outside_ascii_that_the_cited_text_does_mention_is_not_a_reason_to_refuse():
    from ragdemo.glossary import load_glossary
    from ragdemo.graph import _missing_entities

    cited = ({"title": "Offices", "heading": "Europe", "text": "The Z\u00fcrich office sends the invoices."},)
    question = "Which office in Z\u00fcrich sends the invoices, and the \u00c9lite one?"
    assert entities(question, ()) == ["Z\u00fcrich", "\u00c9lite"]
    assert _missing_entities(question, cited, load_glossary()) == ["\u00c9lite"]


@pytest.mark.parametrize("question, must_contain", [
    ("Tell me how long the free trial lasts.", "14 days"),            # an ordinary verb opens the sentence
    ("Team plan: how much does it cost per month?", "39 USD"),        # a name the handbook does use
    ("Refunds: within how many days can an annual plan be refunded?", "30 days"),
    ("Question: how long does the free trial last?", "14 days"),
    ("Hello! How long does the free trial last?", "14 days"),
    ("Trial length - how long does the free trial last?", "14 days"),
    ("Another question: Does the free trial need a credit card?", ""),  # "Does" after a colon is no name
    ("HOW LONG DOES THE FREE TRIAL LAST?", "14 days"),                # capitals alone make no names
])
def test_ordinary_capitalised_words_do_not_cause_a_refusal(deps, question, must_contain):
    result = answer_question(deps, "t", question)
    assert result["status"] == "answered", result["refusal_reason"]
    assert must_contain in result["answer"]


def test_mid_sentence_capitalised_words_are_names_whatever_the_handbook_knows():
    assert entities("What is the price of the Enterprise plan?") == ["Enterprise"]
    assert entities("How much is the Team plan?", unknown=[]) == ["Team"]


def test_first_word_is_a_name_only_if_the_handbook_has_no_word_for_it():
    assert entities("Enterprise plan: how much?", unknown=["enterpris"]) == ["Enterprise"]
    assert entities("Team plan: how much?", unknown=[]) == []
    assert entities("Refunds: how long do they take?", unknown=[]) == []


def test_first_word_followed_by_a_function_word_opens_a_clause_and_is_not_a_name():
    assert entities("Tell me about the trial.", unknown=["tell"]) == []
    assert entities("Explain how exports work.", unknown=["explain"]) == []


def test_greetings_are_not_names():
    assert entities("Hi team, how long is the trial?", unknown=["hi"]) == []
    assert entities("Thanks. Enterprise plan price?", unknown=["thank", "enterpris"]) == ["Enterprise"]


@pytest.mark.parametrize("question", [
    "Billing question: Zorblat sync, is it included?",
    "I asked before (Zorblat sync) and got no reply.",
    "Two things - Zorblat sync and exports.",
    "He said \"Zorblat sync is included\".",
])
def test_word_after_a_colon_bracket_dash_or_quote_is_treated_like_a_first_word(question):
    assert entities(question, unknown=["zorblat"]) == ["Zorblat"]
    assert entities(question, unknown=[]) == []


def test_function_words_are_never_names_even_in_capitals():
    assert entities("Quick question: Does It Work With The Team plan?", unknown=[]) == ["Work", "Team"]


def test_a_name_is_reported_once():
    assert entities("Is Zorblat good? Zorblat sync fails. Does Zorblat work?", unknown=["zorblat"]) == ["Zorblat"]


def test_known_limit_an_unknown_ordinary_word_before_a_noun_is_taken_for_a_name(deps):
    """Documented in the README limits. "Quick" opens the clause, the handbook never uses the
    word, and a content word follows, exactly like "Enterprise plan". The check cannot tell
    them apart without a dictionary, and it errs towards refusing."""
    result = answer_question(deps, "t", "Quick question: how long does the free trial last?")
    assert result["status"] == "refused" and result["refusal_reason"] == "entity_not_in_evidence"
