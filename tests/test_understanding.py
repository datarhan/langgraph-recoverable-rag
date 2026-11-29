"""Rephrased questions, unknown entities and answer-type matching.

None of the questions below is taken from the eval, paraphrase or red-team files.
"""
import json

import pytest

from conftest import REPO
from ragdemo.corpus import load_chunks
from ragdemo.glossary import Glossary, load_glossary
from ragdemo.index import Index, build_index
from ragdemo.paths import CORPUS_DIR
from ragdemo.pipeline import answer_question, build_deps
from ragdemo.providers.base import ModelRequest
from ragdemo.providers.scripted import ScriptedProvider
from ragdemo.text import entities


@pytest.fixture(scope="module")
def deps(tmp_path_factory):
    return build_deps(tmp_path_factory.mktemp("understanding"), provider=ScriptedProvider())


def test_glossary_file_is_groups_of_at_least_two_terms():
    data = json.loads((REPO / "data" / "glossary.json").read_text())
    assert data["about"] and len(data["groups"]) >= 50
    assert all(isinstance(g, list) and len(g) >= 2 and all(isinstance(t, str) for t in g)
               for g in data["groups"])


def test_glossary_turns_a_question_into_concepts_with_alternatives():
    glossary = Glossary([["refund", "money back"], ["annual", "yearly"]])
    concepts = glossary.concepts("Can I get my money back on a yearly plan?")
    assert [c.term for c in concepts] == ["money back", "yearly", "plan"]
    assert ("refund",) in concepts[0].alternatives and ("annual",) in concepts[1].alternatives
    assert concepts[2].alternatives == {("plan",)}
    assert concepts[0].found_in(glossary.grams("Annual plans can be refunded in full."))
    assert not concepts[0].found_in(glossary.grams("Money is sent back never."))


def test_search_uses_expansions_and_character_trigrams(tmp_path):
    build_index(tmp_path / "i.sqlite", load_chunks(CORPUS_DIR))
    index = Index(tmp_path / "i.sqlite")
    plain = index.search("reimburse yearly", k=5)
    expanded = index.search("reimburse yearly", k=5, expand=["refund", "annual"])
    assert plain[0]["chunk_id"] != "refunds#1"
    assert expanded[0]["chunk_id"] == "refunds#1"
    # "webhooks" and "webhook" share no whole word after a typo, but most of their trigrams
    assert index.search("webhoooks retries", k=3)[0]["doc_id"] == "webhooks"


def test_index_knows_which_words_the_handbook_never_uses(tmp_path):
    build_index(tmp_path / "i.sqlite", load_chunks(CORPUS_DIR))
    index = Index(tmp_path / "i.sqlite")
    concepts = load_glossary().concepts("What does the Enterprise plan cost for payroll?")
    assert index.unknown_terms(concepts) == ["enterpris", "payroll"]


def test_entities_are_capitalised_words_that_do_not_start_a_sentence():
    assert entities("What is the price of the Enterprise plan?") == ["Enterprise"]
    assert entities("Does Fennick work with Zorblat? Is VAT added?") == ["Zorblat", "VAT"]
    assert entities("How long does the free trial last?") == []


@pytest.mark.parametrize("question", [
    "How much does the Platinum plan cost per month?",
    "what does the platinum plan cost?",
    "Which roles can a Supervisor assign?",
    "Does the handbook cover invoicing in Klingon?",
])
def test_question_about_something_the_handbook_never_mentions_is_refused(deps, question):
    result = answer_question(deps, "t", question)
    assert result["status"] == "refused" and result["citations"] == []


def test_named_entity_missing_from_the_evidence_has_its_own_refusal_reason(deps):
    result = answer_question(deps, "t", "How much does the Platinum plan cost per month?")
    assert result["refusal_reason"] == "entity_not_in_evidence"


@pytest.mark.parametrize("question, doc_id, must_contain", [
    ("Do you reimburse a yearly subscription?", "refunds", "30 days"),
    ("How do I log in with SSO?", "single-sign-on", ""),
    ("What is the request quota for a token?", "api-rate-limits", "120 requests"),
    ("How many recovery codes does 2FA give me?", "two-factor-authentication", "10 backup codes"),
])
def test_rephrased_question_is_answered_from_the_right_page(deps, question, doc_id, must_contain):
    result = answer_question(deps, "t", question)
    assert result["status"] == "answered", result["refusal_reason"]
    assert result["citations"] == [doc_id]
    assert must_contain in result["answer"]


def chunk(text):
    return {"chunk_id": "d#1", "doc_id": "d", "title": "Doors", "heading": "Limits", "text": text}


def test_how_many_question_prefers_a_sentence_with_a_number():
    request = ModelRequest("answerer", "t", "t:answerer", "How many doors can one door frame hold?",
                           chunks=(chunk("The door frame number is printed on every door frame. "
                                         "One frame never holds more than 3 doors."),))
    draft = json.loads(ScriptedProvider().complete(request))
    assert draft["answer"] == "One frame never holds more than 3 doors."


def test_question_that_does_not_ask_for_a_quantity_is_not_pushed_towards_numbers():
    request = ModelRequest("answerer", "t", "t:answerer", "Where is the door frame number printed?",
                           chunks=(chunk("The door frame number is printed on every door frame. "
                                         "One frame never holds more than 3 doors."),))
    draft = json.loads(ScriptedProvider().complete(request))
    assert draft["answer"].startswith("The door frame number is printed")


def test_verifier_counts_a_word_unknown_to_the_handbook_twice():
    passage = {"chunk_id": "p#1", "doc_id": "p", "title": "Plans", "heading": "Starter",
               "text": "The Starter plan costs 12 USD per month."}
    draft = {"status": "answered", "answer": passage["text"], "tool_calls": [],
             "evidence": [{"doc_id": "p", "chunk_id": "p#1", "quote": passage["text"]}]}

    def verdict(unknown):
        request = ModelRequest("verifier", "t", "t:verifier", "what does the zeta plan cost?",
                               chunks=(passage,), draft=draft, extra={"unknown_terms": unknown})
        return json.loads(ScriptedProvider().complete(request))["supported"]

    assert verdict([]) is True          # 2 of 3 concepts covered
    assert verdict(["zeta"]) is False   # the missing one weighs double: 2 of 4


def test_neighbours_are_the_other_sections_of_the_retrieved_pages(tmp_path):
    build_index(tmp_path / "i.sqlite", load_chunks(CORPUS_DIR))
    index = Index(tmp_path / "i.sqlite")
    hits = [c for c in index.chunks if c["chunk_id"] in ("refunds#2", "webhooks#0")]
    assert [n["chunk_id"] for n in index.neighbours(hits)] == [
        "refunds#0", "refunds#1", "refunds#3", "webhooks#1", "webhooks#2", "webhooks#3"]


def test_closer_matches_win_a_tie():
    far = chunk("You can add a billing address, for example for your accountant.")
    near = {**chunk("An Accountant can see all invoices."), "chunk_id": "d#2"}
    request = ModelRequest("answerer", "t", "t:answerer", "What is an Accountant allowed to do?",
                           chunks=(far, near))
    assert json.loads(ScriptedProvider().complete(request))["answer"] == "An Accountant can see all invoices."
