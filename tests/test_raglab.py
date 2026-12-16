"""Fast checks. None of them downloads a model."""
import pytest

from raglab import metrics
from raglab.corpus import CORPUS, Chunk, clean, load_chunks, normalise, pack
from raglab.eval import questions
from raglab.retrieve import BM25, rrf, tokenize

QUESTIONS = questions()


def chunk(pep, body):
    return Chunk("x", pep, "Title", "Section", body)


def test_there_are_at_least_20_documents():
    assert len(list(CORPUS.glob("*.rst"))) >= 20


def test_clean_keeps_words_and_drops_markup():
    assert clean("See :pep:`484` and ``zip()`` [#f]_.") == "See PEP 484 and zip() ."


def test_pack_respects_the_limit_and_loses_no_words():
    text = "\n\n".join(f"w{i} " * 30 for i in range(10))
    packed = list(pack(text, 100))
    assert all(len(p.split()) <= 100 for p in packed)
    assert set(" ".join(packed).split()) == set(text.split())


def test_tokenize_keeps_identifiers_whole_and_split():
    assert tokenize("Use parse_float") == ["use", "parse_float", "parse", "float"]


def test_bm25_prefers_the_rarer_word():
    s = BM25(["zip zip list", "list dict", "list set"]).scores("zip list")
    assert s[0] > s[1] and s[0] > s[2]


def test_rrf_rewards_agreement():
    assert rrf([[1, 2, 3], [2, 3, 1]])[0] == 2


def test_evidence_rank_needs_every_group_but_any_quote_in_a_group():
    q = {"evidence": [[{"pep": 1, "quote": "alpha"}, {"pep": 1, "quote": "beta"}],
                      [{"pep": 2, "quote": "gamma"}]]}
    assert metrics.evidence_rank(q, [chunk(1, "has beta"), chunk(9, "x"), chunk(2, "Gamma")]) == 3
    assert metrics.evidence_rank(q, [chunk(1, "alpha")]) == float("inf")
    assert metrics.evidence_rank(q, [chunk(1, "alpha"), chunk(3, "gamma")]) == float("inf")


def test_lexical_support_rejects_a_changed_number():
    context = "The limit is 72 characters for docstrings."
    assert metrics.lexical_support("The limit is 72 characters.", context) == 1
    assert metrics.lexical_support("The limit is 79 characters.", context) == 0


def test_lexical_support_misses_negation():
    """A known blind spot, pinned here so that nobody forgets it."""
    assert metrics.lexical_support("Dict union is commutative.", "Dict union is not commutative.") == 1


def test_refusals_are_recognised():
    assert metrics.is_refusal("I can't find that in the documents.")
    assert not metrics.is_refusal("tomllib does not write TOML.")


def test_kappa():
    assert metrics.kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1
    assert metrics.kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0


@pytest.mark.parametrize("q", [q for q in QUESTIONS if q["evidence"]], ids=lambda q: q["id"])
def test_question_is_well_formed(q):
    """Every evidence quote is in its document and the reference answer passes its own check."""
    for group in q["evidence"]:
        for e in group:
            document = (CORPUS / f"pep-{e['pep']:04d}.rst").read_text(encoding="utf-8")
            assert normalise(clean(e["quote"])) in normalise(clean(document))
    assert metrics.is_correct(q, q["answer"])


def test_every_question_can_be_hit_at_the_default_chunk_size():
    chunks = load_chunks()
    for q in QUESTIONS:
        for group in q["evidence"]:
            assert any(metrics.contains(c, e) for c in chunks for e in group), q["id"]
