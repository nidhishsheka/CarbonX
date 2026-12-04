"""BM25 retrieval, chunking and the grounding check."""
import pytest

from app.agent import eval as E
from app.agent import grounding as G
from app.agent import rag


# ------------------------------------------------------------------------------------------------ retrieval
def test_tokens_stem_and_drop_stopwords():
    assert rag.tokens("The auctions are priced by clocks") == ["auction", "priced", "clock"] or rag.tokens("The auctions are priced by clocks")[0] == "auction"
    assert rag.stem("ies") == "ies" and rag.stem("auctions") == "auction" and rag.stem("batteries") == "battery" and rag.stem("is") == "is"
    assert "the" not in rag.tokens("the and of")


def test_chunking_splits_on_headings_and_keeps_the_trail():
    md = "# Top\n\n## Alpha\n" + "word " * 10 + "\n## Beta\n" + "other " * 10 + "\n### Deep\n" + "deep " * 10
    ch = rag.split_markdown(md, "x.md")
    assert [c["title"] for c in ch] == ["Top > Alpha", "Top > Beta", "Top > Beta > Deep"]
    long = rag.split_markdown("## L\n" + "w " * 300, "x.md", max_words=100)
    assert len(long) == 3 and all(len(c["text"].split()) <= 100 for c in long)
    assert rag.split_markdown("## Tiny\nfew words", "x.md") == []                     # too short to be an answer


def test_bm25_ranks_by_rare_terms_and_is_deterministic():
    docs = [{"source": "a", "title": "cats", "text": "cats purr and sleep all day long in the warm sun while dogs bark"},
            {"source": "b", "title": "dogs", "text": "dogs bark loudly at the postman and chase balls in the garden all afternoon"},
            {"source": "c", "title": "fish", "text": "fish swim in the water and never bark or climb in the sun at all today"}]
    ix = rag.Index(docs)
    r = ix.search("postman", k=3, min_score=0.1)
    assert [x["source"] for x in r] == ["b"]                                              # only one chunk has the rare word
    assert ix.search("purr sleep", k=3, min_score=0.1)[0]["source"] == "a"                # a has both
    assert ix.search("purr sleep", k=3, min_score=0.1) == ix.search("purr sleep", k=3, min_score=0.1)
    assert ix.search("zzzz", k=3, min_score=0.1) == []


def test_length_normalisation_prefers_the_focused_chunk():
    short = {"source": "s", "title": "t", "text": "ledger hash chain verify " + "pad " * 4}
    long = {"source": "l", "title": "t", "text": "ledger hash chain verify " + "pad " * 80}
    top = rag.Index([short, long, {"source": "o", "title": "o", "text": "unrelated words " * 10}]).search("ledger hash", min_score=0.01)
    assert top[0]["source"] == "s"


def test_headings_outweigh_body_mentions():
    a = {"source": "a", "title": "Dutch auction", "text": "starts high and falls over time to a reserve price set by the seller " * 2}
    b = {"source": "b", "title": "Misc", "text": "a dutch auction is mentioned once here among many other unrelated words about nothing else at all " * 2}
    assert rag.Index([a, b, {"source": "c", "title": "c", "text": "filler filler words " * 10}]).search("dutch auction", min_score=0.01)[0]["source"] == "a"


def test_out_of_scope_questions_retrieve_nothing_and_in_scope_ones_do():
    ix = rag.index()
    for q in ("what is the weather in paris", "capital of france", "who won the cricket match", ""):
        assert ix.search(q) == [], q
    assert ix.search("what is a dutch auction")[0]["source"] == "trading.md"


def test_retrieval_quality_floor():
    r = E.retrieval_report()
    assert r["hit@3"] >= 0.9 and r["hit@1"] >= 0.8 and r["out_of_scope_rejected"] == 1.0, r["failures"]


# ------------------------------------------------------------------------------------------------ grounding
def test_numbers_are_extracted_without_dates_or_thousand_separators():
    vals = [v for v, *_ in G.numbers_in("On 2026-01-15 you held 1,234.50 credits (12.5%) in 2026-02 and 3 listings")]
    assert vals == [1234.5, 12.5, 3.0]


def test_grounded_when_figures_match_to_the_stated_precision():
    res = [{"x": 12.3456, "y": 0.4231, "name": "plant 7 has 1500.2 kg"}]
    assert G.check("You hold 12.35 credits, 42.3% used, and 1,500 kg", res)["grounded"]
    assert G.check("You hold 12.3 credits", res)["grounded"]
    assert not G.check("You hold 12.4 credits", res)["grounded"]
    assert not G.check("You hold 99.99 credits", res)["grounded"]


def test_ungrounded_figures_are_named_and_small_integers_and_dates_are_exempt():
    r = G.check("The price is 55.5 and there are 3 listings on 2026-05-05 across 250 plants", [{"p": 37.9}])
    assert r["ungrounded"] == ["55.5", "250"] and not r["grounded"] and r["checked"] == 2
    assert G.check("no numbers here at all", [])["grounded"]


def test_question_numbers_may_be_repeated_back():
    assert G.check("For 200 credits within 20 days the advice is to wait", [{"a": 1}], "Should I buy 200 credits within 20 days?")["grounded"]


def test_percent_matches_fraction_and_percent_form():
    assert G.check("42% used", [{"f": 0.42}])["grounded"] and G.check("42% used", [{"pct": 42}])["grounded"]
    assert not G.check("43% used", [{"f": 0.42}])["grounded"]


def test_flatten_walks_nested_data_and_ignores_booleans():
    assert sorted(G.flatten({"a": [1, {"b": 2.5}], "c": "x 7 y", "d": True})) == [1.0, 2.5, 7.0]


# ------------------------------------------------------------------------------------------------ exact numbers and boundaries
def test_bm25_scores_match_a_hand_computation():
    ix = rag.Index([{"source": "n.md", "title": "x", "text": "alpha alpha beta"},
                    {"source": "README.md", "title": "x", "text": "beta gamma delta gamma"}])
    a = ix.search("alpha", min_score=0.01)
    assert [h["score"] for h in a] == [pytest.approx(1.245, abs=1e-3)]                       # notes boost 1.2
    g = ix.search("gamma", min_score=0.01)
    assert g[0]["source"] == "README.md" and g[0]["score"] == pytest.approx(0.9467, abs=1e-3)   # README boost 1.0
    both = ix.search("alpha beta", min_score=0.01)
    assert {h["source"]: h["score"] for h in both}["n.md"] == pytest.approx(1.4793, abs=2e-3)
    assert ix.search("beta", min_score=0.01)[0]["score"] > 0


def test_idf_is_never_negative_and_rare_beats_common():
    ix = rag.Index([{"source": "a", "title": "x", "text": "common rare1 filler words here"}] +
                   [{"source": f"b{i}", "title": "x", "text": "common words filler here again"} for i in range(5)])
    assert ix.idf["common"] > 0 and ix.idf["rare1"] > ix.idf["common"]


def test_stem_boundaries():
    assert rag.stem("abs") == "abs" and rag.stem("abcs") == "abc" and rag.stem("red") == "red" and rag.stem("rated") == "rat"
    assert rag.stem("cities") == "city" and rag.stem("ties") == "tie" and rag.stem("allocations") == "alloc"
    assert rag.stem("trading") == "trad" and rag.stem("rings") == "ring"


def test_tokens_drop_one_letter_words_but_keep_two_letter_ones():
    assert rag.tokens("x ev y co2") == ["ev", "co2"]


def test_chunk_minimum_and_maximum_size_are_exact():
    assert len(rag.split_markdown("## H\n" + "w " * 8, "s")) == 1 and rag.split_markdown("## H\n" + "w " * 7, "s") == []
    c = rag.split_markdown("## H\n" + " ".join(f"w{i}" for i in range(250)), "s", max_words=100)
    assert [len(x["text"].split()) for x in c] == [100, 100, 50] and c[1]["text"].split()[0] == "w100"
    assert rag.split_markdown("no heading but enough words to be kept as a chunk ok", "src.md")[0]["title"] == "src.md"
    assert len(rag.split_markdown("## H\n" + "w " * 140, "s")) == 1 and len(rag.split_markdown("## H\n" + "w " * 141, "s")) == 2


def test_heading_trail_resets_when_level_goes_back_up():
    md = "# A\n## B\n" + "t " * 9 + "\n## C\n" + "t " * 9 + "\n# D\n" + "t " * 9
    assert [c["title"] for c in rag.split_markdown(md, "s")] == ["A > B", "A > C", "D"]


def test_coverage_rule_needs_most_of_the_question_words():
    ix = rag.Index([{"source": "a", "title": "x", "text": "ledger hash filler words padding text"},
                    {"source": "b", "title": "x", "text": "other things entirely unrelated stuff here"}])
    assert ix.search("ledger hash", min_score=0.01)                                           # 2 of 2
    assert ix.search("ledger hash cooking", min_score=0.01)                                   # 2 of 3 = 0.67 >= 0.6
    assert ix.search("ledger cooking pasta", min_score=0.01) == []                            # 1 of 3 = 0.33


def test_min_score_filters_weak_matches():
    ix = rag.Index([{"source": "a", "title": "x", "text": "ledger hash filler words padding text"},
                    {"source": "b", "title": "x", "text": "other things entirely unrelated stuff here"}])
    s = ix.search("ledger", min_score=0.01)[0]["score"]
    assert ix.search("ledger", min_score=s - 0.001) and ix.search("ledger", min_score=s + 0.001) == []


def test_strong_matches_skip_the_coverage_rule(monkeypatch):
    ix = rag.Index([{"source": "a", "title": "x", "text": "ledger hash filler words padding text"},
                    {"source": "b", "title": "x", "text": "other things entirely unrelated stuff here"}])
    q = "ledger cooking pasta"
    assert ix.search(q, min_score=0.01) == []
    monkeypatch.setattr(rag, "STRONG", 0.05)
    assert ix.search(q, min_score=0.01)


def test_search_returns_at_most_k_and_sorted():
    docs = [{"source": f"s{i}", "title": "x", "text": "ledger " * (i + 1) + "filler " * 6} for i in range(5)]
    docs.append({"source": "z", "title": "x", "text": "nothing relevant here at all really"})
    r = rag.Index(docs).search("ledger", k=2, min_score=0.01)
    assert len(r) == 2 and r[0]["score"] >= r[1]["score"]


def test_load_chunks_reads_notes_and_optionally_the_readme():
    with_r = rag.load_chunks(); without = rag.load_chunks(extra_readme=False)
    assert {c["source"] for c in with_r} >= {"trading.md", "README.md"} and "README.md" not in {c["source"] for c in without}
    assert rag.index() is rag.index()


def test_percent_and_rounding_edges():
    assert G.check("about 0.1 left", [{"a": 0.15}])["grounded"]                              # exactly half a unit of the last digit
    assert not G.check("about 0.1 left", [{"a": 0.16}])["grounded"]
    assert G.check("12.5% share", [{"a": 0.125}])["grounded"] and not G.check("12.5% share", [{"a": 0.5}])["grounded"]
    assert not G.check("30% share", [{"a": 30.6}])["grounded"] and G.check("30% share", [{"a": 30.0}])["grounded"]


def test_small_integer_exemption_edges():
    assert G.check("0 and 10 items", [])["grounded"]
    assert not G.check("11 items", [])["grounded"] and not G.check("10.0 items", [])["grounded"] and not G.check("10% items", [])["grounded"]


def test_flatten_returns_empty_list_for_bare_bool_and_none():
    assert G.flatten(True) == [] and G.flatten(None) == [] and G.flatten(False) == []
