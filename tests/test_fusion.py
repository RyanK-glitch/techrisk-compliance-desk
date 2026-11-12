"""Tests for reciprocal rank fusion and the pieces of retrieval that need no models."""

import pytest

from retrieval.bm25 import BM25Index, tokenize
from retrieval.config import Settings
from retrieval.fusion import reciprocal_rank_fusion


# ---------------------------------------------------------------- RRF

def test_rrf_score_formula():
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_document_in_both_lists_beats_document_in_one():
    vector = ["x", "shared", "y"]
    keyword = ["z", "shared", "w"]
    fused = [doc for doc, _ in reciprocal_rank_fusion([vector, keyword])]
    assert fused[0] == "shared"


def test_agreement_between_lists_can_beat_a_single_top_rank():
    # Rank 40 in both lists (2/100 = 0.0200) beats rank 1 in only one list (1/61 = 0.0164):
    # RRF rewards documents that both retrievers agree on.
    a = ["top"] + [f"f{i}" for i in range(38)] + ["both"]
    b = [f"g{i}" for i in range(39)] + ["both"]
    fused = dict(reciprocal_rank_fusion([a, b]))
    assert fused["both"] == pytest.approx(2 / 100)
    assert fused["top"] == pytest.approx(1 / 61)
    assert fused["both"] > fused["top"]


def test_rrf_uses_ranks_not_scores():
    # Same order gives the same fused result, whatever the original scores were.
    assert reciprocal_rank_fusion([["a", "b", "c"]]) == reciprocal_rank_fusion([["a", "b", "c"]])
    assert [d for d, _ in reciprocal_rank_fusion([["c", "b", "a"]])] == ["c", "b", "a"]


def test_smaller_k_rewards_top_ranks_more():
    lists = [["a", "b"], ["b", "a"], ["a", "c"]]
    small = dict(reciprocal_rank_fusion(lists, k=1))
    large = dict(reciprocal_rank_fusion(lists, k=1000))
    assert small["a"] - small["b"] > large["a"] - large["b"]


def test_ties_are_broken_deterministically():
    assert [d for d, _ in reciprocal_rank_fusion([["b"], ["a"]])] == ["a", "b"]


def test_empty_inputs():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    assert [d for d, _ in reciprocal_rank_fusion([[], ["a"]])] == ["a"]


# ---------------------------------------------------------------- BM25 and settings

def test_tokenizer_keeps_identifiers_whole():
    assert tokenize("Is FSM-N15 in para 4.2.1 multi-factor?") == ["fsm-n15", "para", "4.2.1", "multi-factor"]


def _chunk(cid, text):
    return {"chunk_id": cid, "notice_number": None, "title": None, "applies_to": None, "section": None, "text": text}


def test_bm25_ranks_exact_keyword_match_first_and_drops_non_matches():
    index = BM25Index([
        _chunk("1", "apples and pears"),
        _chunk("2", "kiwi kiwi kiwi"),
        _chunk("3", "bananas only"),
    ])
    assert index.search("kiwi", n=3) == ["2"]


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError):
        Settings(mode="keyword_only")
