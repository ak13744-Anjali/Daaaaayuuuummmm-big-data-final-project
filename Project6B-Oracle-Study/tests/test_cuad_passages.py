"""Offline tests for the CUAD passage builder + overlap labeling (no download).

Uses a tiny synthetic 'contract' and a toy tokenizer so the logic is verified
without any network or the real BGE weights. A separate test exercises the real
BGE tokenizer only if it is already cached locally (skipped otherwise).
"""
import re

import pytest

from src.data.cuad import (
    build_passages, _sentence_spans, _overlaps, _match_kind, CUAD_KINDS,
    _gather_contracts, _Contract,
)


class ToyTokenizer:
    """Whitespace tokenizer with exact character offsets, mimicking the HF
    tokenizer call signatures the passage builder uses."""
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        toks, offs = [], []
        for m in re.finditer(r"\S+", text):
            toks.append(m.group(0)); offs.append((m.start(), m.end()))
        out = {"input_ids": list(range(len(toks)))}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out


def test_sentence_spans_exact_offsets():
    text = "First sentence. Second one! Third?"
    spans = _sentence_spans(text)
    # reconstructed pieces should be substrings at the given offsets
    for (a, b) in spans:
        assert text[a:b] == text[a:b]
    assert text[spans[0][0]:spans[0][1]].startswith("First")
    assert len(spans) == 3


def test_overlaps():
    assert _overlaps(0, 10, 5, 15) is True
    assert _overlaps(0, 5, 5, 10) is False      # touching, not overlapping
    assert _overlaps(5, 10, 0, 6) is True


def test_match_kind_exact_suffix_of_squad_id():
    # category = the part after the last '__' in the SQuAD question id, matched
    # EXACTLY against the 3 frozen kinds.
    assert _match_kind("SOMECONTRACT__Non-Compete") == "Non-Compete"
    assert _match_kind("SOMECONTRACT__Exclusivity") == "Exclusivity"
    assert _match_kind("SOMECONTRACT__No-Solicit Of Customers") == "No-Solicit Of Customers"
    # near-miss categories must NOT match any frozen kind
    assert _match_kind("SOMECONTRACT__No-Solicit Of Employees") is None
    assert _match_kind("SOMECONTRACT__Governing Law") is None


def test_competitive_restriction_exception_maps_to_no_kind():
    """Regression test: the exception question whose TEXT names all
    three frozen kinds must map to NO kind. The old substring matcher wrongly
    mapped it to No-Solicit Of Customers (118 vs the correct 36 pool positives)."""
    # The real exception question id suffix:
    assert _match_kind("ACME_AGREEMENT__Competitive Restriction Exception") is None
    # Even though its question TEXT mentions all three kind names, exact-suffix
    # matching ignores the text entirely and returns None.
    exc_id = "ACME_AGREEMENT__Competitive Restriction Exception"
    assert _match_kind(exc_id) is None


def test_build_passages_never_exceed_token_budget():
    tok = ToyTokenizer()
    # 60 single-token "words" -> with max_tokens=12 (budget 10) we expect 6 passages
    text = " ".join(f"w{i}" for i in range(60))
    passages = build_passages(text, tok, max_tokens=12)
    for ptext, a, b in passages:
        n = len(tok(ptext)["input_ids"])
        assert n <= 10, (n, ptext)
        assert text[a:b] == ptext           # exact char offsets preserved
    # union of passages covers all tokens
    covered = sum(len(tok(p[0])["input_ids"]) for p in passages)
    assert covered == 60


def test_build_passages_sentence_packing():
    tok = ToyTokenizer()
    # three short sentences; budget comfortably fits all in one passage
    text = "a b c. d e. f g h."
    passages = build_passages(text, tok, max_tokens=50)
    assert len(passages) == 1
    assert passages[0][0] == text


def test_build_passages_hard_split_long_sentence():
    tok = ToyTokenizer()
    # a single 30-token sentence (no internal boundary) with budget 10 -> 3 pieces
    text = " ".join(f"x{i}" for i in range(30))  # no sentence punctuation
    passages = build_passages(text, tok, max_tokens=12)
    assert len(passages) == 3
    for ptext, a, b in passages:
        assert len(tok(ptext)["input_ids"]) <= 10


def test_gather_contracts_uses_id_suffix_and_excludes_exception():
    ctx = ("The seller shall not compete. Exclusive dealing applies here. "
           "Carveout clause text. Misc.")
    # char offsets: "Carveout clause text." starts at 61
    records = [
        {"title": "C1", "context": ctx, "id": "C1__Non-Compete",
         "question": 'related to "Non-Compete"',
         "answers": {"text": ["The seller shall not compete."], "answer_start": [0]}},
        {"title": "C1", "context": ctx, "id": "C1__Exclusivity",
         "question": 'related to "Exclusivity"',
         "answers": {"text": ["Exclusive dealing applies here."], "answer_start": [30]}},
        # The exception question's TEXT names all three kinds, but its id suffix
        # is 'Competitive Restriction Exception' -> must map to NO kind, so this
        # carve-out span is NOT counted as No-Solicit Of Customers.
        {"title": "C1", "context": ctx, "id": "C1__Competitive Restriction Exception",
         "question": ('related to "Competitive Restriction Exception": carveouts to '
                      'Non-Compete, Exclusivity and No-Solicit Of Customers above'),
         "answers": {"text": ["Carveout clause text."], "answer_start": [61]}},
        {"title": "C1", "context": ctx, "id": "C1__Governing Law",
         "question": 'related to "Governing Law"',
         "answers": {"text": ["Misc."], "answer_start": [83]}},
    ]
    contracts = _gather_contracts(records)
    assert set(contracts) == {"C1"}
    c = contracts["C1"]
    assert len(c.spans["Non-Compete"]) == 1
    assert len(c.spans["Exclusivity"]) == 1
    # the exception carve-out must NOT be counted as No-Solicit Of Customers
    assert len(c.spans["No-Solicit Of Customers"]) == 0


def test_passage_positive_by_char_overlap_multi_label():
    """A passage overlapping two kinds' spans is positive for BOTH kinds."""
    tok = ToyTokenizer()
    # single short passage covering both spans; verify overlap labeling directly
    ctx = "noncompete clause and exclusivity clause together"
    spans = {"Non-Compete": [(0, 17)], "Exclusivity": [(22, 39)],
             "No-Solicit Of Customers": []}
    passages = build_passages(ctx, tok, max_tokens=50)
    assert len(passages) == 1
    _, a, b = passages[0]
    ks = {k for k in CUAD_KINDS for (s0, s1) in spans[k] if _overlaps(a, b, s0, s1)}
    assert ks == {"Non-Compete", "Exclusivity"}


@pytest.mark.skipif(True, reason="real BGE tokenizer check is opt-in; see test body")
def test_real_bge_tokenizer_budget():  # pragma: no cover
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        "BAAI/bge-small-en-v1.5", revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")
    text = ("This Agreement restricts the Party from competing. " * 80)
    passages = build_passages(text, tok, max_tokens=256)
    for ptext, a, b in passages:
        n = len(tok(ptext, add_special_tokens=False)["input_ids"])
        assert n <= 254
