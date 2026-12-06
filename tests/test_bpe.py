"""Tokenizer BPE: round-trip, copertura, compressione, persistenza, compatibilità id."""

import os
import tempfile

from fsm_llm import data
from fsm_llm.bpe import BPETokenizer
from fsm_llm.vocab import Vocab


def _corpus(n=300, seed=21):
    examples = data.generate_dataset(n, seed=seed)
    return [ex["input"] for ex in examples] + [ex["answer"] for ex in examples]


def test_roundtrip_su_corpus():
    texts = _corpus()
    tok = BPETokenizer.train(texts, target_size=64)
    for s in texts:
        assert tok.decode(tok.encode(s)) == s


def test_comprime_il_corpus_e_rispetta_il_target():
    texts = _corpus()
    tok = BPETokenizer.train(texts, target_size=64)
    chars = sum(len(s) for s in texts)
    tokens = sum(len(tok.encode(s)) for s in texts)
    assert tokens < chars  # il BPE deve comprimere rispetto ai caratteri
    assert len(tok) <= 64


def test_save_load():
    tok = BPETokenizer.train(_corpus(100), target_size=48)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "bpe.json")
        tok.save(path)
        tok2 = BPETokenizer.load(path)
    assert tok2.merges == tok.merges
    s = "((p&q)|~r) p=1 q=0 r=1"
    assert tok2.encode(s) == tok.encode(s)
    assert tok2.decode(tok2.encode(s)) == s


def test_id_speciali_compatibili_col_vocabolario_a_caratteri():
    # gli id 0-32 (speciali, marcatori di dominio, caratteri base) coincidono con
    # Vocab, così collate e i checkpoint restano compatibili tra i due tokenizer
    tok = BPETokenizer.train(_corpus(50), target_size=40)
    v = Vocab()
    for i in range(33):
        assert tok.id2tok[i] == v.id2tok[i]
    assert tok.pad == v.pad and tok.bos == v.bos and tok.eos == v.eos and tok.unk == v.unk