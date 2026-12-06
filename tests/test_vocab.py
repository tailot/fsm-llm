"""Vocabolario: id speciali, round-trip e copertura dei caratteri dei dati."""

import random

from fsm_llm import data
from fsm_llm.vocab import EOS_ID, PAD_ID, Vocab


def test_id_speciali():
    v = Vocab()
    assert v.pad == PAD_ID
    assert v.eos == EOS_ID


def test_roundtrip_encode_decode():
    v = Vocab()
    for s in ("((p&q)|~r) p=1 q=0 r=1", "(((5 + 3) * 2) - 1) % 7", "0", "12"):
        assert v.decode(v.encode(s)) == s


def test_caratteri_dei_dati_sempre_coperti():
    # Regressione: il trattino delle espressioni aritmetiche mancava dal
    # vocabolario, quindi ogni sottrazione finiva codificata come <UNK> e
    # l'operatore era invisibile al modello (accuratezza a livello del caso
    # sul dominio aritmetico). Questo test verifica che ogni carattere di
    # ogni esempio generato (input e risposta) sia coperto.
    v = Vocab()
    rng = random.Random(0)
    for i in range(1000):
        ex = data.make_example(rng, i % len(data.DOMAINS))
        assert v.unk not in v.encode(ex["input"]), ex["input"]
        assert v.unk not in [v.tok2id[c] for c in ex["answer"]], ex["answer"]