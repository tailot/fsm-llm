"""Vocabolario compatto a livello di carattere per il prototipo (33 token).

La specifica completa (SPEC §2.1) prevede un BPE da 4096-8192 token; per il
prototipo simbolico dello Step 1 si usa un vocabolario di caratteri minimo,
sufficiente per logica proposizionale e aritmetica modulare. Dallo Step 2 in
poi si aggiunge un BPE compatto da 256 token (``fsm_llm.bpe``) per lo scale-up.

Composizione: 4 speciali + 4 marcatori di dominio (L, D, A, C) + 25 caratteri
base. Il trattino ``-`` è essenziale: senza di esso le sottrazioni
dell'aritmetica erano codificate ``<UNK>`` (bug fixato nel commit ``7816ccc``,
test di regressione in ``tests/test_vocab.py``).
"""

SPECIALS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
DOMAIN_MARKERS = ["L", "D", "A", "C"]  # logica, logica profonda, aritmetica, aritmetica con riporto
_BASE = list("pqr&|~>()=%+- *") + [str(d) for d in range(10)]

VOCAB = SPECIALS + DOMAIN_MARKERS + _BASE


class Vocab:
    def __init__(self) -> None:
        self.tok2id = {tok: i for i, tok in enumerate(VOCAB)}
        self.id2tok = list(VOCAB)
        self.pad = self.tok2id["<PAD>"]
        self.bos = self.tok2id["<BOS>"]
        self.eos = self.tok2id["<EOS>"]
        self.unk = self.tok2id["<UNK>"]

    def __len__(self) -> int:
        return len(VOCAB)

    def encode(self, s: str) -> list[int]:
        return [self.tok2id.get(ch, self.unk) for ch in s]

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            tok = self.id2tok[int(i)]
            if tok == "<EOS>":
                break
            if tok not in ("<PAD>", "<BOS>", "<UNK>"):
                out.append(tok)
        return "".join(out)