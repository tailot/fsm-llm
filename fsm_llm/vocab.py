"""Vocabolario compatto a livello di carattere per il prototipo.

La specifica completa (SPEC §2.1) prevede un BPE da 4096-8192 token; per il
prototipo simbolico dello Step 1 si usa un vocabolario di caratteri minimo
(~31 token), sufficiente per logica proposizionale e aritmetica modulare.
"""

SPECIALS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
PAD_ID = 0
EOS_ID = 2
DOMAIN_MARKERS = ["L", "A"]  # logica, aritmetica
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