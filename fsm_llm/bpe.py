"""Tokenizer BPE compatto (SPEC §2.1: subword BPE; qui vocabolario 256 token).

Il prototipo Step 1 usava un vocabolario di 33 caratteri; per lo Step 2 si
aggiunge un Byte-Pair Encoding addestrato sul corpus sintetico: i merge
comprimono pattern ricorrenti (``((p``, ``) % 7``, ``=0``, cifre ripetute…)
riducendo la lunghezza degli input e dando al modello unità subword.

``BPETokenizer`` espone la stessa API di ``fsm_llm.vocab.Vocab``
(``tok2id``, ``id2tok``, ``pad/bos/eos/unk``, ``encode``, ``decode``,
``__len__``), quindi ``data.collate`` e il resto della pipeline non cambiano.

Gli id dei token speciali, dei marcatori di dominio e dei caratteri base
coincidono con quelli del vocabolario a caratteri (0-3, 4-7, 8-32); i merge
occupano gli id da 33 in poi.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter

from .vocab import DOMAIN_MARKERS, SPECIALS, Vocab

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Caratteri base: devono coincidere con il vocabolario a caratteri (assert sotto).
_BASE_TOKENS = list("pqr&|~>()=%+- *") + [str(d) for d in range(10)]
assert _BASE_TOKENS == Vocab().id2tok[len(SPECIALS) + len(DOMAIN_MARKERS):], (
    "i caratteri base di bpe.py devono coincidere con vocab._BASE"
)


def train_bpe(texts: list[str], n_merges: int) -> list[tuple[str, str]]:
    """Addestramento BPE standard: a ogni round si fonde la coppia più frequente."""
    corpus = [list(t) for t in texts if t]
    merges: list[tuple[str, str]] = []
    for _ in range(n_merges):
        counts: Counter = Counter()
        for words in corpus:
            for i in range(len(words) - 1):
                counts[(words[i], words[i + 1])] += 1
        if not counts:
            break
        best = counts.most_common(1)[0][0]
        merges.append(best)
        new_corpus = []
        for words in corpus:
            nw: list[str] = []
            i = 0
            while i < len(words):
                if i < len(words) - 1 and words[i] == best[0] and words[i + 1] == best[1]:
                    nw.append(best[0] + best[1])
                    i += 2
                else:
                    nw.append(words[i])
                    i += 1
            new_corpus.append(nw)
        corpus = new_corpus
    return merges


class BPETokenizer:
    """Tokenizer BPE con la stessa interfaccia di ``Vocab`` (memoizzazione inclusa)."""

    def __init__(self, merges: list[tuple[str, str]] | list[list[str]]) -> None:
        self.merges = [tuple(m) for m in merges]
        tokens = list(SPECIALS) + list(DOMAIN_MARKERS) + list(_BASE_TOKENS)
        for a, b in self.merges:
            tok = a + b
            if tok not in tokens:
                tokens.append(tok)
        self.tok2id = {t: i for i, t in enumerate(tokens)}
        self.id2tok = tokens
        self.pad = self.tok2id["<PAD>"]
        self.bos = self.tok2id["<BOS>"]
        self.eos = self.tok2id["<EOS>"]
        self.unk = self.tok2id["<UNK>"]
        self._cache: dict[str, list[int]] = {}

    def __len__(self) -> int:
        return len(self.tok2id)

    def encode(self, s: str) -> list[int]:
        cached = self._cache.get(s)
        if cached is not None:
            return cached
        tokens = list(s)
        changed = True
        while changed:  # applica i merge in ordine di priorità finché possibile
            changed = False
            for a, b in self.merges:
                target = a + b
                i = 0
                while i < len(tokens) - 1:
                    if tokens[i] == a and tokens[i + 1] == b:
                        tokens[i : i + 2] = [target]
                        changed = True
                    else:
                        i += 1
        ids = [self.tok2id.get(t, self.unk) for t in tokens]
        self._cache[s] = ids
        return ids

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            tok = self.id2tok[int(i)]
            if tok == "<EOS>":
                break
            if tok not in ("<PAD>", "<BOS>", "<UNK>"):
                out.append(tok)
        return "".join(out)

    # ------------------------------------------------------------------ persistenza

    def save(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"merges": [list(m) for m in self.merges]}, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as fh:
            return cls([tuple(m) for m in json.load(fh)["merges"]])

    @classmethod
    def train(cls, texts: list[str], target_size: int, path: str | None = None) -> "BPETokenizer":
        base = len(SPECIALS) + len(DOMAIN_MARKERS) + len(_BASE_TOKENS)
        merges = train_bpe(texts, max(0, target_size - base))
        tok = cls(merges)
        if path:
            tok.save(path)
        return tok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Addestra il tokenizer BPE compatto sul corpus sintetico")
    ap.add_argument("--target", type=int, default=256, help="dimensione target del vocabolario (token)")
    ap.add_argument("--train-n", type=int, default=12000, help="esempi del corpus di training")
    ap.add_argument("--seed", type=int, default=1234, help="seed del generatore dati")
    ap.add_argument("--out", default=os.path.join(_ROOT, "assets", "bpe256.json"),
                    help="percorso del file dei merge (JSON)")
    args = ap.parse_args(argv)

    from . import data

    examples = data.generate_dataset(args.train_n, args.seed)
    corpus = [ex["input"] for ex in examples] + [ex["answer"] for ex in examples]
    tok = BPETokenizer.train(corpus, args.target, path=args.out)

    # Report: dimensione vocabolario e compression ratio sugli input
    chars = sum(len(ex["input"]) for ex in examples)
    tokens = sum(len(tok.encode(ex["input"])) for ex in examples)
    print(f"vocabolario BPE: {len(tok)} token ({len(tok.merges)} merge) -> {args.out}")
    print(f"compressione input: {chars} caratteri -> {tokens} token "
          f"(ratio {chars / max(tokens, 1):.2f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())