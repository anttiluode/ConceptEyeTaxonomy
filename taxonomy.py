"""The real taxonomy side: WordNet (Princeton WordNet 3.0 through NLTK).

Everything Qwen-free lives here: which words enter the map, their WordNet categories and hypernym
paths, the WordNet compounds (fire_truck, hot_dog, ...), the random combos and their controls, and
a fast Wu-Palmer-style similarity.

Senses. A word out of context is all its senses at once for Qwen, but WordNet splits them. So
similarity and common ancestry use a word's first SENSES noun senses (WordNet orders senses by
frequency), and a word's category (its colour on the map) is its first sense's lexicographer file
(noun.animal, noun.artifact, noun.food, ...).
"""

import re
from functools import lru_cache
import numpy as np

SENSES = 3
WORD = re.compile(r"[a-z]{3,}")


def wordnet():
    from nltk.corpus import wordnet as wn
    try:
        wn.synsets("dog")
    except LookupError:
        import nltk
        nltk.download("wordnet", quiet=True)
    return wn


wn = wordnet()


# ------------------------------------------------------------------ synset geometry
@lru_cache(maxsize=None)
def ancestors(s):
    """frozenset of the synset and all its (instance) hypernyms."""
    out = {s}
    for h in s.hypernyms() + s.instance_hypernyms():
        out |= ancestors(h)
    return frozenset(out)


@lru_cache(maxsize=None)
def depth(s):
    return s.min_depth() + 1


@lru_cache(maxsize=None)
def senses(word, k=SENSES):
    return tuple(wn.synsets(word, pos="n")[:k])


@lru_cache(maxsize=None)
def word_ancestry(word):
    """Every synset at or above any of the word's first senses."""
    out = set()
    for s in senses(word):
        out |= ancestors(s)
    return frozenset(out)


def wup(a, b):
    """Wu-Palmer-style similarity of two synsets: 2 depth(LCS) / (depth a + depth b), LCS = deepest
    common ancestor. 1 = the same synset."""
    common = ancestors(a) & ancestors(b)
    if not common:
        return 0.0
    return min(1.0, 2.0 * max(depth(c) for c in common) / (depth(a) + depth(b)))


def word_sim(u, v):
    """Best Wu-Palmer over the two words' first senses (the most related readings)."""
    best = 0.0
    for a in senses(u):
        for b in senses(v):
            best = max(best, wup(a, b))
    return best


def deepest(synsets):
    return max(synsets, key=lambda s: (depth(s), s.name())) if synsets else None


def lemma_words(s):
    return [l.name().lower() for l in s.lemmas()]


def path(word):
    """Root-to-word hypernym path of the first sense, as lemma names."""
    ss = senses(word)
    if not ss:
        return []
    return [p.lemmas()[0].name() for p in ss[0].hypernym_paths()[0]]


def lexname(word):
    ss = senses(word)
    return ss[0].lexname() if ss else "noun.Tops"


@lru_cache(maxsize=None)
def noun_synsets(word):
    return tuple(wn.synsets(word, pos="n")) if word else ()


def names_on(word, synsets):
    """Synsets in the given set that the word names (as a noun)."""
    return [s for s in noun_synsets(word) if s in synsets]


# ------------------------------------------------------------------ the vocabulary
def candidates():
    """WordNet noun lemmas that are a plain lowercase word, most used first (SemCor counts, then
    number of senses)."""
    count, nsyn = {}, {}
    for s in wn.all_synsets("n"):
        for l in s.lemmas():
            w = l.name()
            if WORD.fullmatch(w):
                count[w] = count.get(w, 0) + l.count()
                nsyn[w] = nsyn.get(w, 0) + 1
    return sorted(count, key=lambda w: (-count[w], -nsyn[w], w))


def vocabulary(lm, n):
    """The first n candidates that are one Qwen token in "Item: <word>". Returns words, token ids."""
    words, ids = [], []
    for w in candidates():
        t = lm.token_of(w)
        if t is not None:
            words.append(w)
            ids.append(t)
            if len(words) >= n:
                break
    return words, ids


def category_word(s, vocab, exclude=(), levels=3):
    """The first lemma at most `levels` hypernym steps above s that is in the vocabulary."""
    frontier = [s]
    for _ in range(levels):
        nxt = []
        for x in frontier:
            for h in x.hypernyms() + x.instance_hypernyms():
                for w in lemma_words(h):
                    if w in vocab and w not in exclude:
                        return w
                nxt.append(h)
        frontier = nxt
    return None


def compounds(vocab_index):
    """WordNet's own 2- and 3-word nouns whose parts are all in the vocabulary: fire_truck, hot_dog,
    golden_retriever, ... For each: its first synset, its category word (a lemma 1-3 hypernym steps
    up that is in the vocabulary and is not one of its parts), and whether it is COMPOSITIONAL in
    WordNet's eyes: a sense of its last word (the head) is among its hypernyms (a fire truck is a
    truck; a hot dog is not a dog)."""
    out, seen = [], set()
    for s in wn.all_synsets("n"):
        for l in s.lemmas():
            parts = tuple(l.name().split("_"))
            if len(parts) not in (2, 3) or parts in seen:
                continue
            if not all(WORD.fullmatch(p) and p in vocab_index for p in parts):
                continue
            seen.add(parts)
            first = wn.synsets("_".join(parts), pos="n")[0]
            anc = ancestors(first)
            comp = any(h in anc for h in wn.synsets(parts[-1], pos="n"))
            cat = category_word(first, vocab_index, exclude=set(parts))
            out.append(dict(parts=list(parts), synset=first.name(), comp=bool(comp), cat=cat))
    return out


def random_combos(pool, k, n, rng, avoid=()):
    """n random k-word combos from the pool, distinct words, none of them in avoid."""
    out, seen = [], set(tuple(a) for a in avoid)
    pool = list(pool)
    tries = 0
    while len(out) < n and tries < 20 * n:
        tries += 1
        c = tuple(rng.choice(len(pool), k, replace=False))
        c = tuple(pool[i] for i in c)
        if c not in seen:
            seen.add(c)
            out.append(list(c))
    return out


def controls(wn_compounds, pool, rng):
    """For each WordNet compound with a category word: the same head after random modifiers
    (hot dog -> lantern dog). The control keeps the head and the category; only the modifier is
    random."""
    out = []
    pool = list(pool)
    for c in wn_compounds:
        if c["cat"] is None:
            continue
        head = c["parts"][-1]
        mods = []
        while len(mods) < len(c["parts"]) - 1:
            w = pool[int(rng.integers(len(pool)))]
            if w not in c["parts"] and w not in mods and w != c["cat"]:
                mods.append(w)
        out.append(dict(parts=mods + [head], of="_".join(c["parts"]), cat=c["cat"]))
    return out


def pair_sims(words, pairs):
    return np.array([word_sim(words[i], words[j]) for i, j in pairs])
