"""Offline checks: python -m unittest -v   (no download; WordNet through NLTK, a tiny random Qwen).

Two kinds of check:
 - the Qwen path: batched phrase reading equals ConceptEye's one-word reading and a plain forward pass
 - the comparison: on states BUILT from WordNet (a word = the sum of its ancestors' random vectors),
   every WordNet score must come out high, and on random states it must sit at chance. If both hold,
   a number from the real run means what the report says it means.
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

import taxonomy as T
import run as RUN


def wordnet_states(words, L=14, d=96, noise=0.3, seed=0, structured=True):
    """[N, L, d] states. Structured: every layer but the first is the sum of random vectors of the
    word's first-sense ancestors (a perfect WordNet geometry) plus noise; layer 0 is noise."""
    rng = np.random.default_rng(seed)
    vec = {}

    def g(s):
        if s not in vec:
            vec[s] = rng.normal(size=d)
        return vec[s]
    W = rng.normal(size=(len(words), L, d)) * noise
    if structured:
        for i, w in enumerate(words):
            ss = T.senses(w)
            if ss:
                W[i, 1:] += sum(g(a) for a in T.ancestors(ss[0]))
    return W.astype(np.float16)


def fake_names(V, W, structured):
    """Names a perfect speaker would give (the node's WordNet LCS) or random words."""
    words, N = V["words"], len(V["words"])
    X = RUN.unit(W[:, 9].astype(np.float32) - W[:, 9].astype(np.float32).mean(0))
    Z = RUN.build_tree(X)
    mem = RUN.members_of(Z, N)
    rng = np.random.default_rng(1)
    nodes = []
    for m in mem:
        if structured:
            common = frozenset.intersection(*[T.word_ancestry(words[x]) for x in m])
            lcs = T.deepest(common)
            nodes.append([[lcs.lemmas()[0].name().lower(), 0.9]])
        else:
            nodes.append([[words[int(rng.integers(N))], 0.9]])
    leaves = [[[words[int(rng.integers(N))], 0.5]] for _ in range(N)]
    return dict(Z=Z.tolist(), nodes=nodes, leaves=leaves, said={}, plain={"kind": [], "name": []})


def combo_states(V, W, structured, seed=2):
    rng = np.random.default_rng(seed)
    C = np.zeros((len(V["combos"]), W.shape[2]), np.float32)
    for i, c in enumerate(V["combos"]):
        h = W[c["parts"][-1], 9].astype(np.float32)
        if structured and c["t"] in (0, 3) and c.get("cat", -1) >= 0:
            C[i] = h + 0.8 * W[c["cat"], 9]
        else:
            C[i] = h + 0.8 * W[c["parts"][0], 9]
        C[i] += 0.3 * rng.normal(size=C.shape[1])
    return C.astype(np.float16)


def small_vocab(n=600, seed=0):
    words = T.candidates()[:n]
    index = {w: i for i, w in enumerate(words)}
    rng = np.random.default_rng(seed)
    combos = []
    wnc = T.compounds(index)
    for c in wnc:
        combos.append(dict(t=0 if len(c["parts"]) == 2 else 3, parts=[index[p] for p in c["parts"]], comp=int(c["comp"]),
                           cat=index.get(c["cat"], -1) if c["cat"] else -1, synset=c["synset"]))
    for c in T.controls(wnc, words[:300], rng):
        combos.append(dict(t=1 if len(c["parts"]) == 2 else 4, parts=[index[p] for p in c["parts"]], of=c["of"],
                           cat=index[c["cat"]]))
    for p in T.random_combos(words[:300], 2, 300, rng):
        combos.append(dict(t=2, parts=[index[x] for x in p]))
    for p in T.random_combos(words[:300], 3, 100, rng):
        combos.append(dict(t=5, parts=[index[x] for x in p]))
    return dict(model="synthetic", words=words, ids=list(range(n)), combos=combos,
                lex=[T.lexname(w) for w in words], path=[">".join(T.path(w)) for w in words], band=list(range(-1, 13)))


ARGS = SimpleNamespace(pairs_wn=4000)


class WordNetTest(unittest.TestCase):
    def test_similarity_and_compounds(self):
        self.assertAlmostEqual(T.word_sim("dog", "dog"), 1.0)
        self.assertGreater(T.word_sim("dog", "cat"), T.word_sim("dog", "idea"))
        self.assertEqual(T.path("dog")[0], "entity")
        idx = {w: i for i, w in enumerate(["fire", "truck", "hot", "dog", "food", "sandwich", "vehicle", "motor"])}
        got = {"_".join(c["parts"]): c for c in T.compounds(idx)}
        self.assertTrue(got["fire_truck"]["comp"])          # a fire truck is a truck
        self.assertFalse(got["hot_dog"]["comp"])            # a hot dog is not a dog


class BranchViewTest(unittest.TestCase):
    def test_bottom_up_views_equal_blend(self):
        from qwen import blend
        rng = np.random.default_rng(0)
        W = rng.normal(size=(40, 3, 8)).astype(np.float16)
        Z = RUN.build_tree(RUN.unit(W[:, 1].astype(np.float32)))
        for v, m in zip(RUN.branch_views(W, Z), RUN.members_of(Z, 40)):
            want = blend(W.astype(np.float32), np.array(m), np.full(len(m), 1 / len(m)))
            np.testing.assert_allclose(v, want, atol=1e-5)


class ComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.V = small_vocab()
        cls.res = {}
        for structured in (True, False):
            W = wordnet_states(cls.V["words"], structured=structured)
            NM = fake_names(cls.V, W, structured)
            C = combo_states(cls.V, W, structured)
            band = list(range(-1, 13))
            old = RUN.READ
            cls.res[structured] = RUN.compare(cls.V, W, C, band, NM, ARGS)[0]
            RUN.READ = old

    def test_a_wordnet_geometry_is_seen(self):
        R = self.res[True]
        self.assertGreater(R["layers"][5]["rho"], 0.25)          # first-sense geometry vs best-of-3-senses score
        self.assertLess(abs(R["layers"][0]["rho"]), 0.1)                 # layer -1 is noise here
        self.assertGreater(R["tree_vs_wordnet"]["block"], 0.25)
        self.assertGreater(R["lexname"]["block"], 0.5)
        self.assertGreater(R["node_names"]["all"]["on1"], 0.99)        # LCS names are always on ancestry
        self.assertLess(R["node_names"]["all"]["null_on1"], 0.8)
        self.assertEqual(R["node_names"]["climb"][0], sum(R["node_names"]["climb"]))
        for g in R["category_gain"]:
            if g["n"] > 20:
                self.assertGreater(g["mean"], 0, g)                     # cat-steered compounds beat controls

    def test_random_states_sit_at_chance(self):
        R = self.res[False]
        self.assertLess(max(abs(x["rho"]) for x in R["layers"]), 0.06)
        self.assertLess(abs(R["lexname"]["block"]), 0.03)
        for g in R["category_gain"]:
            if g["n"] > 50:
                self.assertLess(g["ci95"][0], 0.02)


class QwenPathTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import qwen
        cls.lm = qwen.tiny()

    def test_read_batch_equals_one_word_reading(self):
        for w in ("apple", "truck"):
            a = self.lm.track(w)
            b = self.lm.read_batch([[self.lm.token_of(w)]])[0].astype(np.float32)
            np.testing.assert_allclose(a, b, rtol=2e-2, atol=2e-2)

    def test_read_batch_phrase_equals_plain_forward(self):
        import torch
        lm = self.lm
        text = lm.chat("Item: fire truck\n\nWhat is it?")
        ids = lm.enc(text)
        spliced = lm.prefix() + [lm.token_of("fire"), lm.token_of("truck")]
        self.assertEqual(ids[:len(spliced)], spliced)                      # the splice is the real prompt
        with torch.inference_mode():
            hs = lm.model.model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
        j = list(lm.band).index(8)
        want = hs[8 + 1][0, len(spliced) - 1].numpy()
        got = lm.read_batch([[lm.token_of("fire"), lm.token_of("truck")]], keep=[j])[0, 0].astype(np.float32)
        np.testing.assert_allclose(got, want, rtol=2e-2, atol=2e-2)

    def test_batches_mix_lengths(self):
        lm = self.lm
        s = [[lm.token_of("fire")], [lm.token_of("hot"), lm.token_of("dog")], [lm.token_of("fire")]]
        out = lm.read_batch(s, batch=2)
        np.testing.assert_allclose(out[0], out[2])
        self.assertFalse(np.allclose(out[0], out[1]))

    def test_end_to_end_tiny(self):
        with tempfile.TemporaryDirectory() as d:
            a = SimpleNamespace(n=200, pool=150, pairs=200, triples=100, ask_controls=50, ask_random=40,
                                pairs_wn=1500, batch=32, layout="pca", quick=False, no_qwen=False, fresh=True,
                                runs=Path(d), tiny=True)
            RUN.run(a)
            M = json.loads((Path(d) / "map.json").read_text())
            N, K, NC = len(M["words"]["w"]), len(M["tree"]["l"]), len(M["combos"]["t"])
            self.assertEqual(K, N - 1)
            self.assertEqual(len(M["words"]["p"]), 3 * N)
            self.assertEqual(len(M["combos"]["p"]), 3 * NC)
            self.assertEqual(len(M["combos"]["parts"]), 3 * NC)
            self.assertTrue((Path(d) / "report.md").exists())
            a.no_qwen, a.fresh = True, False                                # cached rerun needs no model
            RUN.run(a)


if __name__ == "__main__":
    unittest.main()
