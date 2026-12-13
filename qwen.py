"""Frozen Qwen3-1.7B: read a word's (or a phrase's) hidden states, and write a view back in and ask what
it holds. Copied from ConceptEye's qwen.py; added here: batched reading of whole word sequences
(read_batch), the token id of a one-token word (token_of), and open answers (answers).

The write-back is RakeisuusClaude's Gate 3 (Nov 24): put a state into the neutral slot of
"Item: thing" at the embedding and after every block up to 12 (band -1..12, the band its Gate C chose
on training words), then ask an open question that names no category. There a family's average made
Qwen name the family for 7 of 8 families; one member alone did it for 2 of 8.

Two questions are asked of every view:
    KIND  "What kind of thing is the item above? Answer with one word."   (Gate 3's question)
    NAME  "What is the item above? Answer with one word."                   (which individual?)
Every answer is scored against the same question asked of the untouched slot ("thing"), so a word
Qwen likes to say anyway gets no credit.
"""

import re
import numpy as np

MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
BAND = (-1, 12)
USER = "Item: {w}\n\n{q}"
KIND = "What kind of thing is the item above? Answer with one word."
NAME = "What is the item above? Answer with one word."
PREFIX = "Answer:"
NEUTRAL = ("thing", "something", "stuff")


def _hs(out):
    return out[0] if isinstance(out, (tuple, list)) else out


class Lm:
    def __init__(self, model=None, tok=None, device=None):
        import torch
        self.t = torch
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
            model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=dtype)
        self.dev = device or "cpu"
        self.model, self.tok = model.to(self.dev).eval(), tok
        self.layers = model.model.layers
        self.band = range(BAND[0], min(BAND[1], len(self.layers) - 1) + 1)
        self.neutral = next((w for w in NEUTRAL if self.slot(w)[1] is not None), None)
        if self.neutral is None:
            raise SystemExit("STOP: no single-token neutral slot")

    # ------------------------------------------------------------ prompts
    def enc(self, text):
        return list(self.tok.encode(text, add_special_tokens=False))

    def chat(self, user):
        if hasattr(self.tok, "apply_chat_template") and getattr(self.tok, "chat_template", None):
            msgs = [{"role": "user", "content": user}]
            try:
                text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
            except TypeError:
                text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return text + PREFIX
        return user + "\n" + PREFIX

    def slot(self, word, q=KIND):
        """Token ids of the prompt, and the word's position if the word is one token there."""
        text = self.chat(USER.format(w=word, q=q))
        at = text.index("Item: " + word) + len("Item:")
        before, upto = self.enc(text[:at]), self.enc(text[:at + 1 + len(word)])
        ids = self.enc(text)
        ok = (len(upto) == len(before) + 1 and upto[:-1] == before and ids[:len(upto)] == upto)
        return ids, (len(before) if ok else None)

    def word_ids(self, word):
        out = set()
        for w in {word, word.lower(), word.capitalize()}:
            for s in (" " + w, w):
                ids = self.enc(s)
                if len(ids) == 1:
                    out.add(int(ids[0]))
        return sorted(out)

    # ------------------------------------------------------------ reading
    def track(self, word):
        """The word's state at its own position: embedding and every block in the band, [len(band), d]."""
        t = self.t
        ids, pos = self.slot(word)
        assert pos is not None, word
        store = {}
        hooks = [self.layers[0].register_forward_pre_hook(
            lambda m, a, k: store.__setitem__(-1, (a[0] if a else k["hidden_states"])[0, pos].float().cpu()),
            with_kwargs=True)]
        hooks += [self.layers[l].register_forward_hook(
            lambda m, i, o, l=l: store.__setitem__(l, _hs(o)[0, pos].float().cpu())) for l in self.band if l >= 0]
        try:
            with t.inference_mode():
                self.model.model(input_ids=t.tensor([ids], device=self.dev))
        finally:
            for h in hooks:
                h.remove()
        return t.stack([store[l] for l in self.band]).numpy()

    # ------------------------------------------------------------ writing back
    def ask(self, tracks, question, batch=32, reduce=None):
        """Clamp each track [len(band), d] into the neutral slot. Returns next-token log-probs [n, V],
        or, with reduce, the concatenated reduce(log_probs_batch) lists (keeps memory small)."""
        t = self.t
        ids, pos = self.slot(self.neutral, question)
        dt = next(self.model.parameters()).dtype
        x0 = t.tensor([ids], device=self.dev)
        outs = []
        for start in range(0, len(tracks), batch):
            V = t.as_tensor(np.asarray(tracks[start:start + batch]), device=self.dev, dtype=dt)
            hooks = []

            def pre(m, a, k, V=V):
                h = (a[0] if a else k["hidden_states"]).clone()
                h[:, pos] = V[:, 0]
                if a:
                    return (h,) + tuple(a[1:]), k
                k["hidden_states"] = h
                return a, k
            hooks.append(self.layers[0].register_forward_pre_hook(pre, with_kwargs=True))
            for j, l in enumerate(self.band):
                if l < 0:
                    continue

                def post(m, i, o, j=j, V=V):
                    h = _hs(o).clone()
                    h[:, pos] = V[:, j]
                    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
                hooks.append(self.layers[l].register_forward_hook(post))
            try:
                with t.inference_mode():
                    x = x0.expand(len(V), -1)
                    h = self.model.model(input_ids=x).last_hidden_state[:, -1]
                    lp = t.log_softmax(self.model.lm_head(h).float(), -1).cpu().numpy()
            finally:
                for hk in hooks:
                    hk.remove()
            outs.extend(reduce(lp) if reduce else [lp])
        return outs if reduce else np.concatenate(outs)

    def plain(self, question):
        """Log-probs for the untouched neutral slot: the calibration baseline."""
        t = self.t
        ids, _ = self.slot(self.neutral, question)
        with t.inference_mode():
            h = self.model.model(input_ids=t.tensor([ids], device=self.dev)).last_hidden_state[:, -1]
            return t.log_softmax(self.model.lm_head(h).float(), -1).cpu().numpy()[0]

    def decode(self, i):
        return self.tok.decode([int(i)])

    # ------------------------------------------------------------ added for ConceptEyeTaxonomy
    def prefix(self):
        """Token ids of the prompt up to and including "Item:" (the same for every word)."""
        if not hasattr(self, "_prefix"):
            text = self.chat(USER.format(w=self.neutral, q=KIND))
            self._prefix = self.enc(text[:text.index("Item: " + self.neutral) + len("Item:")])
        return self._prefix

    def token_of(self, word):
        """The id of word where it stands in "Item: <word>", or None if it is not one token there."""
        ids, pos = self.slot(word)
        return None if pos is None else int(ids[pos])

    def read_batch(self, seqs, keep=None, batch=128):
        """States at the LAST word of each sequence of one-token word ids, after "Item:".

        "Item: fire truck" is the prompt prefix + [tok(fire), tok(truck)]. The model is causal, so the
        state at the last word does not depend on the question that follows it and only the prefix is
        run. Sequences of equal length are batched. keep: indices into the band to keep (default all).
        Returns float16 [n, len(keep), d]."""
        t = self.t
        pre = self.prefix()
        keep = list(range(len(self.band))) if keep is None else list(keep)
        d = self.model.config.hidden_size
        out = np.zeros((len(seqs), len(keep), d), np.float16)
        by_len = {}
        for i, s in enumerate(seqs):
            by_len.setdefault(len(s), []).append(i)
        for L, rows in by_len.items():
            for start in range(0, len(rows), batch):
                part = rows[start:start + batch]
                x = t.tensor([pre + list(seqs[i]) for i in part], device=self.dev)
                store = {}
                hooks = [self.layers[0].register_forward_pre_hook(
                    lambda m, a, k: store.__setitem__(-1, (a[0] if a else k["hidden_states"])[:, -1].float().cpu()),
                    with_kwargs=True)]
                hooks += [self.layers[l].register_forward_hook(
                    lambda m, i, o, l=l: store.__setitem__(l, _hs(o)[:, -1].float().cpu()))
                    for l in self.band if l >= 0]
                try:
                    with t.inference_mode():
                        self.model.model(input_ids=x)
                finally:
                    for h in hooks:
                        h.remove()
                band = list(self.band)
                out[part] = t.stack([store[band[j]] for j in keep], 1).numpy().astype(np.float16)
        return out

    def wordy(self):
        """Ids of tokens that are a plain word (letters only, any leading space), and their words."""
        if not hasattr(self, "_wordy"):
            V = self.model.config.vocab_size
            ids, words = [], []
            for i in range(V):
                s = self.decode(i).strip().lower()
                if re.fullmatch(r"[a-z]{2,}", s) or re.fullmatch(r"t[0-9]+", s):   # t123: the tiny test model
                    ids.append(i)
                    words.append(s)
            self._wordy = (np.array(ids), words)
        return self._wordy

    def answers(self, lp, k=3):
        """Qwen's top k one-word answers from next-token log-probs [V]: [(word, prob)], case and leading
        space merged."""
        ids, words = self.wordy()
        p = np.exp(lp[ids])
        top = np.argsort(-p)[:8 * k]
        acc = {}
        for j in top:
            acc[words[j]] = acc.get(words[j], 0.0) + float(p[j])
        return sorted(acc.items(), key=lambda x: -x[1])[:k]


def blend(T, idx, w):
    """A view written as hidden states: the weighted mean of the items' tracks at every layer, rescaled
    to the weighted mean of their norms (averaging shrinks length; Rakeisuus' norm-matched rows)."""
    sub = T[idx]                                           # [n, L, d]
    v = np.einsum("n,nld->ld", w, sub)
    target = np.einsum("n,nl->l", w, np.linalg.norm(sub, axis=-1))
    return v * (target / np.maximum(np.linalg.norm(v, axis=-1), 1e-6))[:, None]


def tiny(vocab=4000, hidden=64, layers=16, seed=0):
    """A random tiny Qwen3 with a word-hash tokenizer, so every code path runs without the real model."""
    import torch
    import zlib
    from transformers import Qwen3Config, Qwen3ForCausalLM

    class Tok:
        def encode(self, text, add_special_tokens=False):
            out = []
            for i, piece in enumerate(text.replace("\n", " \n ").split(" ")):
                if piece:
                    out.append(1 + zlib.crc32(((" " if i else "") + piece).encode()) % (vocab - 1))
            return out

        def decode(self, ids):
            return "".join(f" t{int(i)}" for i in ids)

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=hidden // 4)
    return Lm(Qwen3ForCausalLM(cfg), Tok(), "cpu")
