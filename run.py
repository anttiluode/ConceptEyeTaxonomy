"""ConceptEyeTaxonomy: Qwen's own tree of words, named by Qwen, laid next to WordNet's.

    python run.py                     everything (RTX 3060: roughly 10-20 minutes, most of it UMAP)
    python run.py --n 3000 --quick    a smaller map to see it work
    python run.py --no-qwen           redo the analysis and the map from the cached harvest and names

Stages (each cached in runs/):
 1. vocab      the N most used WordNet nouns that are one Qwen token; WordNet's own 2- and 3-word
               nouns whose parts are all in it (fire truck, hot dog); random pairs and triples; and a
               CONTROL for every WordNet compound: the same head after random modifiers
 2. harvest    every word's state at its slot after "Item:" (embedding and blocks 0-12); every combo's
               state at its last word, block READ
 3. tree       Ward clustering of the words at block READ: a binary tree, labels never used
 4. names      every node of the tree written back into Qwen as the blend of its members (ConceptEye's
               view, RakeisuusClaude's write-back) and asked "What kind of thing is the item above?";
               every word asked the same; a share of the combos asked "What is the item above?"
 5. compare    the same tree against WordNet (report.md, report.json)
 6. map        a 3D layout (UMAP, or PCA) of words and combos, written to runs/map.json for index.html
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np

import taxonomy as T

HERE = Path(__file__).parent
RUNS = HERE / "runs"
SEED = 20261213
READ = 8                    # ConceptEye's reading block (inside the write-back band)
TYPES = ["wordnet pair", "control pair", "random pair", "wordnet triple", "control triple", "random triple"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


# ====================================================================== 1. vocab
def build_vocab(lm, a):
    rng = np.random.default_rng(SEED)
    words, ids = T.vocabulary(lm, a.n)
    index = {w: i for i, w in enumerate(words)}
    log(f"vocab: {len(words)} one-token WordNet nouns ({words[:6]} ... {words[-3:]})")
    wnc = T.compounds(index)
    pool = words[:a.pool]
    combos = []

    def add(t, parts, **kw):
        combos.append(dict(t=t, parts=[index[p] for p in parts], **kw))
    for c in wnc:
        k = len(c["parts"])
        add(0 if k == 2 else 3, c["parts"], comp=int(c["comp"]),
            cat=index.get(c["cat"], -1) if c["cat"] else -1, synset=c["synset"])
    for c in T.controls(wnc, pool, rng):
        k = len(c["parts"])
        add(1 if k == 2 else 4, c["parts"], of="_".join(c["of"].split("_")), cat=index[c["cat"]])
    avoid = [c["parts"] for c in wnc]
    for p in T.random_combos(pool, 2, a.pairs, rng, avoid):
        add(2, p)
    for p in T.random_combos(pool, 3, a.triples, rng, avoid):
        add(5, p)
    counts = {TYPES[t]: sum(c["t"] == t for c in combos) for t in range(6)}
    log("combos:", counts)
    V = dict(model=getattr(lm, "name", "Qwen/Qwen3-1.7B"), words=words, ids=ids, combos=combos,
             lex=[T.lexname(w) for w in words], path=[">".join(T.path(w)) for w in words])
    return V


# ====================================================================== 2. harvest
def harvest(lm, V, a):
    band = list(lm.band)
    j = band.index(READ)
    log(f"harvest: {len(V['words'])} words, full band {band[0]}..{band[-1]}")
    W = lm.read_batch([[i] for i in V["ids"]], batch=a.batch)
    seqs = [[V["ids"][p] for p in c["parts"]] for c in V["combos"]]
    log(f"harvest: {len(seqs)} combos at block {READ}")
    C = lm.read_batch(seqs, keep=[j], batch=a.batch)[:, 0]
    return W, C, band


# ====================================================================== 3. tree
def build_tree(X):
    from scipy.cluster.hierarchy import linkage
    return linkage(X.astype(np.float64), method="ward")


def members_of(Z, N):
    """Member lists of every internal node (scipy numbering: leaves 0..N-1, node i is N + i)."""
    mem = []
    for i in range(len(Z)):
        out = []
        for c in (int(Z[i, 0]), int(Z[i, 1])):
            out.extend([c] if c < N else mem[c - N])
        mem.append(out)
    return mem


# ====================================================================== 4. names
def ask_views(lm, views, question, batch, total=None):
    """Write each view [L, d] into the slot and ask. views: an iterable. Returns [[word, prob] x3] each."""
    out, buf = [], []

    def flush():
        lp = lm.ask(np.stack(buf), question, batch=batch)
        out.extend([[[w, round(p, 4)] for w, p in lm.answers(row)] for row in lp])
        buf.clear()
        if (len(out) // batch) % 50 == 0:
            log(f"  {len(out)}/{total or '?'}")
    for v in views:
        buf.append(v)
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    return out


def unblended(T):
    """One word's own state, as a view."""
    for i in range(len(T)):
        yield T[i].astype(np.float32)


def branch_views(W, Z):
    """Every node's view: the mean of its members' states at each layer, rescaled to their mean norm
    (qwen.blend with equal weights), built bottom-up so each word is summed once per merge, not once per
    ancestor."""
    N = len(W)
    S, Q = {}, {}

    def get(c):
        if c < N:
            x = W[c].astype(np.float32)
            return x, np.linalg.norm(x, axis=-1)
        return S.pop(c), Q.pop(c)
    for i in range(len(Z)):
        (sa, qa), (sb, qb) = get(int(Z[i, 0])), get(int(Z[i, 1]))
        s, q, n = sa + sb, qa + qb, Z[i, 3]
        S[N + i], Q[N + i] = s, q
        v = s / n
        yield v * ((q / n) / np.maximum(np.linalg.norm(v, axis=-1), 1e-6))[:, None]


def names(lm, V, W, a):
    from qwen import KIND, NAME
    N = len(V["words"])
    band = list(lm.band)
    X = unit(W[:, band.index(READ)].astype(np.float32) - W[:, band.index(READ)].astype(np.float32).mean(0))
    Z = build_tree(X)
    log(f"names: {len(Z)} tree nodes, KIND")
    nodes = ask_views(lm, branch_views(W, Z), KIND, a.batch, len(Z))
    log(f"names: {N} words, KIND")
    leaves = ask_views(lm, unblended(W), KIND, a.batch, N)
    # combos asked NAME: every WordNet compound, and a share of the controls and random combos
    rng = np.random.default_rng(SEED + 1)
    pick = []
    for t, cap in [(0, None), (3, None), (1, a.ask_controls), (4, a.ask_controls), (2, a.ask_random), (5, a.ask_random // 2)]:
        idx = [i for i, c in enumerate(V["combos"]) if c["t"] == t]
        if cap is not None and len(idx) > cap:
            idx = sorted(rng.choice(idx, cap, replace=False).tolist())
        pick += idx
    log(f"names: {len(pick)} combos, NAME")
    said = {}
    for start in range(0, len(pick), 2048):
        part = pick[start:start + 2048]
        Tc = lm.read_batch([[V["ids"][p] for p in V["combos"][i]["parts"]] for i in part], batch=a.batch)
        ans = ask_views(lm, unblended(Tc), NAME, a.batch, len(part))
        said.update({int(i): s for i, s in zip(part, ans)})
    plain = {"kind": lm.answers(lm.plain(KIND)), "name": lm.answers(lm.plain(NAME))}
    return dict(Z=Z.tolist(), nodes=nodes, leaves=leaves, said={str(k): v for k, v in said.items()},
                plain=plain)


# ====================================================================== 5. compare
def spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).statistic)


def boot(x, rng, n=2000):
    x = np.asarray(x)
    if len(x) < 2:
        return [float("nan")] * 2
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def compare(V, W, C, band, NM, a):
    from scipy.cluster.hierarchy import cophenet, fcluster, linkage
    from sklearn.metrics import adjusted_mutual_info_score as ami
    rng = np.random.default_rng(SEED + 2)
    words, N = V["words"], len(V["words"])
    jR = band.index(READ)
    Xr = W[:, jR].astype(np.float32)
    mu = Xr.mean(0)
    X = unit(Xr - mu)
    Z = np.array(NM["Z"])
    R = {}

    # ---- A. where in Qwen does WordNet's similarity live? (every layer of the band)
    P = rng.integers(0, N, (a.pairs_wn, 2))
    P = P[P[:, 0] != P[:, 1]]
    log(f"compare: WordNet similarity of {len(P)} random word pairs")
    wsim = T.pair_sims(words, P)
    layer = []
    for j, l in enumerate(band):
        Xl = unit(W[:, j].astype(np.float32) - W[:, j].astype(np.float32).mean(0))
        cs = (Xl[P[:, 0]] * Xl[P[:, 1]]).sum(1)
        layer.append(dict(layer=int(l), rho=round(spearman(cs, wsim), 4)))
    R["layers"] = layer
    Z0 = linkage(unit(W[:, 0].astype(np.float32) - W[:, 0].astype(np.float32).mean(0)).astype(np.float64), "ward")

    def coph(Zx):
        c = cophenet(Zx)
        i, j = np.minimum(P[:, 0], P[:, 1]), np.maximum(P[:, 0], P[:, 1])
        k = N * i - i * (i + 1) // 2 + (j - i - 1)
        return spearman(-c[k], wsim)
    R["tree_vs_wordnet"] = dict(block=round(coph(Z), 4), embedding=round(coph(Z0), 4))

    # ---- B. do the tree's branches follow WordNet's top categories?
    lex = V["lex"]
    k = len(set(lex))
    R["lexname"] = dict(k=k, block=round(float(ami(lex, fcluster(Z, k, "maxclust"))), 4),
                        embedding=round(float(ami(lex, fcluster(Z0, k, "maxclust"))), 4))

    # ---- C. Qwen's names for its own nodes vs the members' common WordNet ancestry
    mem = members_of(Z, N)
    common = []
    for i in range(len(Z)):
        ch = [int(Z[i, 0]), int(Z[i, 1])]
        sets = [T.word_ancestry(words[c]) if c < N else common[c - N] for c in ch]
        common.append(sets[0] & sets[1])
    nd = []
    for i, (m, cm) in enumerate(zip(mem, common)):
        lcs = T.deepest(cm)
        top = [w for w, _ in NM["nodes"][i]]
        hit1 = T.names_on(top[0], cm) if top else []
        nd.append(dict(size=len(m), lcs=lcs.lemmas()[0].name() if lcs else "", lcs_depth=T.depth(lcs) if lcs else 0,
                       name=top[0] if top else "", on1=bool(hit1),
                       on3=any(T.names_on(w, cm) for w in top),
                       member=bool(top) and top[0] in {words[x] for x in m},
                       climb=(T.depth(lcs) - max(T.depth(s) for s in hit1)) if hit1 else None))
    bins = [(2, 2), (3, 5), (6, 20), (21, 100), (101, 10 ** 9)]

    def rate(rows, key):
        return round(float(np.mean([r[key] for r in rows])), 4) if rows else float("nan")

    def null_on1(rows, reps=20):
        """Names shuffled among nodes of the same size bin: the rate a name hits by luck."""
        out = []
        for _ in range(reps):
            hits = []
            for lo, hi in bins:
                ix = [i for i, r in enumerate(rows) if lo <= r["size"] <= hi]
                perm = rng.permutation(ix)
                hits += [bool(T.names_on(rows[p]["name"], common_of[i])) for i, p in zip(ix, perm)]
            out.append(np.mean(hits))
        return round(float(np.mean(out)), 4), round(float(np.percentile(out, 95)), 4)
    common_of = common
    table = []
    for lo, hi in bins:
        rows = [r for r in nd if lo <= r["size"] <= hi]
        cl = [r["climb"] for r in rows if r["climb"] is not None]
        table.append(dict(sizes=f"{lo}-{hi}" if hi < 10 ** 9 else f"{lo}+", nodes=len(rows), on1=rate(rows, "on1"),
                          on3=rate(rows, "on3"), member=rate(rows, "member"),
                          climb_median=float(np.median(cl)) if cl else None))
    n_mean, n_95 = null_on1(nd)
    R["node_names"] = dict(all=dict(nodes=len(nd), on1=rate(nd, "on1"), on3=rate(nd, "on3"),
                                    member=rate(nd, "member"), null_on1=n_mean, null_on1_95=n_95),
                           by_size=table,
                           climb=np.bincount([max(0, min(6, r["climb"])) for r in nd if r["climb"] is not None],
                                             minlength=7).tolist())
    lf = []
    for i, w in enumerate(words):
        top = [x for x, _ in NM["leaves"][i]]
        name = next((x for x in top if x != w), "")
        anc = T.word_ancestry(w) - set(T.senses(w))
        lf.append(dict(name=name, on=bool(name and T.names_on(name, anc)), self=bool(top) and top[0] == w))
    perm = rng.permutation(N)
    null = np.mean([bool(lf[p]["name"] and T.names_on(lf[p]["name"], T.word_ancestry(words[i]) - set(T.senses(words[i]))))
                    for i, p in enumerate(perm)])
    R["word_kinds"] = dict(words=N, on_ancestry=rate(lf, "on"), says_itself=rate(lf, "self"),
                           null=round(float(null), 4))

    # ---- D. disagreements: tight in Qwen, far apart in WordNet
    S = X @ X.T
    np.fill_diagonal(S, -1)
    nn = np.argpartition(-S, 5, 1)[:, :5]
    pairs = {}
    for i in range(N):
        for j in nn[i]:
            key = (min(i, int(j)), max(i, int(j)))
            if key not in pairs:
                pairs[key] = float(S[i, j])
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:4000]
    dis = []
    for (i, j), s in top:
        ws = T.word_sim(words[i], words[j])
        if ws < 0.35:
            dis.append(dict(a=words[i], b=words[j], cos=round(s, 3), wordnet=round(ws, 3)))
        if len(dis) >= 40:
            break
    R["disagree_pairs"] = dis
    hz = Z[:, 2]
    tight = [i for i, r in enumerate(nd) if 4 <= r["size"] <= 30 and r["lcs_depth"] <= 3]
    tight = sorted(tight, key=lambda i: hz[i] / np.sqrt(nd[i]["size"]))[:25]
    R["disagree_nodes"] = [dict(node=int(i + N), size=nd[i]["size"], qwen=nd[i]["name"], wordnet=nd[i]["lcs"],
                                members=[words[x] for x in mem[i][:12]]) for i in tight]
    del S

    # ---- E. combos: where does a 2- or 3-word thing land?
    combos = V["combos"]
    Cc = C.astype(np.float32)
    for k in (2, 3):
        rows = [i for i, c in enumerate(combos) if len(c["parts"]) == k]
        rnd = [i for i in rows if combos[i]["t"] in (2, 5)]
        Cc[rows] -= Cc[rnd].mean(0) if rnd else Cc[rows].mean(0)
    Cu = unit(Cc)
    head = np.array([c["parts"][-1] for c in combos])
    head_sim = (Cu * X[head]).sum(1)
    mod_sim = np.array([np.mean([Cu[i] @ X[p] for p in c["parts"][:-1]]) for i, c in enumerate(combos)])
    nov = np.zeros(len(combos), np.float32)
    for i, c in enumerate(combos):
        Pm = X[c["parts"]].T
        coef, *_ = np.linalg.lstsq(Pm, Cu[i], rcond=None)
        nov[i] = 1 - float(np.sum((Pm @ coef) ** 2))
    near = np.zeros((len(combos), 3), np.int32)
    rank_c = np.full(len(combos), -1)
    cats = np.array([c.get("cat", -1) for c in combos])
    for s in range(0, len(combos), 4096):
        Sm = Cu[s:s + 4096] @ X.T
        for r, c in enumerate(combos[s:s + 4096]):
            Sm[r, c["parts"]] = -9
        top = np.argpartition(-Sm, 3, 1)[:, :3]
        order = np.argsort(-np.take_along_axis(Sm, top, 1), 1)
        near[s:s + 4096] = np.take_along_axis(top, order, 1)
        has = np.where(cats[s:s + 4096] >= 0)[0]
        if len(has):
            cv = Sm[has, cats[s:s + 4096][has]]
            rank_c[s + has] = (Sm[has] > cv[:, None]).sum(1)
    stats = []
    for t in range(6):
        ix = [i for i, c in enumerate(combos) if c["t"] == t]
        if ix:
            stats.append(dict(type=TYPES[t], n=len(ix), head=round(float(head_sim[ix].mean()), 4),
                              modifier=round(float(mod_sim[ix].mean()), 4), novelty=round(float(nov[ix].mean()), 4)))
    R["combos"] = stats

    # category gain: does the modifier move the head toward WordNet's category for the compound?
    # (hot dog vs lantern dog, both measured against "sandwich" / "food")
    gain = np.full(len(combos), np.nan, np.float32)
    for i, c in enumerate(combos):
        if c.get("cat", -1) >= 0:
            gain[i] = Cu[i] @ X[c["cat"]] - X[c["parts"][-1]] @ X[c["cat"]]
    by_name = {"_".join(words[p] for p in c["parts"]): i for i, c in enumerate(combos) if c["t"] in (0, 3)}
    paired = {}
    for i, c in enumerate(combos):
        if c["t"] in (1, 4):
            j = by_name.get(c["of"])
            if j is not None and not np.isnan(gain[j]):
                paired.setdefault((len(c["parts"]), combos[j]["comp"]), []).append(float(gain[j] - gain[i]))
    cg = []
    for (k, comp), d in sorted(paired.items()):
        d = np.array(d)
        cg.append(dict(words=k, wordnet_says="compositional" if comp else "not compositional", n=len(d),
                       mean=round(float(d.mean()), 4), ci95=[round(x, 4) for x in boot(d, rng)],
                       share_positive=round(float((d > 0).mean()), 4)))
    R["category_gain"] = cg
    rk = []
    for t in (0, 1, 3, 4):
        ix = [i for i, c in enumerate(combos) if c["t"] == t and rank_c[i] >= 0]
        if ix:
            rk.append(dict(type=TYPES[t], n=len(ix), median_rank=float(np.median(rank_c[ix])),
                           top10=round(float(np.mean(rank_c[ix] < 10)), 4)))
    R["category_rank"] = rk

    # what Qwen says a combo is
    said = {int(k): v for k, v in NM["said"].items()}
    sa = []
    for t in range(6):
        ix = [i for i in said if combos[i]["t"] == t]
        if not ix:
            continue
        cnt = dict(head=0, modifier=0, wordnet_ancestry=0, other=0)
        for i in ix:
            c = combos[i]
            w = said[i][0][0] if said[i] else ""
            parts = [words[p] for p in c["parts"]]
            if w == parts[-1]:
                cnt["head"] += 1
            elif w in parts[:-1]:
                cnt["modifier"] += 1
            elif c.get("synset") and T.names_on(w, T.ancestors(T.wn.synset(c["synset"]))):
                cnt["wordnet_ancestry"] += 1
            else:
                cnt["other"] += 1
        sa.append(dict(type=TYPES[t], n=len(ix), **{k2: round(v / len(ix), 4) for k2, v in cnt.items()}))
    R["combo_names"] = sa
    ex = []
    for i in said:
        c = combos[i]
        if c["t"] in (0, 3) and said[i]:
            ex.append(dict(combo=" ".join(words[p] for p in c["parts"]), comp=c["comp"], said=said[i][0][0],
                           near=[words[x] for x in near[i]], novelty=round(float(nov[i]), 3)))
    ex = sorted(ex, key=lambda e: -e["novelty"])
    R["combo_examples"] = dict(most_novel=ex[:30], least_novel=ex[-15:])
    D = dict(nodes=nd, leaves=lf, head_sim=head_sim, mod_sim=mod_sim, nov=nov, near=near, gain=gain, X=X, Cu=Cu)
    return R, D


# ====================================================================== 6. map
def layout(X, Cu, how):
    if how == "umap":
        try:
            import umap
            log("map: UMAP 3D (fit on words, then place the combos)")
            u = umap.UMAP(n_components=3, metric="cosine", n_neighbors=15, min_dist=0.3, random_state=SEED)
            pw = u.fit_transform(X)
            pc = u.transform(Cu) if len(Cu) else np.zeros((0, 3))
            return pw, pc, "umap"
        except ImportError:
            log("map: umap-learn not installed, using PCA")
    from sklearn.decomposition import PCA
    p = PCA(3, random_state=SEED).fit(X)
    return p.transform(X), p.transform(Cu) if len(Cu) else np.zeros((0, 3)), "pca"


def export(V, NM, R, D, how, out):
    pw, pc, how = layout(D["X"], D["Cu"], how)
    c0 = pw.mean(0)
    sc = 100.0 / np.percentile(np.linalg.norm(pw - c0, axis=1), 95)
    pw, pc = (pw - c0) * sc, (pc - c0) * sc
    r1 = lambda a: [round(float(x), 1) for x in np.asarray(a).ravel()]
    lexes = sorted(set(V["lex"]))
    Z = np.array(NM["Z"])
    combos = V["combos"]
    said = NM["said"]
    M = dict(
        meta=dict(model=V["model"], block=READ, layout=how, words=len(V["words"]), combos=len(combos),
                  types=TYPES, plain=NM["plain"], made=time.strftime("%Y-%m-%d")),
        lex=lexes,
        words=dict(w=V["words"], lex=[lexes.index(x) for x in V["lex"]], p=r1(pw),
                   kind=[x[0][0] if x else "" for x in NM["leaves"]], path=V["path"]),
        tree=dict(l=Z[:, 0].astype(int).tolist(), r=Z[:, 1].astype(int).tolist(),
                  h=[round(float(x), 4) for x in Z[:, 2]], n=Z[:, 3].astype(int).tolist(),
                  name=["|".join(w for w, _ in x) for x in NM["nodes"]],
                  lcs=[r["lcs"] for r in D["nodes"]],
                  agree=[2 if r["on1"] else 1 if r["on3"] else 0 for r in D["nodes"]]),
        combos=dict(t=[c["t"] for c in combos],
                    parts=[x for c in combos for x in (c["parts"] + [-1] * (3 - len(c["parts"])))],
                    p=r1(pc), near=D["near"][:, 0].astype(int).tolist(),
                    said=[said[str(i)][0][0] if str(i) in said and said[str(i)] else "" for i in range(len(combos))],
                    nov=[round(float(x), 2) for x in D["nov"]],
                    comp=[c.get("comp", -1) for c in combos],
                    cat=[c.get("cat", -1) for c in combos]),
        report=R)
    out.write_text(json.dumps(M, separators=(",", ":")))
    log(f"map: wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


# ====================================================================== report
def report_md(R, V, NM):
    L = ["# ConceptEyeTaxonomy: report", "",
         f"Model {V['model']}, reading block {READ}. {len(V['words'])} words, {len(V['combos'])} combos "
         f"({', '.join(f'{x['n']} {x['type']}s' for x in R['combos'])}).", "",
         "## Where WordNet lives in Qwen", "",
         "Spearman correlation between the cosine similarity of two words' states and their WordNet "
         "similarity (best Wu-Palmer over their first 3 noun senses), over random word pairs, layer by layer "
         "(-1 = the input embedding).", "", "|Layer|" + "|".join(str(x["layer"]) for x in R["layers"]) + "|",
         "|---|" + "|".join("---:" for _ in R["layers"]) + "|",
         "|rho|" + "|".join(f"{x['rho']:.3f}" for x in R["layers"]) + "|", "",
         f"The tree itself (cophenetic, the height at which two words join) vs WordNet: block {READ} "
         f"{R['tree_vs_wordnet']['block']:.3f}, embedding {R['tree_vs_wordnet']['embedding']:.3f}.", "",
         f"Branches vs WordNet's {R['lexname']['k']} top noun categories (adjusted mutual information, tree cut "
         f"into as many branches): block {READ} {R['lexname']['block']:.3f}, embedding {R['lexname']['embedding']:.3f} "
         "(0 = chance, 1 = the same partition).", "",
         "## Qwen names its own branches", "",
         "Every node of the tree written back into Qwen as the blend of its members and asked what kind "
         "of thing it is. *On ancestry*: Qwen's word names a WordNet synset that is an ancestor (or the LCS) "
         "of every member. *Null*: the same names shuffled among nodes of the same size.", "",
         "|Node size|Nodes|On ancestry (top 1)|On ancestry (top 3)|Names a member|Median levels above LCS|",
         "|---|---:|---:|---:|---:|---:|"]
    for r in R["node_names"]["by_size"]:
        L.append(f"|{r['sizes']}|{r['nodes']}|{r['on1']:.2f}|{r['on3']:.2f}|{r['member']:.2f}|"
                 f"{r['climb_median'] if r['climb_median'] is not None else '–'}|")
    a = R["node_names"]["all"]
    L += ["", f"All nodes: on ancestry {a['on1']:.3f} (top 3: {a['on3']:.3f}); shuffled names {a['null_on1']:.3f} "
          f"(95th percentile {a['null_on1_95']:.3f}).",
          f"Levels above the LCS for the hits (0, 1, 2, ... 6+): {R['node_names']['climb']}.", "",
          f"Every word asked the same of itself: names a WordNet ancestor {R['word_kinds']['on_ancestry']:.3f} "
          f"(shuffled {R['word_kinds']['null']:.3f}); answers with the word itself {R['word_kinds']['says_itself']:.3f}.",
          f"The untouched slot (\"thing\") says: kind {NM['plain']['kind']}, name {NM['plain']['name']}.", "",
          "## Combos", "",
          "State at the last word of the phrase, centred by the random combos of the same length. "
          "*Head/modifier*: cosine to the last word / the others. *Novelty*: share of the state outside the "
          "span of its words.", "", "|Type|n|Head|Modifier|Novelty|", "|---|---:|---:|---:|---:|"]
    L += [f"|{x['type']}|{x['n']}|{x['head']:.3f}|{x['modifier']:.3f}|{x['novelty']:.3f}|" for x in R["combos"]]
    L += ["", "### Does the modifier steer toward WordNet's category?", "",
          "Category gain = cos(compound, category word) - cos(head, category word), the category word being "
          "a lemma 1-3 hypernym steps above the compound in WordNet (hot dog: *sandwich*). Each WordNet compound "
          "minus its control (same head, random modifiers). Positive: the real modifier moves the head toward "
          "WordNet's answer more than a random one.", "",
          "|Words|WordNet says|n|Mean (real - control)|95% CI|Share > 0|", "|---:|---|---:|---:|---|---:|"]
    L += [f"|{x['words']}|{x['wordnet_says']}|{x['n']}|{x['mean']:.4f}|[{x['ci95'][0]:.4f}, {x['ci95'][1]:.4f}]|"
          f"{x['share_positive']:.2f}|" for x in R["category_gain"]]
    L += ["", "Rank of the category word among all words, by closeness to the compound (0 = nearest):", "",
          "|Type|n|Median rank|In top 10|", "|---|---:|---:|---:|"]
    L += [f"|{x['type']}|{x['n']}|{x['median_rank']:.0f}|{x['top10']:.2f}|" for x in R["category_rank"]]
    L += ["", "### What Qwen says a combo is", "",
          "The phrase's last-word state written into the single slot, asked *What is the item above?*", "",
          "|Type|n|Says the head|Says a modifier|Names a WordNet ancestor|Other|", "|---|---:|---:|---:|---:|---:|"]
    L += [f"|{x['type']}|{x['n']}|{x['head']:.2f}|{x['modifier']:.2f}|{x['wordnet_ancestry']:.2f}|{x['other']:.2f}|"
          for x in R["combo_names"]]
    L += ["", "Most novel WordNet compounds (furthest outside their words' span):", "",
          "|Compound|WordNet: compositional|Qwen says|Lands near|Novelty|", "|---|---|---|---|---:|"]
    L += [f"|{e['combo']}|{'yes' if e['comp'] else 'no'}|{e['said']}|{', '.join(e['near'])}|{e['novelty']:.3f}|"
          for e in R["combo_examples"]["most_novel"]]
    L += ["", "## Where Qwen and WordNet disagree", "", "Nearest neighbours in Qwen that WordNet keeps apart:", "",
          "|Word|Word|Cosine|WordNet|", "|---|---|---:|---:|"]
    L += [f"|{d['a']}|{d['b']}|{d['cos']:.3f}|{d['wordnet']:.3f}|" for d in R["disagree_pairs"][:25]]
    L += ["", "Tight branches whose members share only a top-level WordNet ancestor:", "",
          "|Size|Qwen calls it|WordNet LCS|Members|", "|---:|---|---|---|"]
    L += [f"|{d['size']}|{d['qwen']}|{d['wordnet']}|{', '.join(d['members'])}|" for d in R["disagree_nodes"]]
    return "\n".join(L) + "\n"


# ====================================================================== main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=8000, help="words on the map")
    p.add_argument("--pool", type=int, default=3000, help="random combos draw from the n most used words")
    p.add_argument("--pairs", type=int, default=20000)
    p.add_argument("--triples", type=int, default=10000)
    p.add_argument("--ask-controls", type=int, default=4000)
    p.add_argument("--ask-random", type=int, default=3000)
    p.add_argument("--pairs-wn", type=int, default=30000, help="random word pairs for the WordNet correlations")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--layout", choices=["umap", "pca"], default="umap")
    p.add_argument("--quick", action="store_true", help="fewer combos and pairs")
    p.add_argument("--no-qwen", action="store_true", help="use the cached harvest and names")
    p.add_argument("--fresh", action="store_true", help="ignore every cache")
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--tiny", action="store_true", help="a tiny random Qwen (tests only)")
    a = p.parse_args()
    if a.quick:
        a.pairs, a.triples, a.ask_controls, a.ask_random, a.pairs_wn = 3000, 1500, 800, 500, 8000
    run(a)


def run(a):
    a.runs.mkdir(parents=True, exist_ok=True)
    fv, fw, fc, fn = (a.runs / x for x in ("vocab.json", "words.npy", "combos.npy", "names.json"))
    fresh = a.fresh
    lm = None

    def model():
        nonlocal lm
        if lm is None:
            if a.no_qwen:
                raise SystemExit("--no-qwen but a cache is missing; run without it first")
            import qwen
            lm = qwen.tiny() if a.tiny else qwen.Lm()
            if a.tiny:
                lm.name = "tiny random Qwen3 (test)"
        return lm
    if fresh or not fv.exists():
        V = build_vocab(model(), a)
        fv.write_text(json.dumps(V))
        fresh = True
    V = json.loads(fv.read_text())
    if fresh or not fw.exists() or not fc.exists():
        W, C, band = harvest(model(), V, a)
        np.save(fw, W)
        np.save(fc, C)
        V["band"] = band
        fv.write_text(json.dumps(V))
        fresh = True
    W, C = np.load(fw), np.load(fc)
    band = V["band"]
    if fresh or not fn.exists():
        NM = names(model(), V, W, a)
        fn.write_text(json.dumps(NM))
    NM = json.loads(fn.read_text())
    R, D = compare(V, W, C, band, NM, a)
    (a.runs / "report.json").write_text(json.dumps(R, indent=1))
    (a.runs / "report.md").write_text(report_md(R, V, NM))
    log(f"wrote {a.runs / 'report.md'}")
    export(V, NM, R, D, a.layout, a.runs / "map.json")
    return R


if __name__ == "__main__":
    main()
