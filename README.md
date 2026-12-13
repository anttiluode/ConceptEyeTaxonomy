# ConceptEyeTaxonomy

![pic](pic.png)

Qwen's own tree of words, named by Qwen, laid next to WordNet's — and tens of thousands of two- and
three-word combos dropped into the same space, so you can fly through it in 3D and see where *hot dog*
lands compared with *fire truck*.

Grown out of [ConceptEye](https://github.com/anttiluode/ConceptEye). ConceptEye's first test showed that
its flying loop was a clock, and that the parts that did something were the **aperture** (a view that
holds *n* things at once) and the **write-back** (put that view into Qwen and ask what it holds). It also
saw Qwen, shown a blend, often answer one level up: vegetables → *plant*, drinks → *liquid*. Here those two
parts are turned on a whole vocabulary. Every branch of the tree is one of the eye's views, and Qwen
names it.

## What it does (`run.py`)

1. **Words.** The 8,000 most used WordNet nouns that are one Qwen3-1.7B token in `Item: <word>`.
2. **Combos.** WordNet's own 2- and 3-word nouns whose words are all in the vocabulary (*fire truck*,
   *hot dog*, *golden retriever*, about 10,000), each marked as WordNet sees it: **compositional** if its
   last word is among its hypernyms (a fire truck is a truck) or **not** (a hot dog is not a dog). For each
   one a **control**: the same last word after random modifiers (*lantern dog*). Then 20,000 random pairs
   and 10,000 random triples. About 50,000 in all.
3. **Reading.** Each word's state at its slot after `Item:` (embedding and blocks 0–12); each combo's
   state at its last word, block 8. Only the prefix runs (the model is causal), so this is fast.
4. **Tree.** Ward clustering of the words at block 8. No labels.
5. **Names.** Every branch written back into Qwen as the blend of its members (ConceptEye's write-back,
   from RakeisuusClaude's Gate 3) and asked *What kind of thing is the item above?*. Every word is asked the
   same. A share of the combos (all WordNet ones, 4,000 controls, 4,500 random) are asked *What is the item
   above?*
6. **Compare** with WordNet → `runs/report.md`, `runs/report.json`.
7. **Map.** UMAP to 3D → `runs/map.json`, which `index.html` draws.

## The viewer (`index.html`)

- **Cloud**: words where UMAP puts them. **Tree**: the same words on a sphere, the tree's branches
  running inward to the root by merge height. The button morphs one into the other.
- Branches are drawn as lines, named in gold where Qwen's name is a WordNet ancestor of every member,
  coral where it is not. Two sliders: which branches are drawn, which are named.
- Words coloured by WordNet's top category (noun.animal, noun.artifact, ...) or by Qwen's own branch,
  cut into as many. Switching between the two shows where they agree.
- Combos as fainter points, by kind, switchable per kind, or coloured by the word they land nearest to.
- Click a word: its chain of Qwen branches upward, beside WordNet's hypernyms upward; its branch; its
  WordNet compounds. Click a branch: Qwen's three answers, WordNet's lowest common ancestor, members.
  Click a combo: lines to its words, what Qwen says it is, where it lands.
- Search, W A S D Q E to fly, Esc to let go. Links like `#w=dog`, `#c=hot dog` open straight onto a
  selection.

## Run it

PowerShell, with a CUDA PyTorch environment:

```powershell
cd D:\anttiluode
git clone https://github.com/anttiluode/ConceptEyeTaxonomy.git
cd ConceptEyeTaxonomy
python3.13 -m pip install -r requirements.txt
python3.13 run.py                 # downloads WordNet once; then about 10-20 minutes, UMAP is the slow part
python3.13 -m http.server         # open http://localhost:8000
```

- `python3.13 run.py --n 3000 --quick` gives a smaller map in a few minutes.
- `python3.13 run.py --no-qwen` redoes the analysis and the map from the cache (no model).
- `--layout pca` skips UMAP.
- Offline checks (a tiny random Qwen stands in, WordNet is real): `python3.13 -m unittest -v`.

Push `runs/map.json`, `runs/report.md`, `runs/report.json` (and `runs/vocab.json`, `runs/names.json` if you
want others to rerun the analysis). `words.npy` and `combos.npy` stay local. With GitHub Pages on, the map
is then online.

## What is measured, fixed before any Qwen run

Fixed: Qwen3-1.7B at ConceptEye's revision, block 8, the write-back band (embedding to block 12), 8,000
words, 3 senses per word for WordNet similarity, seed 20261213, every count above.

| Question | Measure | Chance level from |
|---|---|---|
| Where in Qwen does WordNet's similarity live? | Spearman, cosine vs WordNet similarity (best Wu-Palmer over 3 senses), 30,000 random pairs, every layer | random states: 0 (tests) |
| Does the tree follow WordNet? | cophenetic Spearman; branches vs WordNet's 26 top categories (adjusted mutual information) | the same tree built on the input embedding; AMI 0 |
| Does Qwen name its branches as WordNet would? | Qwen's top word names a synset on every member's WordNet ancestry, by branch size | the names shuffled among branches of the same size |
| How far up does Qwen name? | levels between WordNet's lowest common ancestor and the synset Qwen named | ConceptEye saw one level up |
| Does the modifier steer? | cos(compound, category) − cos(head, category), WordNet compound minus its control, split by compositional / not | the control (same head, random modifier) |
| What does Qwen say a combo is? | the head, a modifier, a WordNet ancestor, other | controls and random combos |

How to read the last two: a hot dog's state at *dog* (block 8) already knows *hot* came before it. If it
sits nearer to *sandwich* than *lantern dog* does, the modifier moved it toward what WordNet says a hot dog
is. The non-compositional compounds are where that would mean most.

The tests build states from WordNet itself (a word = the sum of its ancestors' random vectors) and check
that every measure comes out high there and at chance on random states, so a number in the report means
what its row says.

## How this differs from word clouds and the usual ways of looking

- A **word cloud** has no geometry at all: size is frequency, position is packing.
- The usual **latent-space map** (TensorBoard's Embedding Projector, t-SNE or UMAP plots of word2vec or an
  LLM's input embeddings) puts points near each other and leaves the reading to you. The groups have no
  names unless someone labels them.

What is different here:
1. **Mid-layer states, not input embeddings.** Each word is read where Qwen has worked on it (block 8).
   The report's layer curve shows whether that matters for WordNet's structure.
2. **The model names its own groups.** Each branch's blend is written back into Qwen and Qwen says what
   kind of thing it is. That is a Patchscope (Ghandeharioun et al., 2024) applied to every node of a tree.
3. **Checked against a real taxonomy, with chance levels.** WordNet's lowest common ancestor for every
   branch, and whether Qwen's name is on it.
4. **Composed things in the same space,** with WordNet saying which compounds are compositional and a
   same-head control for each.

Known relatives: hierarchical structure in LLM states measured against WordNet (Park, Choe, Jiang and
Veitch, *The Geometry of Categorical and Hierarchical Concepts in Large Language Models*, 2024); noun-compound
compositionality from vectors (Reddy, McCarthy and Manandhar, 2011; Garcia et al., 2021, on idiomaticity
in transformer states); Patchscopes and SelfIE for having a model read out a hidden state. What we have not
seen, as far as we know, is the combination: a model-named tree over a model's own word states, scored
against WordNet, with tens of thousands of compounds and controls in one map you can fly through.

## Status

Code only. Tested offline: with a tiny random Qwen (every measure at chance, the whole pipeline runs and
writes a map) and with WordNet-built states (every measure high). No Qwen3-1.7B numbers yet; the report is
written by the first real run.

## Files

- `run.py`: the pipeline, the comparison and the report
- `taxonomy.py`: WordNet: vocabulary, senses, ancestry, similarity, compounds, combos and controls
- `qwen.py`: ConceptEye's reading and write-back, plus batched phrase reading and open answers
- `index.html`: the 3D viewer (three.js)
- `test_taxonomy.py`: offline checks
