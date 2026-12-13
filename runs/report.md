# ConceptEyeTaxonomy: report

Model Qwen/Qwen3-1.7B, reading block 8. 8000 words, 59214 combos (14822 wordnet pairs, 13458 control pairs, 20000 random pairs, 534 wordnet triples, 400 control triples, 10000 random triples).

## Where WordNet lives in Qwen

Spearman correlation between the cosine similarity of two words' states and their WordNet similarity (best Wu-Palmer over their first 3 noun senses), over random word pairs, layer by layer (-1 = the input embedding).

|Layer|-1|0|1|2|3|4|5|6|7|8|9|10|11|12|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|rho|0.100|0.125|0.118|0.122|0.136|0.164|0.157|0.161|0.164|0.174|0.161|0.165|0.170|0.180|

The tree itself (cophenetic, the height at which two words join) vs WordNet: block 8 0.051, embedding 0.049.

Branches vs WordNet's 26 top noun categories (adjusted mutual information, tree cut into as many branches): block 8 0.175, embedding 0.120 (0 = chance, 1 = the same partition).

## Qwen names its own branches

Every node of the tree written back into Qwen as the blend of its members and asked what kind of thing it is. *On ancestry*: Qwen's word names a WordNet synset that is an ancestor (or the LCS) of every member. *Null*: the same names shuffled among nodes of the same size.

|Node size|Nodes|On ancestry (top 1)|On ancestry (top 3)|Names a member|Median levels above LCS|
|---|---:|---:|---:|---:|---:|
|2-2|3370|0.25|0.56|0.05|2.0|
|3-5|2424|0.18|0.44|0.05|2.0|
|6-20|1604|0.09|0.27|0.06|1.0|
|21-100|479|0.02|0.14|0.08|0.5|
|101+|122|0.00|0.17|0.17|–|

All nodes: on ancestry 0.177 (top 3: 0.430); shuffled names 0.059 (95th percentile 0.061).
Levels above the LCS for the hits (0, 1, 2, ... 6+): [336, 215, 365, 145, 98, 138, 120].

Every word asked the same of itself: names a WordNet ancestor 0.331 (shuffled 0.127); answers with the word itself 0.038.
The untouched slot ("thing") says: kind [['entity', 0.13802477810531855], ['noun', 0.03766931593418121], ['thing', 0.03011869202600792]], name [['thing', 0.7745529095859638], ['object', 0.2213853671855759], ['item', 0.00022893410471169773]].

## Combos

State at the last word of the phrase, centred by the random combos of the same length. *Head/modifier*: cosine to the last word / the others. *Novelty*: share of the state outside the span of its words.

|Type|n|Head|Modifier|Novelty|
|---|---:|---:|---:|---:|
|wordnet pair|14822|0.510|0.183|0.688|
|control pair|13458|0.664|0.104|0.531|
|random pair|20000|0.702|0.094|0.485|
|wordnet triple|534|0.491|0.115|0.714|
|control triple|400|0.660|0.053|0.542|
|random triple|10000|0.696|0.041|0.499|

### Does the modifier steer toward WordNet's category?

Category gain = cos(compound, category word) - cos(head, category word), the category word being a lemma 1-3 hypernym steps above the compound in WordNet (hot dog: *sandwich*). Each WordNet compound minus its control (same head, random modifiers). Positive: the real modifier moves the head toward WordNet's answer more than a random one.

|Words|WordNet says|n|Mean (real - control)|95% CI|Share > 0|
|---:|---|---:|---:|---|---:|
|2|not compositional|4464|0.0231|[0.0204, 0.0258]|0.59|
|2|compositional|8994|-0.0074|[-0.0093, -0.0055]|0.44|
|3|not compositional|140|0.0282|[0.0117, 0.0441]|0.59|
|3|compositional|260|-0.0122|[-0.0230, -0.0008]|0.39|

Rank of the category word among all words, by closeness to the compound (0 = nearest):

|Type|n|Median rank|In top 10|
|---|---:|---:|---:|
|wordnet pair|13458|186|0.20|
|control pair|13458|265|0.18|
|wordnet triple|400|116|0.21|
|control triple|400|216|0.17|

### What Qwen says a combo is

The phrase's last-word state written into the single slot, asked *What is the item above?*

|Type|n|Says the head|Says a modifier|Names a WordNet ancestor|Other|
|---|---:|---:|---:|---:|---:|
|wordnet pair|14822|0.70|0.02|0.06|0.22|
|control pair|4000|0.85|0.00|0.00|0.15|
|random pair|3000|0.77|0.00|0.00|0.23|
|wordnet triple|534|0.67|0.03|0.08|0.22|
|control triple|400|0.90|0.00|0.00|0.10|
|random triple|1500|0.79|0.00|0.00|0.21|

Most novel WordNet compounds (furthest outside their words' span):

|Compound|WordNet: compositional|Qwen says|Lands near|Novelty|
|---|---|---|---|---:|
|loss leader|yes|item|bribery, placebo, hostage|0.994|
|brain drain|yes|person|manpower, immigrant, genocide|0.988|
|flash point|no|flash|solvent, viscosity, lipid|0.986|
|burn center|yes|patient|anesthesia, ambulance, trauma|0.985|
|lip service|no|service|homage, hypocrisy, mockery|0.985|
|call center|yes|item|warehouse, restaurant, healthcare|0.984|
|slip ring|no|ring|coupling, indexer, hinge|0.984|
|triple sec|no|spirit|bourbon, gin, sake|0.983|
|straw man|no|man|misinformation, hoax, stereotype|0.982|
|dot product|no|dot|quaternion, cosine, quadratic|0.981|
|least common multiple|yes|least|lcm, multiplication, factorial|0.981|
|free will|no|will|democracy, conscience, faith|0.980|
|power point|yes|slide|projector, keynote, presentation|0.979|
|still life|no|still|centerpiece, altar, portrait|0.979|
|credit crunch|no|noun|recession, austerity, bankruptcy|0.979|
|leap second|yes|second|randomness, quaternion, entropy|0.979|
|goal line|yes|line|referee, goalie, touchdown|0.978|
|confidence man|no|con|scam, thief, extortion|0.978|
|motor home|no|rv|camper, caravan, camping|0.977|
|fair use|yes|item|defamation, plagiarism, copyright|0.977|
|hat trick|no|trick|jihad, touchdown, innings|0.976|
|day care|no|care|daycare, kindergarten, childcare|0.976|
|well point|no|point|lattice, weir, manifold|0.976|
|rip current|yes|current|kayak, tsunami, railing|0.976|
|silver lining|no|line|downside, positivity, negativity|0.976|
|field event|yes|event|hurdles, fencing, athletics|0.975|
|shot put|no|stone|softball, hurdles, catapult|0.975|
|pole position|yes|position|podium, forefront, centerpiece|0.975|
|jet lag|no|lag|insomnia, malaria, migraine|0.975|
|close call|no|call|brink, coincidence, dilemma|0.974|

## Where Qwen and WordNet disagree

Nearest neighbours in Qwen that WordNet keeps apart:

|Word|Word|Cosine|WordNet|
|---|---|---:|---:|
|homosexual|homosexuality|0.846|0.333|
|fascism|fascist|0.824|0.125|
|incompetent|incompetence|0.824|0.167|
|contraception|contraceptive|0.816|0.111|
|compare|comparing|0.801|0.222|
|communism|communist|0.794|0.133|
|capitalism|capitalist|0.790|0.167|
|bourgeoisie|bourgeois|0.785|0.167|
|socialism|socialist|0.782|0.133|
|feminism|feminist|0.782|0.133|
|racist|racism|0.779|0.125|
|religion|religious|0.770|0.154|
|homeless|homelessness|0.767|0.333|
|psychosis|psychotic|0.765|0.133|
|dictatorship|dictator|0.756|0.154|
|nationalism|nationalist|0.752|0.154|
|keeping|keep|0.750|0.267|
|extremism|extremist|0.746|0.143|
|defeat|defeated|0.743|0.333|
|paranoia|paranoid|0.742|0.118|
|worry|worrying|0.740|0.333|
|join|joining|0.740|0.267|
|microscope|microscopy|0.739|0.095|
|prostitution|prostitute|0.732|0.111|
|wrestling|wrestler|0.731|0.125|

Tight branches whose members share only a top-level WordNet ancestor:

|Size|Qwen calls it|WordNet LCS|Members|
|---:|---|---|---|
|28|noun|entity|seine, die, das, tout, nous, maar, nun, agora, era, eta, yen, foram|
|27|fruit|physical_entity|avocado, mango, coconut, pineapple, potato, tomato, squash, pumpkin, fruit, vegetable, prune, peach|
|17|noun|entity|arch, ass, imp, rep, pat, ben, con, don, pro, par, mar, col|
|30|concept|entity|proliferation, dissemination, propagation, diffusion, dispersion, circulation, redistribution, distribution, allocation, coordination, synchronization, alignment|
|29|animal|entity|firm, fir, bog, rig, jig, rand, rein, fin, rib, rip, bra, rag|
|30|animal|entity|boa, cameo, bola, polo, halo, gala, mogul, mesa, pueblo, derby, rocker, rover|
|26|noun|entity|kat, kor, kos, bud, bur, cul, cum, hod, bod, dol, pod, pes|
|13|noun|entity|pat, ben, con, don, pro, par, mar, col, sol, pol, tit, cur|
|29|object|entity|grate, grille, mesh, lattice, foil, spoiler, weir, funnel, sieve, trough, conduit, curb|
|30|noun|entity|pap, pel, pul, pale, pall, pal, gal, gall, guar, gar, gam, cop|
|30|object|entity|flat, flats, spring, straight, sharp, short, brief, instant, rapid, fast, quick, middle|
|25|object|entity|lap, lac, limp, ling, lam, lav, sty, nit, nim, rot, rut, lat|
|29|creature|entity|shadow, ghost, phantom, monster, creature, beast, evil, villain, daemon, devil, demon, elf|
|29|noun|entity|smack, clap, slap, slash, smash, slam, slick, slack, slug, slab, spit, spat|
|24|noun|entity|pip, pep, pimp, pomp, pom, sir, sire, sap, sod, sop, mole, moll|
|28|noun|entity|hostility, hostile, cruelty, aggression, violence, brutality, piracy, plagiarism, fraud, corruption, bribery, defamation|
|28|noun|entity|ache, ire, ail, ana, ani, ace, ale, dab, aba, ado, ode, ante|
|30|substance|entity|saturation, immersion, infiltration, penetration, absorption, uptake, ingestion, ventilation, insulation, induction, combustion, ignition|
|29|object|entity|arrow, bow, horn, bell, bar, bars, peg, pin, pole, rod, bolt, screw|
|12|noun|abstraction|first, second, third, twentieth, nineteenth, sixth, fifth, fourth, tenth, ninth, seventh, eighth|
|25|noun|abstraction|pleasure, enjoyment, happiness, prosperity, satisfaction, dissatisfaction, disappointment, frustration, excitement, enthusiasm, anticipation, resentment|
|24|noun|entity|jerk, gyro, fret, riff, churn, jitter, glitch, knack, penchant, snatch, snag, trick|
|25|concept|entity|parameter, attribute, property, resource, data, datum, payload, metadata, aspect, facet, fact, factor|
|29|animal|physical_entity|shrimp, seafood, squid, clam, crab, lobster, tuna, fish, salmon, trout, brill, perch|
|22|emotion|entity|desperation, desperate, despair, dismay, angst, agony, anguish, hardship, adversity, misery, insecurity, strife|
