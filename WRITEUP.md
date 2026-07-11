# Teaching a Computer to Hear "Vibe" — a Plain-Language Tour

This project tries to answer one question: **can a computer listen to my music
library and understand which songs *feel* similar?** If it can, you can build
your own recommender — "play me more like this" — with no Spotify involved.

Here's every technique we used, explained without math. You need exactly one
idea to follow all of it, so let's start there.

---

## 1. The one idea: songs become points on a map

A neural network called an *audio embedding model* listens to a song and writes
down a list of ~1000 numbers describing it. You can think of that list as
**coordinates** — like latitude and longitude, but with a thousand axes instead
of two. Every song in the library gets pinned onto the same giant map.

The magic property: **songs that sound alike land near each other.** A mellow
Khruangbin track and a mellow Crumb track end up neighbors; a pounding
Gesaffelstein track lands far away from both. Nobody programs this in — it
falls out of how the model was trained.

Once your library is a map, hard questions become easy ones:

- *"What sounds like this song?"* → look at its nearest neighbors.
- *"Do my two playlists actually sound different?"* → check whether their pins
  form two separate blobs.

Everything else in this project is either **building the map** or **checking
whether the map is any good.**

---

## 2. Building the map

### Chopping songs into chunks

The model (called **MERT**) can only listen to 5 seconds at a time — that's
how it was trained. So we slice each song into 5-second pieces, get one set of
coordinates per piece, and average them into a single pin per song. (Averaging
loses information — a song with a quiet intro and heavy finale gets pinned
somewhere between the two — but it's fine as a starting point.)

### The 25 listeners inside the model

Here's the most important discovery of the whole project. MERT doesn't produce
one description of a sound — it produces **25**, one from each internal layer
of the network. Think of them as 25 listeners of increasing abstraction:

- **Early listeners** (layers 0–5) hear raw texture: hiss, brightness,
  recording quality.
- **Middle listeners** (6–15) hear musical building blocks: instruments,
  harmony.
- **Deep listeners** (16–24) form overall impressions: energy, character —
  the closest thing to "vibe."

The original code averaged all 25 opinions into one. That sounds reasonable
and it's a disaster: **the confused voices drown out the insightful one.**
When we tested layer-by-layer, the averaged version scored *zero* — literally
indistinguishable from random — while the deep listeners alone scored well.
Lesson: **don't blend experts with amateurs; find your expert.**

### The volume knob shouldn't move the pin

One technical rule, one sentence of intuition: two copies of the same song at
different volumes should get the same pin. The fix (called *normalization*)
throws away the "loudness" part of the coordinates and keeps only the
"character" part. Skip it, and loud modern masters cluster with other loud
songs just because they're loud. That's measuring mastering, not music.

---

## 3. Checking whether the map is any good

We never *trust* the map — we test it. The test data: two hand-made playlists,
**Chill** (92 songs) and **Beat** (63 songs). We know which song came from
which. The map doesn't. If the map is any good, the two playlists should
occupy different regions.

### The magnet test (K-means clustering)

Drop two magnets onto the map and let every pin snap to its closer magnet.
That splits the pins into two groups using *only geography* — no labels. Then
grade it: how well do the two groups match the two playlists?

### Grading honestly (ARI, not accuracy)

Plain "percent correct" is misleading here, because blind guessing on a 2-way
split already gets ~50%. So we use a score called **ARI** that subtracts the
guessing: **0 means "no better than chance," 1 means "perfect split."** Our
best result was ARI ≈ 0.3 with 80% of songs on the correct side — real
structure, far from perfect. (More on why "far from perfect" is actually the
playlists' fault, below.)

### The picture (t-SNE)

You can't look at a 1000-dimensional map, so a tool called t-SNE squashes it
onto flat paper, trying to keep neighbors together — like flattening a globe:
distances get distorted, but neighborhoods roughly survive. Good for intuition,
never for proof. Our plots show green (Chill) and red (Beat) mostly in separate
regions with a genuinely mixed border zone.

---

## 4. The honesty toolkit

This is where most amateur ML analysis goes wrong, so we checked ourselves
three ways. All three are just common sense dressed up.

### The lottery-ticket problem

We tested all 25 layers and reported the best one. Sound fine? It's subtly
cheating — like buying 25 lottery tickets and bragging about your best ticket.
*Some* layer will look best purely by luck. Two fixes:

- **Shuffle test:** re-grade the whole thing against a *scrambled* answer key,
  2000 times. If scrambled keys ever score close to your real result, your
  result was luck. Ours never came close — the best scrambled score was half
  our real one. The signal is real.
- **Split-half test:** choose the best layer using half the songs, then grade
  it on the *other* half — songs it never saw. The honest score dropped from
  0.36 to about **0.28 ± 0.15**. That drop is the size of our self-deception,
  now measured instead of hidden.

### The instrument matters

"Which layer is best?" turned out to depend on **how you ask.** The magnet
test asks a *global* question (do playlists form two big blobs?). A recommender
asks a *local* one (are your five nearest neighbors your kind of music?). At
first, with less data, the two questions gave different winners! With the full
data they agreed (deep layers, ~22–23) — but on a different quiz (below), the
winner moved again. There is no "best layer," only *best for the question
you're asking.* Measure with the question you actually care about.

### Playlists are opinions, not acoustics

About 1 in 5 songs sits on the "wrong" side of the map — and when you read
the list, it's not the computer being dumb. Jimi Hendrix's *Voodoo Chile* was
filed in Chill; it *sounds* like Beat. Ambient Kiasmos tracks were filed in
Beat; they *sound* like Chill. The playlists encode intent ("music for
relaxing *to*"), the map encodes sound. So a "perfect" score isn't even
possible against these labels — the map may be better than its grade suggests.
The fix is the **triplet quiz**: questions like "is song A closer to B than to
C?" where a *human* (you) writes the answer key. That's built and waiting for
vetted answers.

---

## 5. The second model: CLAP, which also reads

MERT only listens. **CLAP** was trained on audio *paired with text*, so it
puts songs and sentences on the *same* map. That means you can ask:

> "How close is this song to the sentence *'dark and brooding music'*?"

and get a number. No labels, no training — just geometry. This is the
"vibe-check": it matched *Emerald Rush* to "dark and brooding" and Khruangbin
to "groovy funky," which is… pretty much correct.

Head-to-head as a pure similarity map, CLAP lost to MERT on our test (its
text-oriented training trades away acoustic detail). Naively gluing the two
maps together didn't beat MERT alone either. But CLAP earns its place two ways:

- **The text interface** — future feature: "more like this, but darker."
- **A second, independent opinion** — the songs CLAP found most misfiled were
  the *same* songs MERT flagged. Two models with completely different
  upbringings agreeing that *Singularity* isn't a chill track is strong
  evidence the label — not the models — is wrong.

One war story: the first CLAP variant we downloaded was silently broken —
every song and every sentence mapped to almost the *same point*. Nothing
crashed; the numbers were just meaningless. We caught it only because we ran
sanity checks ("surely 'chill music' and 'a dog barking' shouldn't be 99.9%
similar"). **Test your tools before trusting their output.**

---

## 6. Fast because it remembers (caching)

Embedding a thousand songs takes hours; you don't want to redo it per
experiment. Every song's full 25-layer description is computed **once** and
saved to disk. After that, testing a different layer, re-running statistics,
or re-drawing plots takes seconds. Most of this project's experiments — the
whole honesty toolkit — ran off the saved files with zero model time. If you
change *how* embeddings are computed, a version stamp makes old files invalid
automatically, so you can't accidentally mix old and new math.

---

## 7. Where this lands

**Verdict so far:** MERT's deep layers genuinely hear vibe — enough to
rebuild most of a human's playlist split from sound alone, with the leftover
disagreement mostly being the human's own inconsistency. That's a solid
foundation for a recommender.

**The road ahead:**

1. **Triplet answer key** (human-vouched) — the final word on which model and
   layer to trust.
2. **Embed the 950-track favorites library** — those pins become a portrait
   of your taste.
3. **Taste centroids** — your taste isn't one blob; find its several centers.
4. **A small ranking model** on your listening history — turning "sounds
   similar" into "you'll probably like this."
5. **Text steering via CLAP** — "like this seed, but more melancholic."

---

## Glossary in ten seconds

| term | plain meaning |
|---|---|
| embedding | a song's coordinates on the big map |
| layer | one of the model's 25 internal "listeners" |
| normalization | ignore the volume knob, keep the character |
| K-means | drop magnets, pins snap to the closest one |
| ARI | grade where 0 = guessing, 1 = perfect |
| t-SNE | squash the map onto paper for viewing |
| permutation test | re-grade against scrambled answer keys |
| split-half | choose on one half of data, grade on the other |
| kNN | judge a song by its nearest neighbors |
| triplet | "is A closer to B than to C?" quiz question |
| CLAP | model that maps songs *and sentences* onto one map |
| cache | compute once, remember forever |
