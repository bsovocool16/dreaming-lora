# Dreaming LoRA: verdict and rescue plan (2026-11-22)

## Verdict on the current paper: retire it as written

The August rewrite (rewrite/DRAFT.md) is the best version so far, but none of its
headline claims would survive review:

1. **"Facts favor text"** is already known (fine-tuning vs retrieval for knowledge
   injection; Allen-Zhu & Li's "knowledge needs augmentation to be extractable";
   reversal-curse literature). It also rests on a weak baseline: 8 paraphrase
   registers, no QA-style or implication-style synthetic data. Recent work
   (Dennis et al. 2605.24657: QA-paraphrase consolidation, 80% recall on 7B) shows
   a stronger consolidation recipe makes weight-facts usable.
2. **The self-readability result (ARI 0.95 vs 0.00) is circular.** The coherence
   loss trains entity states to cluster; the "system's own instrument" then
   clusters them. The draft half-admits this.
3. **The "workspace" result is overstated.** "Zero to machine precision" is a
   reciprocal-rank margin of 4 city tokens in a lens readout: a floor effect of a
   rank metric, not evidence the adapter contributes nothing mid-layer.
4. The theory (two phases, structure/residue) is a restatement of complementary
   learning systems + MDL. It makes one testable, interesting prediction that the
   experiments never tested on real data: weights should beat notes for
   structure induced across many episodes, while notes win for contingent facts.
5. 12 invented entities, one 1.5B model, synthetic sentences. The toy stability
   simulations add nothing.

The field moved under it: Google's sleep framework (Behrouz et al. 2606.03979),
Lee et al. 2605.26099, SCoL 2605.07076, Dennis et al. 2605.24657, plus SEAL,
Cartridges/self-study, EntiGraph. None of them answer the paper's real question.

## The question worth keeping

**When does offline, self-generated consolidation into weights beat a well-built
notes system, and for what kind of content?**

Gap in the literature (checked 2026-11-22): no paper compares consolidation against
strong notes/RAG at matched and unbounded context; none separates contingent facts
from structure that is only inferable across many episodes; none runs beyond ~4
consolidation cycles; most rely on a stronger external teacher model for the
synthetic data.

## Hypotheses (falsifiable, each can kill the project)

- H1 (residue): for contingent facts, strong notes >= consolidation at any budget.
- H2 (structure): for content whose value is a rule induced across many episodes,
  self-consolidation beats notes on *new* instances once the episode archive
  exceeds what fits usefully in context, and the crossover point is measurable.
- H3 (self-sufficiency): the gain survives when the model writes its own dreams
  (no external teacher), and stays bounded over 20+ cycles with general
  capability intact.
If H2 fails on real tasks, the core idea is dead and we say so.

## Testbeds (real data, objective scoring)

1. **Post-cutoff software library** (procedural structure, objective): a real
   library/API released after the model's cutoff. Episodes = its docs, issues, PRs,
   examples streamed as "sessions". Eval = write code against held-out tasks,
   scored by executing unit tests. Facts split: changelog trivia (contingent) vs
   API conventions (structure).
2. **MTOB / Kalamang** (linguistic structure from a grammar book, existing
   benchmark with long-context baselines): translation of held-out sentences.
3. **Post-cutoff news stream** (pure contingency control for H1).

## Arms

no-memory; notes (full archive in context, capped at budgets 2k/8k/32k/128k);
RAG over the archive; naive LoRA on raw episodes; self-dream consolidation
(model generates QA, paraphrases, implications, worked examples; filters by its own
consistency); dream + notes hybrid; external-teacher dreams (upper bound).
Optional: the old coherence term as one ablation, nothing more.

## Models and compute

Qwen3-8B as the main subject, Qwen3-1.7B/4B for a scale curve, one second family
(Llama-3.1-8B) for replication. LoRA plus one full-finetune check. Roughly 300-500
GPU-hours on A100/H100 for the full program.

## Order of work

1. Build the library testbed + harness and notes/RAG baselines (CPU-feasible).
2. Pilot on a small model: is there any crossover at all? (Go/kill gate.)
3. Full runs, scale curve, second family, 20+ cycle horizon.
4. Write a short empirical paper from what survives. New title, new claims.
