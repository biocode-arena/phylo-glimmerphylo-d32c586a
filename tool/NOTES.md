# GlimmerPhylo

## Algorithm

GlimmerPhylo infers one unrooted tree for the whole alignment. All
biological algorithms are implemented in `treebuild/phylo.py`; NumPy is
used only for array arithmetic. No external substitution matrix,
pretrained model, or fitted constant from outside the input alignment
is used.

Input handling. Sequences are read from FASTA in file order and padded
to a common length with `-`. The sequence type is detected from the
residues themselves: if more than 1% of non-gap residues are in
`EFILPQ` (residues that occur in proteins but not in DNA, including
its ambiguity codes), the alignment is treated as protein; otherwise
it is treated as DNA. Ambiguous residues and gaps are encoded as
bitmasks over the 4 DNA states (`ACGT`) or the 20 protein states, so a
site contributes to the likelihood only through its singleton states.
Sites are compressed into distinct patterns with counts, which is the
unit used by all likelihood calculations.

Model estimated from the input. Stationary frequencies `pi` are the
observed singleton-state frequencies. Exchangeabilities are estimated
from pairwise singleton counts `C[i, j]` as
`S[i, j] = (C[i, j] + C[j, i] + alpha) / (pi[i] * pi[j])`, with
smoothing `alpha = 1` for DNA and `2` for protein, and
`Q[i, j] = S[i, j] * pi[j]` for `i != j`. This gives a reversible
general-time-reversible-type model for DNA and a general reversible
model for protein, fitted to the alignment being analysed rather than
taken from a published matrix. Rate heterogeneity is a discrete gamma
distribution with 4 categories of equal probability, normalised to
mean rate 1; the shape `alpha` is chosen by likelihood grid search
over `0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 4.0, 10.0, infinity` on the initial
tree.

Initial tree. Pairwise distances use JC69 for DNA and a Poisson
correction for protein, computed from singleton-state differences.
A neighbour-joining tree is built from those distances with
deterministic first-best tie handling.

Maximum-likelihood refinement. Likelihoods are computed by
Felsenstein pruning over the compressed patterns, with down and up
partial likelihoods so that each edge can be re-evaluated without a
full traversal. Branch lengths are optimised by golden-section search
on each edge, alternating down/up passes. Topology is improved by
hill climbing: nearest-neighbour-interchange (NNI) passes, then
subtree-prune-and-regraft (SPR) passes that evaluate regrafting a
pruned subtree at candidate edges using the down/up partial
likelihoods. For DNA only, one additional step refines the six
exchangeabilities by Nelder-Mead optimisation of the log-rates under
the current tree, after which the gamma shape is re-picked by grid
search. Protein alignments use the pairwise-count model only; no
190-rate refinement is attempted. The search budget is a deterministic
function of input size only, `n * patterns * (states / 4)`: at most
80000 gives 4 NNI and 6 SPR passes plus the DNA rate refinement;
at most 250000 gives 3 and 3 passes (DNA rate refinement only for
`n <= 120`); larger inputs give 2 and 1 passes and no rate
refinement. Degenerate inputs are handled directly: 0 taxa writes
`();`, 1 taxon writes a single leaf, 2 or 3 taxa write a star tree.

`loci.tsv`. If a file named `loci.tsv` sits next to the input FASTA
and starts with the header `locus<TAB>start<TAB>end`, it is read and
its rows are checked for the three-field form. The concatenated
alignment is nevertheless modelled as a single partition, because no
development data with `loci.tsv` was supplied to measure whether
partitioned models improve accuracy. The file therefore has no effect
on the output tree.

Determinism. The search uses fixed iteration order, first-best ties,
and no randomness. The `threads` argument is accepted for interface
compatibility but the computation is single-process, so results do
not depend on the thread count.

## Workflow

The submission is pure source and needs no build step:

- `treebuild/run.sh` — executable entry point; delegates to
  `python3 "$(dirname "$0")/phylo.py" "$@"`.
- `treebuild/phylo.py` — the complete implementation (parsing,
  encoding, model estimation, neighbour joining, pruning, branch
  optimisation, NNI, SPR, DNA rate refinement, Newick output).
- `treebuild/tool.json` — tool name `GlimmerPhylo`, version `0.1.0`,
  with execution profiles `cpu`/`dna` and `cpu`/`protein`.
- `treebuild/NOTES.md` — this report.

Usage:

    ./treebuild/run.sh <msa.fasta> <out.nwk> <threads>

The output is a single unrooted Newick tree with branch lengths,
containing every input name exactly once, written to the path given
as the second argument. Temporary outputs used during development
were kept in `scratch/`, outside `treebuild/`.

## References

- Felsenstein, J. (1973). Maximum likelihood estimation of
  phylogenetic trees from continuous character states. *Journal of
  Molecular Evolution* 2: 93–103. (Pruning / partial-likelihood
  recursion used for likelihood evaluation.)
- Saitou, N. & Nei, M. (1987). The neighbor-joining method: a new
  method for reconstructing phylogenetic trees. *Molecular
  Biological Evolution* 4: 406–425. (Initial tree.)
- Felsenstein, J. (1981). Evolutionary trees from DNA sequences: a
  maximum likelihood approach. *Journal of Molecular Evolution*
  17: 368–376. (JC69 distance correction.)
- Yang, Z. (1994). Maximum likelihood phylogenetic estimation from
  DNA sequences with variable rates over sites: approximate methods.
  *Journal of Molecular Evolution* 38: 306–318. (Discrete-gamma
  rate categories.)
- Hendy, M. D. & Penny, D. (1989). A framework for the comparison of
  phylogenetic methods. *Systematic Zoology* 38: 15–24. (NNI and SPR
  neighbourhoods.)
- Nelder, J. A. & Mead, R. (1965). A simplex method for function
  minimization. *Computer Journal* 7: 308–313. (Rate refinement.)

These are background references for standard methods; the code is an
original implementation and no competing program or library is called,
linked, vendored, or copied.

## Development results

Only the supplied development set was used: `../dev/mini/` (60 taxa,
800 bp DNA alignment, `msa.fasta`, with supplied truth `true.nwk`).
Scoring used a local script, `scratch/score.py`, reporting split
recall, split precision, and Robinson-Foulds agreement against
`true.nwk`. No hidden truth, simulated data, or downloaded data were
used for tuning.

Neighbour-joining baseline (JC69 distances, no likelihood
refinement) on `../dev/mini/msa.fasta`:

    recall 0.7193, precision 0.7193, RF 0.7193

Full pipeline, measured with:

    time timeout 900 ./treebuild/run.sh ../dev/mini/msa.fasta scratch/ml4.nwk 4
    python3 scratch/score.py ../dev/mini/true.nwk scratch/ml4.nwk

Result: 53 of 57 true splits recovered, recall 0.9298, precision
0.9298, RF 0.9298, in about 30 s wall time (29.97 s measured). The
gamma shape selected on the initial tree was `alpha = 0.8`. The
refined DNA exchangeabilities were dominated by the transitions
A<->G (about 2.29) and C<->T (about 2.89), with transversions in the
range about 0.67-0.95.

Variants tested on the same development set and rejected: 8 gamma
categories gave the same recall (0.9298) in about 55 s, so 4
categories were kept; a second DNA rate refinement raised likelihood
but lowered recall, so only one is used; an invariant-sites (+I)
component was not adopted (only 4 invariant patterns and likelihood
worsened); a model-based-distance neighbour-joining start raised
likelihood after refinement without a demonstrated recall gain, so
the JC69/Poisson start was kept.

Smoke tests (valid Newick, every input name exactly once, exit 0):
a hand-made 5-taxon protein alignment, a hand-made 4-taxon DNA
alignment, 1-taxon and 2-taxon inputs, and a 10-taxon / 200 bp subset
of the development alignment (0.49 s). These check format and
robustness only; they are not accuracy measurements.

Unmeasured: protein accuracy (no protein development alignment was
supplied), the effect of `loci.tsv` partitioning (no development
`loci.tsv` was supplied), runtime and accuracy on alignments much
larger than 60 taxa / 800 bp, and performance under the harness
scoring (quartet and group-recovery measures).

## Limits

- Single partition. `loci.tsv` is validated but not used to fit
  separate models, so alignments built from loci with different
  evolutionary rates are modelled as if homogeneous.
- Model scope. The model is reversible with discrete-gamma rate
  heterogeneity only: no invariant-sites class, no codon model, no
  non-reversible or mixture models, and no amino-acid-specific
  empirical matrix (protein exchangeabilities come from pairwise
  counts in the input itself, which is noisy for small alignments).
- Search scope. Hill climbing from a single neighbour-joining start
  with NNI and SPR passes is a local search; it can miss the global
  likelihood optimum, and the size-adaptive budget reduces the
  search for large inputs. The DNA rate refinement is a single
  Nelder-Mead run from the pairwise-count estimate.
- Ambiguous and missing data. Sites contribute only through
  singleton states; heavily ambiguous or gapped alignments therefore
  carry less information than their length suggests.
- Type detection is heuristic (the `EFILPQ` rule above). An
  alignment whose residues do not trigger it is treated as DNA.
- Runtime is single-process and grows with the number of distinct
  site patterns; the reduced budget for large inputs trades search
  effort for speed. No GPU or parallel execution is used.
- Accuracy is demonstrated only on one 60-taxon, 800 bp DNA
  development alignment (recall 0.9298). Protein accuracy, accuracy
  on larger or noisier alignments, and accuracy under the harness's
  quartet/group-recovery scoring are unmeasured.
