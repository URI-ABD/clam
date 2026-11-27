# Distances

Distance functions between items of different kinds (vectors, strings, sets), generic over numeric types, providing the **Metrics** that CLAM builds its geometry on.

## Language

**Distance**:
A non-negative number measuring how dissimilar two items are.
_Avoid_: Similarity, score

**Metric**:
A **Distance** function that also satisfies the triangle inequality, which is what allows search to prune whole regions of a dataset.
_Avoid_: Distance function, measure

**Number**:
The numeric abstraction over which **Distances** and their inputs are generic, covering all primitive integers and floats.
_Avoid_: Numeric type, scalar

## Item kinds

**Vector**:
A fixed-length sequence of **Numbers**, compared coordinate by coordinate.
_Avoid_: Array, point

**String**:
A sequence of symbols, such as a genomic sequence, compared by the edits needed to turn one into another.
_Avoid_: Text, sequence

**Set**:
An unordered collection of distinct integers, compared by overlap.
_Avoid_: Bag, collection

## Vector distances

**Lp Norm** (Minkowski):
The family of **Vector** **Distances** parameterized by p, including Manhattan (p = 1), Euclidean (p = 2) and Chebyshev (p → ∞).
_Avoid_: Minkowski norm

**Angular Distance**:
A **Vector** **Distance**, such as cosine, based on the angle between two **Vectors** rather than their magnitudes.
_Avoid_: Cosine similarity

## String distances

**Edit**:
A single insertion, deletion or substitution that transforms one **String** into another.
_Avoid_: Operation, mutation

**Penalties**:
The non-negative costs of a match, mismatch and gap used when computing **Edit** distances.
_Avoid_: Weights, scores

**Alignment**:
A pairing of two **Strings** with gaps inserted so that corresponding symbols line up, derived from the **Edits** between them.
_Avoid_: Match

**Needleman-Wunsch Distance**:
The minimum total **Penalties** over all **Alignments** of two **Strings**.
_Avoid_: Global alignment score

**Levenshtein Distance**:
The minimum number of **Edits** needed to turn one **String** into another.
_Avoid_: Edit distance

## Set distances

**Jaccard Distance**:
A **Set** **Distance** based on the size of the intersection relative to the union of two **Sets**.
_Avoid_: Overlap
