# CLAM

CLAM (Clustering Learning and Approximation of/with Manifolds) is a library for organizing a dataset into a hierarchy of **Clusters** under a distance **Metric**, and using that hierarchy for fast similarity search, compression, anomaly detection, multiple sequence alignment, and other applications.

## Language

**Metric**:
A function giving the distance between any two items of a dataset, from which all geometry in CLAM is derived.
_Avoid_: Distance function, similarity

**Tree**:
A hierarchy of **Clusters** built over a dataset using a **Metric**, owning the items it represents.
_Avoid_: Index, hierarchy

**Cluster**:
A node of a **Tree** representing a collection of similar items, identified by the position of its **Center** in the tree's items.
_Avoid_: Node, ball

**Root Cluster**:
The **Cluster** at depth 0, representing the whole dataset.
_Avoid_: Root node

**Parent Cluster**:
A **Cluster** that was partitioned into child **Cluster**s.
_Avoid_: Internal node

**Leaf Cluster**:
A **Cluster** that was not partitioned.
_Avoid_: Leaf node

**Center**:
The item at the geometric median of a **Cluster**'s items (or of a sample of them); it is not passed down to the child **Cluster**s.
_Avoid_: Centroid, medoid

**Cardinality**:
The number of items in the subtree rooted at a **Cluster**, including its **Center**; not the item count of a whole dataset.
_Avoid_: Size, count

**Radius**:
The distance from a **Cluster**'s **Center** to its furthest item.
_Avoid_: Diameter

**Span**:
The distance between the two **Poles** used to partition a **Cluster**; a proxy for its diameter rather than the exact maximum pairwise distance.
_Avoid_: Diameter

**Local Fractal Dimension** (LFD):
A measure of how quickly the number of items in a **Cluster** grows as the radius around its **Center** increases.
_Avoid_: Intrinsic dimension

**Annotation**:
Use-case-specific data attached to a **Cluster**, such as compression costs or alignment guidance.
_Avoid_: Metadata, label

## Construction

**Partition Strategy**:
The rule deciding how many child **Clusters** a **Parent Cluster** gets, built from repeated **Bipolar Splits** of its non-**Center** items.
_Avoid_: Splitting rule

**Bipolar Split**:
A single division of items into two groups according to which of two **Poles** each is closer to.
_Avoid_: Bisection

**Pole**:
One of two highly dissimilar items found by a **Bipolar Split** to guide the partition.
_Avoid_: Anchor, seed

## Search (CAKES)

**CAKES**:
The family of entropy-scaling nearest-neighbor search algorithms that exploit a **Tree**, covering both **KNN** and **RNN** queries.
_Avoid_: Search engine

**Query**:
An item for which neighbors are sought in a **Tree**.
_Avoid_: Probe, target

**KNN**:
Search for the k items nearest to a **Query**.
_Avoid_: Top-k

**RNN**:
Ranged search for all items within a given radius of a **Query**.
_Avoid_: Range query, radius search

**Exact Search**:
A **CAKES** algorithm guaranteed to return the true neighbors of a **Query**.
_Avoid_: Brute force

**Approximate Search**:
A **CAKES** algorithm that trades some correctness for speed, and may miss true neighbors.
_Avoid_: Heuristic search

**Recall**:
The fraction of true neighbors of a **Query** that a search returned.
_Avoid_: Accuracy

## Compression (PANCAKES)

**PANCAKES**:
Compression of a **Tree**'s items, enabling **Compressive Search** without decompressing the whole dataset.
_Avoid_: Archiving

**Compressive Search**:
A **CAKES** algorithm run on a compressed **Tree**, decompressing only the items needed to compute distances to a **Query**.
_Avoid_: Compressed search

## Multiple Sequence Alignment (MUSALS)

**MUSALS**:
Multiple Sequence Alignment at Scale: aligning many sequences by progressively aligning the items of a **Tree**, from the **Leaf Clusters** up to the **Root Cluster**.
_Avoid_: MSA algorithm

**Multiple Sequence Alignment** (MSA):
A set of sequences padded with gaps to a common length so that corresponding residues share a column; the pairwise **Alignment** generalized to many sequences.
_Avoid_: Alignment matrix

**Aligned Sequence**:
A sequence in an **MSA**, stored as ranges of residues from the original sequence with gaps as the space between them.
_Avoid_: Padded sequence

**Gap**:
A position in an **Aligned Sequence** holding no residue of the original sequence.
_Avoid_: Blank, indel

**Cost Matrix**:
The costs of substituting one residue for another and of opening and extending gaps, generalizing the **Penalties** used for **Needleman-Wunsch Distance**.
_Avoid_: Substitution matrix, scoring matrix

## Alignment quality

**Sum of Pairs**:
The fraction of mismatched residue pairs across the columns of an **MSA**.
_Avoid_: SP score

**Distance Distortion**:
The ratio of the Hamming distance between two **Aligned Sequences** to the **Needleman-Wunsch Distance** between their original sequences, averaged over pairs for a whole **MSA**.
_Avoid_: Stretch

**Fragmentation Rate**:
How broken up the residues of an **Aligned Sequence** are by **Gaps**, from 0 (none) to 1 (every residue separated), averaged over an **MSA**.
_Avoid_: Gappiness

**Gap Fraction**:
The fraction of positions in an **Aligned Sequence** or **MSA** that are **Gaps**.
_Avoid_: Gap rate
