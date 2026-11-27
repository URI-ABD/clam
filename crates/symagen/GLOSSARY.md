# Symagen

Synthetic Manifold Generation: producing artificial datasets that occupy a low-dimensional manifold in a high-dimensional space, for use in tests, benchmarks and experiments.

## Language

**Manifold**:
The low-dimensional surface in a high-dimensional space on which the items of a dataset lie.
_Avoid_: Distribution, shape

**Synthetic Dataset**:
A dataset generated artificially rather than collected from the real world.
_Avoid_: Fake data, random data

**Cardinality**:
The number of items in a whole **Synthetic Dataset**; unlike CLAM's **Cardinality**, which counts the items under a single **Cluster**.
_Avoid_: Size, count

**Dimensionality**:
The number of coordinates of each **Vector** in a tabular **Synthetic Dataset**.
_Avoid_: Width, features

**Seed**:
A number that fixes the random generator so that a **Synthetic Dataset** can be reproduced exactly.
_Avoid_: Random state

**Tabular Data**:
A **Synthetic Dataset** of **Vectors** with uniformly random coordinates within a given range.
_Avoid_: Matrix, table

**N-Ball Sample**:
A random point drawn from inside a ball of a given radius in a given **Dimensionality**.
_Avoid_: Sphere sample

**Augmentation**:
Growing an existing dataset by adding new points within a maximum Euclidean error of the original points, so the result stays near the original **Manifold**.
_Avoid_: Oversampling, jittering

**Error**:
The maximum Euclidean distance an **Augmentation** may place a new point from the original point it derives from.
_Avoid_: Noise, tolerance

## Strings

**Seed String**:
The string from which random **Edits** derive new strings; the center of a **Clump**.
_Avoid_: Base string, template

**Alphabet**:
The set of symbols from which random strings are built.
_Avoid_: Charset, vocabulary

**Target Distance**:
The **Distance** that edited strings should reach from their **Seed String**, controlling how far they sit from it.
_Avoid_: Goal distance

**Clump**:
A group of strings generated around one **Seed String** at roughly a given radius, planted by construction; unlike CLAM's **Cluster**, which is discovered from a dataset rather than generated.
_Avoid_: Batch, group

**Clumped Data**:
A **Synthetic Dataset** of strings made of several **Clumps** whose **Seed Strings** are a controlled distance apart.
_Avoid_: Clustered data
