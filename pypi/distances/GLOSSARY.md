# Distances (Python)

Python bindings for the Distances crate, exposing its distance functions as drop-in replacements for `scipy.spatial.distance`.

## Language

**Binding**:
The Python-callable form of a **Distance** implemented in the Distances crate.
_Avoid_: Wrapper, port

**Vector**:
A one-dimensional numpy array of floats, the input to **Vector** **Distances** in the Distances context.
_Avoid_: List, point

**Pairwise Distances**:
The **Distances** between every pair of items, computed in one call either across two collections (`cdist`) or within one collection (`pdist`).
_Avoid_: Distance matrix

**SIMD Binding**:
A **Binding** of a **Vector** **Distance** accelerated with SIMD instructions, supporting only Euclidean, squared Euclidean and cosine.
_Avoid_: Fast path, accelerated variant
