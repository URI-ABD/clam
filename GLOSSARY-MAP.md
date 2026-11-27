# Glossary Map

## Contexts

- [CLAM](./crates/abd-clam/GLOSSARY.md): builds trees of clusters over a dataset and uses them for various applications.
- [Distances](./crates/distances/GLOSSARY.md): distance functions over vectors, strings and sets, generic over numeric types.
- [Distances (Python)](./pypi/distances/GLOSSARY.md): Python bindings for the distance functions, as drop-in replacements for `scipy.spatial.distance`.
- [Symagen](./crates/symagen/GLOSSARY.md): synthetic data generation on low-dimensional manifolds, for tests and benchmarks.

## Relationships

- **Distances → CLAM**: Distances supplies the **Metric** functions that CLAM takes as input. Both contexts use the term **Metric**, but only Distances requires the triangle inequality in its definition. The **Cost Matrix** used by MUSALS builds on the **Penalties** of Distances, and CLAM's alignment **Edits** are a separate type from Distances' **Edit**.
- **Distances → Symagen**: Symagen's **Target Distance** and string **Edits** use the **Distance**, **Edit** and **Penalties** of Distances; its **Vectors** are Distances **Vectors**.
- **Symagen → CLAM**: Symagen's **Synthetic Datasets** are the input for testing and benchmarking CLAM.
- **Distances → Distances (Python)**: Python's **Bindings** expose the **Distances** of the Distances crate, covering only a subset of its **Vector** and **String** functions.
