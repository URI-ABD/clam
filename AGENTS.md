# Workspace Overview

This repository is a Rust Cargo workspace.
All crates share a single `Cargo.lock`, `target/` directory, and `[workspace.dependencies]` in the root `Cargo.toml`.
It also contains Python bindings for some of the core functionality provided by the Rust crates.

## Crate Map & Boundaries

* `crates/abd-clam`: CLAM (Clustering, Learning, and Alignment of/with Manifolds) library. It provides clustering, search, compression, and alignment algorithms, along with a cli for using these capabilities.
* `crates/distances`: High performance implementation of various distance functions.
* `crates/symagen`: SyMaGen (Synthetic Manifold Generation) library for generating data on low dimensional manifolds.

## Python Bindings

* `pypi/distances`: Python bindings for the `distances` crate. Drop-in replacements for several functions in `scipy.spatial.distance`.

## Rust & Workspace Conventions

* **Dependencies:** Use `cargo add <crate> --package <workspace_member>` to add dependencies to workspace members. Then use `cargo autoinherit` to propagate workspace dependencies automatically.
