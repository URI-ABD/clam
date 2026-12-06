# Initial Workspace Review — 2026-12-06

Commit `558cc4f` (master). Scope: `abd-clam`, `distances`, `symagen`, `pypi/distances`, CI, tooling. Rule ids from `.agents/skills/rust-skills/`. Severity: CRITICAL > HIGH > MEDIUM > LOW.

## Verification

| Check | Result |
|---|---|
| `cargo fmt --all -- --check` | clean |
| `cargo clippy --workspace --all-targets --all-features` | 14 warnings, no errors |
| `cargo clippy --all --all-features -- -D warnings` (pre-commit gate) | **FAILS** — W-1 |
| `cargo clippy --workspace --all-targets` (default features) | **compile errors** — W-2 |
| `cargo test --workspace --all-features` (debug) | **FAILS** — exhaustive `--no-fail-fast` run: exactly 2 failures, `abd-clam sequence::edits` (B-1), `distances lp_u32` (B-2) |
| `cargo test --release -p abd-clam/-p distances` (failing targets) | pass — only via wraparound accident |

## Confirmed bugs

- **B-1 (CRITICAL)** `abd-clam/src/musals/sequence/mod.rs:236-250` — `apply_edits`: `offset: usize` decremented per `Del`; script starting with `Del` underflows. Debug: `tests/sequence.rs::edits` panics at `:248` (reproduced). Release passes only because `usize::MAX` wraparound re-lands `i + offset` on the right index. Also `reserve(edits.len())` under-reserves insertion-heavy scripts. Fix: `isize` offset or index live vector like `distances/.../nw/helpers.rs:403`. `num-overflow-explicit`, `err-result-over-panic`.
- **B-2 (HIGH)** `distances` u32 distance folds accumulate in `T` (`vectors/utils.rs:22` etc.); `tests/test_vectors_u32.rs::lp_u32` (10k dims, values ≤ 10⁴) panics `multiply with overflow` at `number/arithmetic.rs:154` in debug (reproduced); release wraps → silently wrong results. Test is also tautological (expected computed by the function under test, `:47-48,85-87`). Fix: wider/float accumulator or document bound; independent expected values. `num-overflow-explicit`, `test-no-tautological`.
- **B-3 (CRITICAL)** `distances/src/sets/mod.rs:165,178` — `hausdorff` always returns 0: one-way fold seeds `min` with `U::ZERO` (→ always 0 for non-negative distances) **and** combines directions with `.min` instead of `.max`. `tests/test_sets.rs:129-232` passes vacuously (all metric axioms hold at 0). Fix: `max`, seed fold with first element, add known-nonzero test.
- **B-4 (HIGH)** Non-ASCII string metrics broken in `distances`: `strings/mod.rs:153,160,175` sizes DP rows in **bytes**, iterates/indexes in **chars** → `levenshtein("éé","é")` = 2 (stale cell), not 1; empty-string early returns give byte counts (`:71,74,134,137`). `nw/helpers.rs:49,65-66` + `nw/mod.rs:31,47,67` same mismatch → wrong distances and `trace_back_*` panics via `unreachable!` (`helpers.rs:133-134,162-163`). Tests ASCII-only. Related: `symagen/src/random_edits.rs:40,53-60` uses byte length as char index (B-11). Fix: char-count consistently, or enforce/document ASCII; replace `unreachable!` per `err-expect-bugs-only`.
- **B-5 (HIGH)** `distances` cosine returns 1.0 for anti-parallel vectors (true: ~2.0): guard `xy < U::EPSILON` catches all negative dot products. Four sites: `vectors/angular.rs:47`, `simd/macros.rs:269,310,355`. Also `EPSILON` on squared norms is scale-dependent (1e-4-magnitude vectors read as zero). `cosine(&[1.0], &[-1.0])` → 1.0. Fix: guard only zero norms; clamp d ∈ [0,2]. `num-float-compare`.
- **B-6 (HIGH)** `distances` `bray_curtis` (`vectors/angular.rs:162`) returns 0 ("identical") when one vector is all zeros (should be 1): guard `denominator <= numerator` fires on equality. Fix: guard `denominator == 0` only.
- **B-7 (CRITICAL)** `abd-clam/src/utils/mod.rs:108-118` — `#[allow(unsafe_code)] unsafe` in `par_pairwise_distances` overrides workspace `unsafe_code = "deny"`. Two threads concurrently create `&mut Vec<T>` for the **same row** (pairs `(r,c)` and `(r,c')`, `c≠c'`) → overlapping mutable borrows, UB under tree/stacked borrows; the SAFETY comment argues disjointness that doesn't hold at row granularity. Fix: delete unsafe; parallelize per-row (each worker owns row `r`), or fold into per-row vecs + transpose. `unsafe-sound-abstractions`.
- **B-8 (CRITICAL)** `abd-clam/src/musals/alignment/needleman_wunsch.rs:85-87` — `nw_edit_scripts` evaluates `seq1[col_i-1]`/`seq2[row_i-1]` unconditionally in the trace-back loop → underflow panic whenever one sequence is empty (reachable via public API and `pancakes/codec.rs:45-51`). Fix: compute chars lazily per match arm with bounds guards. `err-result-over-panic`.
- **B-9 (HIGH)** `todo!()` panics reachable from shipped APIs: `abd-clam/src/pancakes/search/mod.rs:58,61,63,83,86,88` (KnnSieve/ApproxKnnBfs/ApproxKnnSieve in `search` + `par_search`); CLI: `bin/shell/commands/mod.rs:145,154,155` (Pancakes/GenerateData/Explore), `cakes.rs:135`, `musals.rs:131`. Fix: return `Result` errors or gate variants out; `# Panics` docs at minimum. `err-result-over-panic`.
- **B-10 (HIGH)** `symagen/src/random_data.rs:39` — `min_val + next_random() % diff`; float `next_random` ∈ [0,1) → `% diff` no-op for `diff ≥ 1`, `max_val` ignored. Crate's `big` test only produces [0.1, 1.1). Fix: `* diff`.
- **B-11 (HIGH)** `symagen/src/random_edits.rs:40,53-60` — byte length as char index; `distances` `apply_edits` indexes `chars()` → OOB panic on non-ASCII seeds (same root cause family as B-4).
- **B-12 (HIGH)** `symagen/src/random_data.rs:79-99` — `n_ball` not uniform despite docs: radius `r·u` (needs `u^(1/d)`), angles uniform on [0,π] (need `sin^(k-1)`/Gaussian) → shell-biased, skewed directions. Tests only check `norm ≤ radius`. Fix algorithm or docs; add radial-CDF test. `test-no-tautological`.
- **B-13 (HIGH)** `pypi/distances/src/utils.rs:234-235,262-263` — `row.as_slice().expect("ndarrays should be contiguous")` panics (`PanicException`) on valid user input: Fortran-order/strided 2D arrays (`arr.T`, `arr[::2]`). 1D paths handle this correctly via `?` → `PyValueError`; inconsistent. Fix: propagate as `PyValueError`. `err-expect-bugs-only`, `err-result-over-panic`.

## `abd-clam` core — algorithm/logic issues

- **C-1 (HIGH)** `tree/partition/strategy/bipolar_split.rs:70-81,170-181` — recursive re-split off-by-one: `distances` excludes the pole (built with `.skip(1)`), so item at distance index `j` is `items[j+1]`, but code does `items.swap(0, j)` → second-farthest becomes pole. Used by every recursive split (MaxFraction `:129`, SpanReductionFactor `:384`) → silently degraded partitions. Fix: `swap(0, j + 1)`.
- **C-2 (HIGH)** `bipolar_split.rs:117-122,217-222` — `r_distances` built then `swap_remove(0)` moves **last** element to front → cyclically misaligned with `r_items` for right groups ≥ 3 (verified n=4 trace; size-2 groups work, hence tests miss it) → wrong pole selection + wrong `span_estimate`. Fix: align with `r_items[1..]`, drop placeholder dance.
- **C-3 (HIGH)** `cakes/approximate/knn_bfs.rs:112` — singleton hits pushed with root bound `d` (`:90`) instead of `candidate.d`; all 7 sibling sites use `candidate.d`. Trigger: zero-radius cluster with duplicates (`cluster.rs:116-118`). Silent wrong distances.
- **C-4 (MEDIUM)** `musals/alignment/cost_matrix.rs:158-181` — `normalize`/`invert` on default matrix (empty `sub_costs`): shift = `T::max_value()` → `default_sub -= max` overflow (debug panic / release wrap); `invert` underflows unsigned `T`, ignores `default_sub` asymmetically. Fix: fold including `default_sub`, guard empty. `num-overflow-explicit`.
- **C-5 (MEDIUM)** `musals/alignment/needleman_wunsch.rs:23-32` — affine gaps: leading gap run charged `i·gap_ext`, never `gap_open` (fill loop charges `gap_open` for internal runs) → terminal gaps inconsistently cheaper when `gap_open ≠ gap_ext`.
- **C-6 (MEDIUM)** `cakes/quality/relative_distance_error.rs:142` — `d_pred == 0` reports error 0.0 (true relative error −1); float `==`. `num-float-compare`.
- **C-7 (MEDIUM)** `tree/partition/mod.rs:126-141,92-93` — "random sample" for geometric median is actually the first *n* items (pole-ordered after split) → biased center; ftlog claims randomness. Doc/log contradict code.
- **C-8 (MEDIUM)** `tree/partition/strategy/span_reduction_factor.rs:251-253,290-330` — `FromStr` `fixed=<out-of-range>` silently becomes `Sqrt2` instead of erroring. `api-parse-dont-validate`.
- **C-9 (MEDIUM)** `tree/mod.rs:338,434` — `Tree::new*` return `Result<Self, &'static str>` (stringly-typed); `:356-375` renders a `tqdm` progress bar inside library code, mixed `?`/`unreachable!` handling. `err-custom-type`, `err-thiserror-lib`, `api-sans-io`.
- **C-10 (MEDIUM)** `musals/tree/par_tree.rs:19` + `musals/tree/mod.rs:17-62` — `par_align_bottom_up` parallelizes only `insert_gaps`; traversal sequential, `HashMap` frontier order nondeterministic. `Cakes::par_search` sequential for most algorithms (`exact/knn_dfs.rs:94-110`, `knn_linear.rs:51`, `approximate/knn_dfs.rs:129`) despite `Send+Sync` bounds.
- **C-11 (MEDIUM)** ~25 `unreachable!`/`unwrap_or_else(unreachable)` sites in library code (repr.: `bipolar_split.rs:91,296`; `exact/knn_dfs.rs:52,81`; `pancakes/tree/mod.rs:77,104,129,137`; `cost_matrix.rs:67,192,296`) — mostly invariant-guarded but no `# Panics` docs. `err-expect-bugs-only`, `doc-panics-section`.
- **C-12 (LOW)** `utils/ord_items.rs:29-33,60-64` — `MinItem`/`MaxItem` `Ord` inconsistent for NaN (antisymmetry violated; `PartialEq` uses `==`) while feeding `BinaryHeap` (documented UB for inconsistent `Ord`); NaN distances possible. `utils/sized_heap.rs:171` — `k * 2` overflow. `cakes/mod.rs:264-266` — `radius + d` overflow for integer `DistanceValue` → `saturating_add`. `num-overflow-explicit`.
- **C-13 (LOW)** Dead code: `bipolar_split.rs:290-306` (`triangle_projection`, `#[expect(unused)]`), `sized_heap.rs:193-199` (commented alt), `lib.rs:42-46` (commented `chaoda`/`mbed`). `cost_matrix.rs:192,296` error says `from_i8`, code calls `from_u8`. `cakes/quality/recall.rs:49` NaN for `k == 0`. `README.md` says v0.34.0 vs `Cargo.toml` 0.31.0.
- **C-14 (LOW)** `pub` items unreachable externally: `BipolarSplit`/`InitialPole` (`bipolar_split.rs:9,24` — `pub mod strategy` inside private `partition`), `partition/mod.rs:126,146`, `exact/knn_bfs.rs:56,245`. Make `pub(crate)` or re-export deliberately.
- Test gaps mapping to C-1..C-3: no property tests for split invariants, no empty-sequence alignment tests, no compressive-search tests for `todo!` variants, no NaN-distance tests. Consider `test-proptest-properties`.

## `distances` — other findings

- **D-1 (HIGH)** `strings/mod.rs:153,159` — `lev_helper` init assumes `gap == 1` (`cur[j] = j`, `cur[0] = i`); `levenshtein_custom` wrong for `gap ≠ 1` (`helpers.rs:56,61` does it right). No test with `gap ≠ 1`.
- **D-2 (MEDIUM)** `number/_bool.rs:189,213,224-233,275,289` — `Bool` invariant broken: `next_random` yields `Bool(2..=255)`; `true+true → Bool(2)`; `false-true` underflows; `Div` by zero panics; `powi(0)` returns `self` not `ONE`. Fix: mask/saturate in every op. `num-overflow-explicit`, `err-result-over-panic`.
- **D-3 (MEDIUM)** `vectors/correlations.rs:354-367` — `pearson`: means/std over full vectors, covariance over `zip` (truncated) → inconsistent for unequal lengths; no zero-std guard → NaN undocumented.
- **D-4 (MEDIUM)** `vectors/angular.rs:129` — `canberra`: 0/0 → NaN per element (scipy defines term as 0). `blas.rs:196,205` — BLAS cosine no zero-vector guard → NaN, inconsistent with `vectors::cosine`; `euclidean_f32/f64` (`:210-236`) allocate per call, mismatched lengths passed to BLAS undefined [INFERENCE].
- **D-5 (MEDIUM)** `nw/helpers.rs:177-199` — `trace_back_recursive`: O(n+m) stack depth; genomes are 10⁶+ bp → stack overflow. Delegate to existing iterative version.
- **D-6 (MEDIUM)** `nw/helpers.rs:383,385` — `x_to_y_alignment` returns mixed coordinate systems (raw aligned index vs modifier-adjusted); `tests/test_edits.rs:114` pins the inconsistency.
- **D-7 (MEDIUM)** Unequal-length vectors silently truncated (`zip`) in most vector fns, `assert_eq!` in simd, undefined in BLAS — three behaviors for one mistake. For a distance library, prefer `Result`/debug_assert. `vectors/mod.rs:279-283`.
- **D-8 (MEDIUM)** `nw/helpers.rs:9` — `Direction` in public signatures of re-exported fns but not re-exported → unnameable type for callers. `proj-pub-use-reexport`.
- **D-9 (LOW)** `simd/macros.rs:1-7` — "SIMD" types are scalar tuple structs (no `std::simd`; MSRV 1.94 allows it, `opt-simd-portable`); exported as public API. `simd/mod.rs:151,225` — `&Vec<T>` impls duplicate method bodies (`own-slice-over-vec`).
- **D-10 (LOW)** Doc/API misc: `sets/mod.rs:13-15` jaccard doc describes similarity, code returns `1 −` it; `sets/mod.rs:87-89` unreachable branch; `number/arithmetic.rs:147` `pow(exp as u32)` with negative exp → garbage; `:39-47` `abs`/`abs_diff` overflow at `i*_::MIN`; `_number.rs:118` fabricated lifetime on `type_name`; `_variants.rs:107` use `sqrt_recip`; `benches/inv-sqrt.rs` "quake_iii" doesn't implement Quake; `strings/mod.rs:15` `Penalties` fields `pub(crate)` no accessors; `strings/mod.rs:97` doc says penalty 1 but default `match_ = 0`; tie-break doc (`helpers.rs:91-92`) contradicts code (`:76`); `lib.rs:17` hardcoded `VERSION` → `env!("CARGO_PKG_VERSION")`; `#[allow]` → `#[expect(reason)]` (`lint-expect-over-allow`); stale "set publish to true" comment; README checkboxes stale; doc typos (`strings/mod.rs:76,139`, `helpers.rs:291`, `helpers.rs:67` x/y swap).
- **D-11 (LOW)** Tests: `test_simd.rs:36,44,77,85` threshold `EPSILON.sqrt() * actual` negative for dot products → flags every pair; should be `.abs()` [INFERENCE]; `:52,93` `&failures[..5]` panics on 1-4 failures. `test_sets.rs:19-37` dice assertions lack `.abs()`. `test_float.rs:102,107` docs say "non-negative", ranges ±1e10. `test_edits.rs` uses `assert_eq!(0, 1)` to force failure. No non-ASCII string tests anywhere (let B-4 ship).

## `abd-clam` CLI + integration tests

- **E-1 (MEDIUM)** `tests/common/data_gen.rs:33` — `tabular` reseeds `StdRng::seed_from_u64(42)` every call → the `for _ in 0..10` "random trials" in `tests/tree.rs:178,228` are 10× identical data; zero extra coverage. Thread a seed per iteration.
- **E-2 (MEDIUM)** `tests/strategies.rs:151` — `visited[c.center_index() + 1] = true` assumes partner is always `center+1`; not guaranteed by tree construction → wrong coverage marking, possible OOB. Read the leaf's actual second item.
- **E-3 (MEDIUM)** `tests/pancakes.rs:74` — `compressed_size` asserted `== 16` is the fat-pointer size (`size_of_val(&Box<[(u8,char)]>)`), not payload; all compression-ratio assertions (`compare_trees`, 0.68/0.51) measure pointer overhead. `:41` `i as u8` truncates for N > 255.
- **E-4 (MEDIUM)** `tests/cakes.rs:143`, `tests/pancakes.rs:394` — `check_hits` compares only distances, never item IDs; same distance multiset with different IDs passes. Compare `(id, dist)` sorted by `(dist, id)`.
- **E-5 (LOW)** Unseeded `rand::rng()` in `tests/pancakes.rs:191,291`, `tests/musals.rs:83` → flaky on failure (siblings seed 42).
- **E-6 (MEDIUM)** `main.rs:40` + ~20 sigs: `Result<(), Box<dyn Error + Send + Sync>>` → use `anyhow::Result` (`err-anyhow-app`). `tree/data/fasta.rs:7-37`: `.map_err(|e| e.to_string())` destroys source chain, no file/record context → `.with_context()` (`err-context-chain`, `err-source-chain`).
- **E-7 (LOW)** `commands/cakes.rs:74,99` — user-supplied `--algorithm` string used as filename (`/`/`..` escape `out_dir`). Sanitize.
- **E-8 (LOW)** `commands/musals.rs:~150` — `HashSet` collection → nondeterministic report/log order. `tree/mod.rs:159` — no-op `.map(|()| out_path)`. `tree/data/npy.rs:13-14`, `utils/reports.rs:89-90` — unused (`#[expect(unused)]`), delete. `commands/cakes.rs:61` — stale `unused` arm in `#[expect]`.
- **E-9 (LOW)** Test hygiene: vague names (`pancakes.rs:57,136,190,290`, `tree.rs:12,89`); `new`/`par_new` ~80-line copy-paste (`tree.rs:12-166`); `eprintln!` debug leftovers (`tree.rs:127-129,197-199`); always-failing print-hack assert `tree.rs:346` + stale doc comment `:300-303`; `&Vec<f32>` params unsuppressed (`tests/cakes.rs:12`, `tests/strategies.rs:11,27-28`); blanket `#![allow(dead_code, unused)]` (`tests/common/mod.rs:3`); error strings capitalized (`commands/mod.rs:~110`, `cakes.rs:44`, `musals.rs:97`, `utils/mod.rs:112`) — `err-lowercase-msg`; `#[non_exhaustive]` inert on crate-private bin enums; `partition_strategy: Option<String>` parsed late instead of clap `value_parser` (`type-no-stringly`); `TODO:` comments shipped (`main.rs:32`, `tree/mod.rs:209`).

## `symagen`

- **S-1** (MEDIUM) `random_edits.rs:83` — `len - len_delta` underflow; `% length` div-by-zero at 0 (`:59-60`); `are_we_there_yet` (`:85`) unbounded loop → hang when target unreachable. `num-overflow-explicit`, `err-result-over-panic`.
- **S-2** (MEDIUM) `random_edits.rs:120` — `max_distance - min_distance + U::ONE` wraps when `max < min` (reachable: `clump_radius < U::ONE`, `:172`).
- **S-3** (MEDIUM) `random_edits.rs:42-44` — `Ins` allowed when `min_len == max_len == length`, violating `max_len`.
- **S-4** (MEDIUM) `augmentation.rs:18-27` — docs: `error` = max euclidean distance; actual perturbation multiplicative → displacement `δ·‖point‖`, unbounded (`big` test: values to 100.1, `error = 0.2`). `data[0]` (`:19`) panics on empty; ragged rows silently truncated via `zip` (`:27`).
- **S-5** (MEDIUM) `random_data.rs:83` — `n_ball` underflow panic for `dim == 0`.
- **S-6** (MEDIUM) `random_edits.rs:22,44-60` — global `rand::random() % n`: modulo bias, unseedable; inconsistent with `random_data`'s injectable `&mut R`. Use `rng.random_range`.
- **S-7** (MEDIUM) Missing `#[must_use]`: `n_ball` (`random_data.rs:79`), `are_we_there_yet` (`random_edits.rs:79`), `create_batch` (`:107`). `api-must_use`.
- **S-8** (MEDIUM) Docs contradict signatures: `are_we_there_yet` documents nonexistent `min_len`/`max_len` (`:67-78`); `create_batch` omits `len_delta` + seed-append (`:126`); `generate_clumped_data` returns labels `"{i}x{j}"`, not "seed strings" (`:175`).
- **S-9** (MEDIUM) Zero runnable doctests in crate/README. `doc-examples-section`, `test-doctest-examples`.
- **S-10** (LOW) `lib.rs:8` hardcoded `VERSION` ×4 sources → `env!("CARGO_PKG_VERSION")`. (= W-6)
- **S-11** (LOW) `augmentation.rs:44-54` tests assert only length — tautological; distance property never checked. `test_random.rs:21` pins `== 10` vs `>= target` contract. `test_ball.rs:18,31` no tolerance, no uniformity check. `random_data.rs:39` `diff == 0` → NaN/`% 0`; `random_string` panics on empty alphabet / `min_len > max_len` (`:57-58`). `pub const PI` leaked (`random_data.rs:7`); two `TODO(Morgan)` shipped (`random_edits.rs:159,163`).

## `pypi/distances` + Python packaging

- **P-1** (HIGH) `strings.hamming` silently truncates mismatched-length strings (zip-prefix) while advertising scipy drop-in parity; scipy raises. `src/strings.rs:18-20` → `distances/src/strings/mod.rs:218`. Validate in wrapper.
- **P-2** (MEDIUM-HIGH) No Minkowski `p` validation: `p = 0` → `1/0` → inf/NaN silently; negative p nonsense (`src/vectors.rs:132,194-199,365-370` → `lp_norms.rs:243`). scipy requires `p ≥ 1`. `api-parse-dont-validate`.
- **P-3** (MEDIUM) Stub says `p: float` (`python/abd_distances/vectors.pyi:23`), Rust takes `i32` → runtime `TypeError` mypy accepts. Fix: `p: int`.
- **P-4** (MEDIUM) GIL held during rayon parallel sections (`src/utils.rs:228-239,255-267`) → blocks all Python threads. Wrap in `py.allow_threads`.
- **P-5** (MEDIUM) Post-`cast::<f64>()` `as_slice()` is always `Some` → every `None => Err("Non-contiguous")` arm in cast paths (`vectors.rs:47-113`, `simd.rs:32-133`) is dead code; silent-copy vs error policy inconsistent.
- **P-6** (MEDIUM) Coverage gaps: `conftest.py:33-61` integer fixtures (`data_i32/i64/u32/u64`) used by **no test**; no error-path tests (unknown metric, wrong type, non-contiguous, mismatched strings); `cityblock` alias untested. Integer dtypes computed in f32 (`vectors.rs:36-42`) — precision loss > 2²⁴ where scipy uses f64.
- **P-7** (LOW) `__init__.py:7` `setattr` alias invisible to `__all__`/stubs; doc errors (`vectors.rs:27` "Marco", `vectors.pyi:27` "similarity" vs distance, `test_vectors.py:1` copy-paste docstring); dead `impl FromPyObject for Scalar` (`utils.rs:22-33`); `$name:tt` → `$name:ident` (`vectors.rs:29`, `simd.rs:22`) — `macro-fragment-specifiers`; misleading `"Invalid type"` messages for contiguity (`simd.rs:34+`); redundant match arms (`simd.rs:171-174`); `metric.to_lowercase()` per call → `eq_ignore_ascii_case`; root `pyproject.toml:40-41` stale `[tool.uv.sources]` (`py-mbed`, `paper-cakes` not members); `pypi/distances/pyproject.toml` lacks `readme`/`license`; abi3 wheels (Py ≥3.8) vs `requires-python = ">=3.13"` mismatch.
- Version consistency across Cargo/pyproject/VERSION/`__init__`/bumpversion (1.0.4) is exemplary.

## Workspace / CI / tooling

- **W-1 (HIGH)** CI lint gate fails on master: pre-commit `cargo clippy --all --all-features -- -D warnings` errors on `clippy::empty_enums` — dead stubs `pub enum Action {}` at `bin/shell/commands/explore.rs:7`, `generate_data.rs:7`. Reproduced, rustc 1.100.1. Delete or implement.
- **W-2 (HIGH)** Tests don't compile without `--all-features`: `abd-clam/tests/{musals,pancakes,sequence}.rs` use feature-gated items without `#![cfg(feature = ...)]` (E0425/E0432/E0223); CI masks it. CONTRIBUTING's `cargo test --release --workspace` fails the same way. Feature-gate test files; document `--all-features`. `proj-feature-additive`, `test-cfg-test-module`.
- **W-3 (MEDIUM)** Unused workspace deps in root `Cargo.toml`: `serde-jsonlines`, `float_eq`, `ordered-float`, `abd-clam` (self-reference). Remove. `lint-cargo-lints`.
- **W-4 (MEDIUM)** `release.yml` + `python-distances-release.yml` publish on **every push** to main/master/dev, not tag-gated; `distances`/`symagen` are `publish = true`. Deprecated: `checkout@v3`, `upload-artifact@v3` (retired). `lint-and-test.yml`: no branch filter, no `concurrency:` cancel.
- **W-5 (MEDIUM)** README dead links: `crates/shell/README.md` (now `crates/abd-clam/src/bin/shell/`, `shell` feature), `python/distances/` (now `pypi/distances/`).
- **W-6 (LOW)** Redundant `homepage` (`abd-clam/Cargo.toml:16`, `symagen/Cargo.toml:12`); empty `docs/research-notes/`; `lto`/`codegen-units` commented out — enable before 1.0 (`opt-lto-release`); MSRV 1.94 declared, untested in CI (`proj-msrv-declare`); hardcoded `VERSION` consts (`distances/src/lib.rs:17`, `symagen/src/lib.rs:8`); transitive `proc-macro-error2` future-compat warning; pre-commit clippy lacks `--all-targets` (tests/benches unlinted in CI).

## Strengths

- Strong lint baseline: `unsafe_code = deny`, correctness deny, pedantic+nursery warn, `unwrap_used`/`expect_used`/`panic` warn — inherited everywhere via `[lints] workspace = true`. (B-7 is the single local override.)
- `cargo fmt` clean; clippy `--all-features --all-targets` otherwise near-clean.
- `distances`: `mul_add` accumulation, `total_cmp` for chebyshev, stringzilla oracle, broad `#[must_use]`, doctests, zero unsafe, clean SIMD macro isolation, optional BLAS.
- `abd-clam`: thorough docs (module headers, invariant WARNINGs), consistent feature gating, exhaustive `Search` dispatch, symmetric codec round-trip, good `named_algorithms` round-trip suite, `total_cmp` in tests, databuf decode re-attaches metrics (no drift).
- `symagen`: seedable API pattern (`random_tabular_seedable`, injectable `&mut R`) — right pattern; extend to `random_edits`.
- `pypi/distances`: clean module registration, correct maturin/abi3 layout, `py.typed` + stubs, scipy-parity test methodology, exemplary version consistency.
- Pre-commit: file hygiene, secret detection, ruff, mypy.

## Suggested fix order

1. **Red tests**: B-1 (`apply_edits` offset), B-2 (u32 folds) — both panic under `cargo test` today.
2. **Wrong-math**: B-3 (hausdorff ≡ 0), B-5 (cosine sign ×4), B-6 (bray_curtis), B-4/D-1 (non-ASCII strings + gap≠1), B-10 (float `max_val`).
3. **Unsafety/panics**: B-7 (delete unsafe), B-8 (empty-seq NW), B-9 (todo!()s), B-13 (pypi contiguity).
4. **Silent wrong results**: C-1/C-2 (BipolarSplit), C-3 (approx KnnBfs distance), C-4 (CostMatrix), P-1/P-2 (hamming, minkowski p).
5. **CI**: W-1 (unblock lint gate), W-2 (feature-gate tests), W-4 (tag-gated releases).
6. **Test hygiene**: E-1..E-5 (determinism, tautologies, wrong-metric assertions), D-11, S-11, P-6.
7. Remainder: docs/API/naming per-section above.
