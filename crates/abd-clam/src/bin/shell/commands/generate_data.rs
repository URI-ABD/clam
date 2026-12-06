//! Generate random data for tests and benchmarks.

use clap::Subcommand;

/// Generate random data or augment existing data with similar points.
#[expect(clippy::empty_enums, reason = "Placeholder subcommand; implementation deferred.")]
#[derive(Subcommand, Debug)]
pub enum Action {}
