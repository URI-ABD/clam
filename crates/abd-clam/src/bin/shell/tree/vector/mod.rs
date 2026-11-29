//! Trees built over vector data, under a choice of vector metric.

use std::{collections::HashSet, path::Path};

use abd_clam::{
    Cakes, PartitionStrategy, Tree,
    cakes::{MeasurableSearchQuality, Search},
    common_metrics,
};

use crate::{
    tree::data::{ShellDataType, npy::read_npy_generic as read_npy, shuffle_and_truncate},
    utils::{SearchBencher, SearchHits},
};

use super::TreeType;

/// The error type used throughout the shell.
type Error = Box<dyn std::error::Error + Send + Sync>;

/// The metrics that can be used with vector data.
#[derive(Debug, Clone, Copy)]
pub enum VectorMetric {
    /// The Euclidean distance.
    Euclidean,
    /// The cosine distance.
    Cosine,
}

impl VectorMetric {
    /// The metric function for `f64` vectors.
    fn f64(self) -> fn(&Vec<f64>, &Vec<f64>) -> f64 {
        match self {
            Self::Euclidean => common_metrics::euclidean,
            Self::Cosine => common_metrics::cosine,
        }
    }

    /// The metric function for `f32` vectors.
    fn f32(self) -> fn(&Vec<f32>, &Vec<f32>) -> f32 {
        match self {
            Self::Euclidean => common_metrics::euclidean,
            Self::Cosine => common_metrics::cosine,
        }
    }
}

impl core::fmt::Display for VectorMetric {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{}",
            match self {
                Self::Euclidean => "Euclidean",
                Self::Cosine => "Cosine",
            }
        )
    }
}

/// Trees for vector data. The metric is not stored; it is supplied by the owning [`ShellTree`](super::ShellTree) variant.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum VectorTree {
    /// Vectors are represented as `Vec<f64>`s and the distance values are `f64`s.
    F64(TreeType<usize, Vec<f64>, f64>),
    /// Vectors are represented as `Vec<f32>`s and the distance values are `f32`s.
    F32(TreeType<usize, Vec<f32>, f32>),
}

impl databuf::Encode for VectorTree {
    fn encode<const CONFIG: u16>(&self, buffer: &mut (impl std::io::Write + ?Sized)) -> std::io::Result<()> {
        match self {
            Self::F64(tree) => {
                b"F64".encode::<CONFIG>(buffer)?;
                tree.encode::<CONFIG>(buffer)
            }
            Self::F32(tree) => {
                b"F32".encode::<CONFIG>(buffer)?;
                tree.encode::<CONFIG>(buffer)
            }
        }
    }
}

/// Reads at most `num_queries` queries from the `npy` file at `path`.
fn read_queries<T: ndarray_npy::ReadableElement + Clone>(path: &impl AsRef<Path>, num_queries: Option<usize>) -> Result<Vec<Vec<T>>, Error> {
    let mut queries = read_npy::<_, T>(path)?;
    if let Some(num) = num_queries {
        queries.truncate(num);
    }
    Ok(queries)
}

/// Reads, shuffles and truncates the data, and builds a tree over it.
fn build_tree<T: ndarray_npy::ReadableElement + Clone + abd_clam::DistanceValue + Send + Sync, R: rand::Rng>(
    data_path: &impl AsRef<Path>,
    metric: fn(&Vec<T>, &Vec<T>) -> T,
    rng: &mut R,
    num_samples: Option<usize>,
    strategy: &PartitionStrategy,
) -> Result<TreeType<usize, Vec<T>, T>, Error> {
    let data = read_npy::<_, T>(data_path)?;
    let data = data.into_iter().enumerate().collect(); // Convert to (index, vector) pairs.
    let data = shuffle_and_truncate(data, rng, num_samples);
    Ok(Tree::par_new(data, metric, &|_| (), &|c| c.cardinality() > 2, strategy)?)
}

impl VectorTree {
    /// Decodes a tree from the buffer and attaches the given metric to it.
    ///
    /// # Errors
    ///
    /// * If the buffer does not contain a valid tree.
    pub fn decode_with_metric<const CONFIG: u16>(buffer: &mut &[u8], metric: VectorMetric) -> databuf::Result<Self> {
        use databuf::Decode;

        // Decode the variant name first to determine which variant to decode.
        let variant = <[u8; 3]>::decode::<CONFIG>(buffer)?;
        match &variant {
            b"F64" => Ok(Self::F64(Tree::decode::<CONFIG>(buffer)?.with_metric(metric.f64()))),
            b"F32" => Ok(Self::F32(Tree::decode::<CONFIG>(buffer)?.with_metric(metric.f32()))),
            _ => Err(format!("Invalid variant for VectorTree: {variant:?}. Expected one of: F64, F32").into()),
        }
    }

    /// Build the tree from the given data and data type.
    ///
    /// # Arguments
    ///
    /// * `data_path` - The path to the input data file.
    /// * `data_type` - The data type to use for building the tree.
    /// * `metric` - The metric to use for building the tree.
    /// * `rng` - The random number generator to use.
    /// * `num_samples` - The number of samples to read from the input data file. If `None`, read all samples.
    /// * `strategy` - The partition strategy to use for building the tree.
    ///
    /// # Errors
    ///
    /// * If the input data file cannot be read or parsed.
    /// * If the data type is not compatible with the metric.
    pub fn build<P: AsRef<Path>, R: rand::Rng>(
        data_path: &P,
        data_type: &ShellDataType,
        metric: VectorMetric,
        rng: &mut R,
        num_samples: Option<usize>,
        strategy: &PartitionStrategy,
    ) -> Result<Self, Error> {
        match data_type {
            ShellDataType::F64 => build_tree(data_path, metric.f64(), rng, num_samples, strategy).map(Self::F64),
            ShellDataType::F32 => build_tree(data_path, metric.f32(), rng, num_samples, strategy).map(Self::F32),
            _ => Err(format!("Invalid data type for building a tree with the {metric} metric: {data_type:?}. Expected one of: 'F64', 'F32'").into()),
        }
    }

    /// Searches the tree using the given algorithm and path to the query data.
    pub fn search<P: AsRef<Path>>(&self, algorithm: &str, queries_path: &P, num_queries: Option<usize>) -> Result<SearchHits, Error> {
        match self {
            Self::F64(tree) => {
                let algorithm = algorithm.parse::<Cakes<f64>>()?;
                let queries = read_queries::<f64>(queries_path, num_queries)?;
                Ok(SearchHits::F64(algorithm.par_batch_search(tree, &queries)))
            }
            Self::F32(tree) => {
                let algorithm = algorithm.parse::<Cakes<f32>>()?;
                let queries = read_queries::<f32>(queries_path, num_queries)?;
                Ok(SearchHits::F32(algorithm.par_batch_search(tree, &queries)))
            }
        }
    }

    /// Benchmark the algorithm using the given queries and quality metrics.
    pub fn bench<P: AsRef<Path>>(
        &self,
        algorithm: &str,
        queries_path: &P,
        num_queries: Option<usize>,
        quality_metrics: HashSet<MeasurableSearchQuality>,
    ) -> Result<SearchBencher, Error> {
        match self {
            Self::F64(tree) => {
                let algorithm = algorithm.parse::<Cakes<f64>>()?;
                let queries = read_queries::<f64>(queries_path, num_queries)?;
                super::bench_tree(tree, &queries, &algorithm, quality_metrics)
            }
            Self::F32(tree) => {
                let algorithm = algorithm.parse::<Cakes<f32>>()?;
                let queries = read_queries::<f32>(queries_path, num_queries)?;
                super::bench_tree(tree, &queries, &algorithm, quality_metrics)
            }
        }
    }
}
