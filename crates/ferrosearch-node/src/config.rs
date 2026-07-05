//! CLI definition and runtime configuration.

use clap::{Args, Parser, Subcommand};

/// FerroSearch — a hybrid BM25 + HNSW search engine.
#[derive(Parser, Debug)]
#[command(name = "ferrosearch", version, about)]
pub struct Cli {
    /// Subcommand to run.
    #[command(subcommand)]
    pub command: Command,
}

/// Available subcommands.
#[derive(Subcommand, Debug)]
pub enum Command {
    /// Run the GraphQL/HTTP server.
    Serve(ServeArgs),
    /// Index a synthetic corpus and print sample search results.
    Demo(DemoArgs),
    /// Micro-benchmark indexing and query throughput.
    Bench(DemoArgs),
}

/// Arguments for `serve`.
#[derive(Args, Debug, Clone)]
pub struct ServeArgs {
    /// Bind address, e.g. `0.0.0.0:8080`.
    #[arg(long, env = "FERROSEARCH_BIND", default_value = "0.0.0.0:8080")]
    pub bind: String,

    /// Ingest rate limit (documents/second) token-bucket capacity.
    #[arg(long, env = "FERROSEARCH_RATE_CAPACITY", default_value_t = 8192.0)]
    pub rate_capacity: f64,

    /// Ingest rate limit refill (documents/second).
    #[arg(long, env = "FERROSEARCH_RATE_REFILL", default_value_t = 8192.0)]
    pub rate_refill: f64,

    /// Optionally seed a synthetic corpus of this size on startup.
    #[arg(long, env = "FERROSEARCH_SEED", default_value_t = 0)]
    pub seed_docs: u64,

    /// Embedding dimensionality for seeded/synthetic documents.
    #[arg(long, env = "FERROSEARCH_DIM", default_value_t = 32)]
    pub dim: usize,
}

impl Default for ServeArgs {
    fn default() -> Self {
        Self {
            bind: "0.0.0.0:8080".to_string(),
            rate_capacity: 8192.0,
            rate_refill: 8192.0,
            seed_docs: 0,
            dim: 32,
        }
    }
}

/// Arguments for `demo` / `bench`.
#[derive(Args, Debug, Clone)]
pub struct DemoArgs {
    /// Number of synthetic documents.
    #[arg(long, default_value_t = 2000)]
    pub docs: u64,

    /// Words per synthetic document.
    #[arg(long, default_value_t = 24)]
    pub words: usize,

    /// Embedding dimensionality.
    #[arg(long, default_value_t = 32)]
    pub dim: usize,

    /// Number of queries to run (bench) / print (demo).
    #[arg(long, default_value_t = 5)]
    pub queries: u64,
}

impl Default for DemoArgs {
    fn default() -> Self {
        Self {
            docs: 2000,
            words: 24,
            dim: 32,
            queries: 5,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_verifies() {
        Cli::command().debug_assert();
    }

    #[test]
    fn parses_serve() {
        let cli =
            Cli::try_parse_from(["ferrosearch", "serve", "--bind", "127.0.0.1:9000"]).unwrap();
        match cli.command {
            Command::Serve(a) => assert_eq!(a.bind, "127.0.0.1:9000"),
            _ => panic!("expected serve"),
        }
    }

    #[test]
    fn defaults_are_sane() {
        let s = ServeArgs::default();
        assert!(s.rate_capacity > 0.0);
        let d = DemoArgs::default();
        assert!(d.docs > 0 && d.dim > 0);
    }
}
