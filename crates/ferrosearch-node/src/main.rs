//! FerroSearch binary entry point.

use std::time::Instant;

use anyhow::Result;
use clap::Parser;

use ferrosearch_infra::CorpusGenerator;
use ferrosearch_node::config::{Cli, Command, DemoArgs};
use ferrosearch_node::startup::{build_engine, build_schema_for, run_server, seed_corpus};
use ferrosearch_node::telemetry::{init_tracing, install_metrics, test_metrics_handle};
use ferrosearch_types::{SearchMode, SearchQuery};

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    init_tracing();
    let cli = Cli::parse();

    match cli.command {
        Command::Serve(args) => {
            let metrics = install_metrics()?;
            let (engine, events) = build_engine(args.rate_capacity, args.rate_refill);
            let seeded = seed_corpus(&engine, args.seed_docs, args.dim, 24).await?;
            if seeded > 0 {
                tracing::info!(seeded, "seeded synthetic corpus");
            }
            let schema = build_schema_for(engine, events, args.seed_docs);
            run_server(&args, schema, metrics).await?;
        }
        Command::Demo(args) => run_demo(args).await?,
        Command::Bench(args) => run_bench(args).await?,
    }
    Ok(())
}

async fn run_demo(args: DemoArgs) -> Result<()> {
    let _ = test_metrics_handle();
    let (engine, _events) = build_engine(1e9, 1e9);
    let seeded = seed_corpus(&engine, args.docs, args.dim, args.words).await?;
    let stats = engine.stats().await?;
    println!(
        "Indexed {seeded} documents ({} terms).",
        stats.lexical.term_count
    );

    let generator = CorpusGenerator::new(args.dim);
    for i in 0..args.queries {
        let probe = generator.document(i * 7 + 1, 6);
        let query = SearchQuery::new(
            probe.indexable_text(),
            Some(generator.embedding(i * 7 + 1)),
            SearchMode::Hybrid,
            5,
        );
        let results = engine.search(&query).await?;
        println!(
            "\nQuery {i}: \"{}\" -> {} hits in {} us",
            truncate(&query.text, 48),
            results.len(),
            results.elapsed_micros
        );
        for (rank, hit) in results.hits.iter().enumerate() {
            println!(
                "  {}. {} score={:.4} (lex={:?} vec={:?})",
                rank + 1,
                hit.external_id.0,
                hit.score.value(),
                hit.lexical_score.map(|s| s.value()),
                hit.vector_score.map(|s| s.value()),
            );
        }
    }
    Ok(())
}

async fn run_bench(args: DemoArgs) -> Result<()> {
    let (engine, _events) = build_engine(1e9, 1e9);

    let generator = CorpusGenerator::new(args.dim);
    let corpus = generator.corpus(args.docs, args.words);
    let start = Instant::now();
    let n = engine.index_batch(corpus).await?;
    let index_elapsed = start.elapsed();
    println!(
        "Indexed {n} docs in {:.2?} ({:.0} docs/s)",
        index_elapsed,
        n as f64 / index_elapsed.as_secs_f64().max(1e-9)
    );

    let queries: Vec<SearchQuery> = (0..args.queries)
        .map(|i| {
            SearchQuery::new(
                generator.document(i * 3 + 1, 6).indexable_text(),
                Some(generator.embedding(i * 3 + 1)),
                SearchMode::Hybrid,
                10,
            )
        })
        .collect();

    let start = Instant::now();
    let mut total_hits = 0usize;
    for q in &queries {
        total_hits += engine.search(q).await?.len();
    }
    let query_elapsed = start.elapsed();
    let per_query = query_elapsed.as_micros() as f64 / args.queries.max(1) as f64;
    println!(
        "Ran {} queries in {:.2?} ({:.1} us/query, {total_hits} total hits)",
        args.queries, query_elapsed, per_query
    );
    Ok(())
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push('…');
        out
    }
}
