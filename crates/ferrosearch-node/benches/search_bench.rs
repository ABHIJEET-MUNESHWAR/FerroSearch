//! Criterion micro-benchmarks for indexing and hybrid query serving.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

use ferrosearch_infra::CorpusGenerator;
use ferrosearch_node::startup::build_engine;
use ferrosearch_types::{SearchMode, SearchQuery};

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
}

fn bench_index(c: &mut Criterion) {
    let rt = runtime();
    let mut group = c.benchmark_group("index");
    for &docs in &[500u64, 2000] {
        group.throughput(Throughput::Elements(docs));
        group.bench_with_input(BenchmarkId::from_parameter(docs), &docs, |b, &docs| {
            b.iter_batched(
                || CorpusGenerator::new(32).corpus(docs, 24),
                |corpus| {
                    let (engine, _events) = build_engine(1e12, 1e12);
                    rt.block_on(async { engine.index_batch(corpus).await.unwrap() })
                },
                criterion::BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

fn bench_query(c: &mut Criterion) {
    let rt = runtime();
    let generator = CorpusGenerator::new(32);
    let (engine, _events) = build_engine(1e12, 1e12);
    rt.block_on(async {
        engine
            .index_batch(generator.corpus(4000, 24))
            .await
            .unwrap();
    });

    let query = SearchQuery::new(
        generator.document(7, 6).indexable_text(),
        Some(generator.embedding(7)),
        SearchMode::Hybrid,
        10,
    );

    let mut group = c.benchmark_group("query");
    group.bench_function("hybrid_top10", |b| {
        b.iter(|| rt.block_on(async { engine.search(&query).await.unwrap() }));
    });
    group.finish();
}

criterion_group!(benches, bench_index, bench_query);
criterion_main!(benches);
