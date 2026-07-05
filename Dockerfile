# syntax=docker/dockerfile:1

# ---- Build stage ----
FROM rust:1.89-slim AS builder
WORKDIR /app

# Cache dependencies first.
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/app/target \
    cargo build --release -p ferrosearch-node && \
    cp target/release/ferrosearch /usr/local/bin/ferrosearch

# ---- Runtime stage ----
FROM debian:bookworm-slim AS runtime
RUN groupadd --gid 10001 ferro && \
    useradd --uid 10001 --gid ferro --no-create-home --shell /usr/sbin/nologin ferro
COPY --from=builder /usr/local/bin/ferrosearch /usr/local/bin/ferrosearch
USER 10001:10001
EXPOSE 8080
ENV FERROSEARCH_BIND=0.0.0.0:8080 RUST_LOG=info,ferrosearch=debug
ENTRYPOINT ["/usr/local/bin/ferrosearch"]
CMD ["serve"]
