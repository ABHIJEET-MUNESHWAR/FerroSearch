//! A broadcast [`EventSink`] + [`SearchEventStream`] backed by a Tokio broadcast
//! channel. One instance serves both the write side (publish) and the read side
//! (subscribe) of the CQRS split.

use async_trait::async_trait;
use futures::stream::BoxStream;
use futures::StreamExt;
use tokio::sync::broadcast;
use tokio_stream::wrappers::BroadcastStream;

use ferrosearch_core::{EventSink, SearchEvent, SearchEventStream};

/// A fan-out event bus. Lagging subscribers drop the oldest events rather than
/// blocking the publisher, keeping the ingest path non-blocking.
pub struct BroadcastEventSink {
    tx: broadcast::Sender<SearchEvent>,
}

impl BroadcastEventSink {
    /// Creates a bus with the given channel capacity.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let (tx, _rx) = broadcast::channel(capacity);
        Self { tx }
    }

    /// Current number of active subscribers.
    #[must_use]
    pub fn subscriber_count(&self) -> usize {
        self.tx.receiver_count()
    }
}

impl Default for BroadcastEventSink {
    fn default() -> Self {
        Self::new(1024)
    }
}

#[async_trait]
impl EventSink for BroadcastEventSink {
    async fn publish(&self, event: SearchEvent) {
        // A send error only means there are no subscribers; that is fine.
        let _ = self.tx.send(event);
    }
}

impl SearchEventStream for BroadcastEventSink {
    fn subscribe(&self) -> BoxStream<'static, SearchEvent> {
        BroadcastStream::new(self.tx.subscribe())
            .filter_map(|r| async move { r.ok() })
            .boxed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrosearch_types::DocId;

    #[tokio::test]
    async fn delivers_events_to_subscribers() {
        let bus = BroadcastEventSink::new(8);
        let mut sub = bus.subscribe();
        bus.publish(SearchEvent::DocumentIndexed {
            doc_id: DocId(1),
            vectorized: true,
            at: chrono::Utc::now(),
        })
        .await;
        let ev = sub.next().await.unwrap();
        assert_eq!(ev.kind(), "document_indexed");
    }

    #[tokio::test]
    async fn publish_without_subscribers_is_ok() {
        let bus = BroadcastEventSink::new(8);
        assert_eq!(bus.subscriber_count(), 0);
        bus.publish(SearchEvent::QueryServed {
            mode: ferrosearch_types::SearchMode::Hybrid,
            hits: 0,
            elapsed_micros: 1,
            at: chrono::Utc::now(),
        })
        .await;
    }
}
