"""
Demo: Hybrid Graph RAG with LadybugDB
======================================
Self-contained example that creates a small knowledge base,
ingests sample documents, runs graph algorithms, and performs
hybrid retrieval queries.

Run:
    pip install real_ladybug sentence-transformers
    python demo.py
"""

from hybrid_graph_rag import HybridGraphRAG

# ---------------------------------------------------------------------------
# Sample documents (inline for demo purposes)
# ---------------------------------------------------------------------------

SAMPLE_DOCS = {
    "auth_system.md": """\
# Authentication System

The Authentication Service handles user login, token generation, and session
management. It uses JWT tokens signed with RS256 for stateless authentication.

When a user logs in, the Authentication Service validates credentials against
the User Database and issues an access token (15-minute TTL) and a refresh
token (7-day TTL). The Rate Limiter checks login attempts to prevent brute
force attacks.

The Token Validator middleware runs on every API request. It verifies the JWT
signature, checks expiration, and extracts the User Context for downstream
services. If validation fails, it returns a 401 response.

Session Management tracks active sessions per user. When a user logs out,
Session Management revokes the refresh token and invalidates all active
sessions for that device.
""",
    "rate_limiting.md": """\
# Rate Limiting Architecture

The Rate Limiter protects the API Gateway from abuse. It implements a sliding
window algorithm with configurable thresholds per endpoint.

Rate Limiter integrates with the Authentication Service to apply different
limits based on user tier: free users get 100 requests per minute, premium
users get 1000 requests per minute.

When the Rate Limiter detects excessive traffic, it works with the Circuit
Breaker to shed load. The Circuit Breaker opens after 50 consecutive failures
and enters a half-open state after 30 seconds.

The Monitoring Dashboard displays real-time rate limiting metrics. Operations
teams use the Monitoring Dashboard to adjust thresholds during traffic spikes.
The Alert Manager sends notifications to the on-call engineer when rate
limiting triggers exceed baseline by 3x.
""",
    "data_pipeline.md": """\
# Data Pipeline

The Data Pipeline ingests events from the Message Queue and transforms them
for storage in the Analytics Database. It processes approximately 50,000
events per second during peak hours.

The Schema Registry validates event schemas before ingestion. When the Schema
Registry detects a schema violation, it routes the event to the Dead Letter
Queue for manual inspection.

The Data Pipeline uses the Checkpoint Manager to track processing progress.
If the Data Pipeline crashes, it resumes from the last checkpoint rather than
reprocessing all events.

The Analytics Database stores processed events in columnar format for fast
aggregation queries. The Query Optimizer in the Analytics Database uses
statistics from the Data Pipeline to choose execution plans.
""",
}

# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------


def main():
    print("=" * 60)
    print("  Hybrid Graph RAG Demo with LadybugDB")
    print("=" * 60)

    # 1. Initialize
    print("\n[1] Creating knowledge graph...")
    rag = HybridGraphRAG("demo_knowledge.lbug")

    # 2. Ingest sample documents
    print("[2] Ingesting sample documents...")
    for name, content in SAMPLE_DOCS.items():
        rag.ingest_text(content, source=name)
        print(f"    - {name}")

    # 3. Compute graph scores
    print("[3] Computing PageRank and Louvain communities...")
    rag.compute_graph_scores()

    # 4. Build similarity links between chunks
    print("[4] Computing chunk similarity links...")
    rag.compute_similar_chunks(top_k=3)

    # 5. Print stats
    stats = rag.stats()
    print(f"\n[Stats] Knowledge graph:")
    print(f"    Chunks:    {stats['chunks']}")
    print(f"    Entities:  {stats['entities']}")
    print(f"    Mentions:  {stats['mentions']}")
    print(f"    Relations: {stats['relations']}")

    # 6. Run sample queries
    queries = [
        "How does authentication interact with rate limiting?",
        "What happens when the data pipeline crashes?",
        "How does the monitoring system detect problems?",
    ]

    for question in queries:
        print(f"\n{'=' * 60}")
        print(f"  Query: {question}")
        print("=" * 60)

        results = rag.query(question, top_k=5)

        print(f"\nTop {len(results)} results (RRF-fused):\n")
        for i, r in enumerate(results, 1):
            preview = r.text[:100].replace("\n", " ")
            print(f"  {i}. [{r.source}] score={r.score:.4f}")
            print(f"     {preview}...")

        # Build LLM context
        context = rag.build_context(results, max_tokens_estimate=2000)
        print(f"\n  Context length: {len(context)} chars")
        print(f"  (Ready to send to LLM)")

    # 7. Show community structure
    print(f"\n{'=' * 60}")
    print("  Community Structure (Louvain)")
    print("=" * 60)
    communities = rag.get_community_summary_context("")
    for c in communities:
        labels = ", ".join(c["entity_labels"][:8])
        extra = f" + {len(c['entity_labels']) - 8} more" if len(c["entity_labels"]) > 8 else ""
        print(f"\n  Community {c['community_id']}:")
        print(f"    Members: {c['member_count']}")
        print(f"    PageRank sum: {c['total_pagerank']:.4f}")
        print(f"    Entities: {labels}{extra}")

    print(f"\n{'=' * 60}")
    print("  Demo complete!")
    print("=" * 60)

    # Cleanup demo database
    import os
    os.remove("demo_knowledge.lbug")
    print("  (Cleaned up demo_knowledge.lbug)")


if __name__ == "__main__":
    main()
