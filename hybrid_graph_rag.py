"""
Hybrid Graph RAG with LadybugDB
================================
A complete implementation combining vector search, graph traversal,
PageRank ranking, and Louvain community detection in a single
embedded database.

Requirements:
    pip install real_ladybug sentence-transformers

Usage:
    rag = HybridGraphRAG("knowledge.lbug")
    rag.ingest_documents(["doc1.md", "doc2.md"])
    rag.compute_graph_scores()
    results = rag.query("How does authentication work?")
    context = rag.build_context(results)
"""

from __future__ import annotations

import hashlib
import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import real_ladybug as lb
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ChunkRecord:
    id: str
    text: str
    source: str
    position: int
    embedding: list[float]


@dataclass
class EntityRecord:
    id: str
    label: str
    entity_type: str
    description: str
    embedding: list[float]


@dataclass
class RetrievalResult:
    chunk_id: str
    text: str
    source: str
    score: float
    method: str  # "vector", "graph", or "fused"
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

SCHEMA_DDL = textwrap.dedent("""\
    CREATE NODE TABLE IF NOT EXISTS Chunk(
        id STRING PRIMARY KEY,
        text STRING,
        source STRING,
        position INT64,
        embedding FLOAT[384]
    );

    CREATE NODE TABLE IF NOT EXISTS Entity(
        id STRING PRIMARY KEY,
        label STRING,
        entity_type STRING,
        description STRING,
        embedding FLOAT[384],
        pagerank DOUBLE DEFAULT 0.0,
        community_id INT64 DEFAULT -1
    );

    CREATE REL TABLE IF NOT EXISTS MENTIONS(
        FROM Chunk TO Entity,
        confidence DOUBLE DEFAULT 1.0
    );

    CREATE REL TABLE IF NOT EXISTS RELATES_TO(
        FROM Entity TO Entity,
        relation STRING,
        weight DOUBLE DEFAULT 1.0
    );

    CREATE REL TABLE IF NOT EXISTS NEXT_CHUNK(
        FROM Chunk TO Chunk
    );

    CREATE REL TABLE IF NOT EXISTS SIMILAR(
        FROM Chunk TO Chunk,
        similarity DOUBLE
    );
""")

VECTOR_INDEX_DDL = [
    textwrap.dedent("""\
        CREATE VECTOR INDEX IF NOT EXISTS idx_chunk_embedding
        ON Chunk(embedding)
        USING HNSW
        WITH (metric = 'cosine', m = 16, ef_construction = 200, ef_search = 100);
    """),
    textwrap.dedent("""\
        CREATE VECTOR INDEX IF NOT EXISTS idx_entity_embedding
        ON Entity(embedding)
        USING HNSW
        WITH (metric = 'cosine', m = 16, ef_construction = 200, ef_search = 100);
    """),
]


# ---------------------------------------------------------------------------
# Chunking helpers
# ---------------------------------------------------------------------------

def _make_id(*parts: str) -> str:
    """Deterministic short hash from string parts."""
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def chunk_text(text: str, max_chars: int = 2048, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph boundaries."""
    paragraphs = re.split(r"\n{2,}", text.strip())
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 > max_chars and current:
            chunks.append(current.strip())
            # keep overlap from end of current chunk
            current = current[-overlap:] + "\n\n" + para if overlap else para
        else:
            current = current + "\n\n" + para if current else para

    if current.strip():
        chunks.append(current.strip())

    return chunks


def extract_entities_simple(text: str) -> list[tuple[str, str]]:
    """Lightweight noun-phrase entity extraction (no ML dependencies).

    Returns (label, entity_type) pairs. For production use, replace with
    SpaCy NER or an LLM-based extractor.
    """
    # Extract capitalised noun phrases as candidate entities
    patterns = [
        (r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", "CONCEPT"),   # multi-word
        (r"\b([A-Z][a-zA-Z]{3,})\b", "TERM"),                     # single word
    ]
    seen: set[str] = set()
    entities: list[tuple[str, str]] = []
    for pat, etype in patterns:
        for m in re.finditer(pat, text):
            label = m.group(1)
            if label not in seen and label not in ("The", "This", "That", "When",
                                                    "Where", "Which", "What",
                                                    "How", "Why", "Here"):
                seen.add(label)
                entities.append((label, etype))
    return entities


def extract_relations_simple(
    entities: list[tuple[str, str]], text: str
) -> list[tuple[str, str, str]]:
    """Co-occurrence based relation extraction.

    Two entities that appear in the same sentence are linked with
    'co_occurs_with'. For production, use dependency parsing or an LLM.
    """
    sentences = re.split(r"[.!?]\s+", text)
    relations: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    entity_labels = [e[0] for e in entities]

    for sentence in sentences:
        present = [e for e in entity_labels if e in sentence]
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                pair = (min(a, b), max(a, b))
                if pair not in seen:
                    seen.add(pair)
                    relations.append((a, b, "co_occurs_with"))

    return relations


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def rrf_fusion(
    *ranked_lists: list[RetrievalResult],
    k: int = 60,
) -> list[RetrievalResult]:
    """Merge multiple ranked result lists using Reciprocal Rank Fusion.

    score(item) = sum over each list of 1 / (rank + k)
    """
    scores: dict[str, float] = {}
    best_result: dict[str, RetrievalResult] = {}

    for ranked_list in ranked_lists:
        for rank, result in enumerate(ranked_list, start=1):
            rrf_score = 1.0 / (rank + k)
            scores[result.chunk_id] = scores.get(result.chunk_id, 0.0) + rrf_score
            if result.chunk_id not in best_result:
                best_result[result.chunk_id] = result

    fused: list[RetrievalResult] = []
    for chunk_id, score in sorted(scores.items(), key=lambda x: -x[1]):
        r = best_result[chunk_id]
        fused.append(RetrievalResult(
            chunk_id=r.chunk_id,
            text=r.text,
            source=r.source,
            score=score,
            method="fused",
            metadata=r.metadata,
        ))
    return fused


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class HybridGraphRAG:
    """Hybrid Graph RAG backed by a single LadybugDB file.

    Combines:
    - HNSW vector search (semantic similarity)
    - Cypher graph traversal (structural context)
    - PageRank (importance ranking)
    - Louvain communities (topic scoping)
    - RRF fusion (result merging)
    """

    def __init__(
        self,
        db_path: str,
        model_name: str = "all-MiniLM-L6-v2",
        embedding_dim: int = 384,
    ):
        self.db_path = db_path
        self.embedding_dim = embedding_dim
        self.db = lb.Database(db_path)
        self.conn = lb.Connection(self.db)
        self.model = SentenceTransformer(model_name)
        self._init_schema()

    # -- Setup ---------------------------------------------------------------

    def _init_schema(self):
        """Create node/rel tables and vector indexes."""
        for stmt in SCHEMA_DDL.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                self.conn.execute(stmt + ";")
        for idx_ddl in VECTOR_INDEX_DDL:
            self.conn.execute(idx_ddl)

    def _load_extensions(self):
        """Load the algo extension for PageRank / Louvain."""
        self.conn.execute("INSTALL algo;")
        self.conn.execute("LOAD algo;")

    # -- Ingestion -----------------------------------------------------------

    def ingest_text(self, text: str, source: str = "unknown"):
        """Ingest a single document: chunk, extract entities, build graph."""
        chunks = chunk_text(text)
        chunk_ids: list[str] = []

        # Insert chunks
        for pos, chunk_text_str in enumerate(chunks):
            cid = _make_id(source, str(pos))
            embedding = self.model.encode(chunk_text_str).tolist()
            self.conn.execute(
                """
                MERGE (c:Chunk {id: $id})
                ON CREATE SET c.text = $text,
                              c.source = $source,
                              c.position = $pos,
                              c.embedding = $emb
                """,
                parameters={
                    "id": cid,
                    "text": chunk_text_str,
                    "source": source,
                    "pos": pos,
                    "emb": embedding,
                },
            )
            chunk_ids.append(cid)

        # Link adjacent chunks
        for i in range(len(chunk_ids) - 1):
            self.conn.execute(
                """
                MATCH (a:Chunk {id: $a}), (b:Chunk {id: $b})
                MERGE (a)-[:NEXT_CHUNK]->(b)
                """,
                parameters={"a": chunk_ids[i], "b": chunk_ids[i + 1]},
            )

        # Extract and insert entities
        all_entities = extract_entities_simple(text)
        entity_ids: dict[str, str] = {}

        for label, etype in all_entities:
            eid = _make_id("entity", label.lower())
            embedding = self.model.encode(label).tolist()
            self.conn.execute(
                """
                MERGE (e:Entity {id: $id})
                ON CREATE SET e.label = $label,
                              e.entity_type = $etype,
                              e.description = $label,
                              e.embedding = $emb
                """,
                parameters={
                    "id": eid,
                    "label": label,
                    "etype": etype,
                    "emb": embedding,
                },
            )
            entity_ids[label] = eid

        # Link chunks to mentioned entities
        for pos, chunk_text_str in enumerate(chunks):
            cid = chunk_ids[pos]
            for label, _ in all_entities:
                if label in chunk_text_str:
                    self.conn.execute(
                        """
                        MATCH (c:Chunk {id: $cid}), (e:Entity {id: $eid})
                        MERGE (c)-[:MENTIONS]->(e)
                        """,
                        parameters={"cid": cid, "eid": entity_ids[label]},
                    )

        # Extract and insert relations
        relations = extract_relations_simple(all_entities, text)
        for src_label, dst_label, rel_type in relations:
            self.conn.execute(
                """
                MATCH (a:Entity {id: $a}), (b:Entity {id: $b})
                MERGE (a)-[:RELATES_TO {relation: $rel}]->(b)
                """,
                parameters={
                    "a": entity_ids[src_label],
                    "b": entity_ids[dst_label],
                    "rel": rel_type,
                },
            )

    def ingest_documents(self, paths: list[str]):
        """Ingest multiple documents from file paths."""
        for path_str in paths:
            path = Path(path_str)
            text = path.read_text(encoding="utf-8")
            self.ingest_text(text, source=path.name)

    # -- Graph scores --------------------------------------------------------

    def compute_graph_scores(self):
        """Run PageRank and Louvain on the entity graph.

        Call this after ingesting all documents.
        """
        self._load_extensions()

        # Project entity graph
        self.conn.execute(
            "CALL PROJECT_GRAPH('entity_graph', ['Entity'], ['RELATES_TO']);"
        )

        # PageRank
        results = self.conn.execute(
            """
            CALL page_rank('entity_graph', dampingFactor := 0.85, maxIterations := 20)
            RETURN node.id AS id, rank;
            """
        )
        for row in results:
            self.conn.execute(
                "MATCH (e:Entity {id: $id}) SET e.pagerank = $rank;",
                parameters={"id": row[0], "rank": row[1]},
            )

        # Louvain community detection
        results = self.conn.execute(
            """
            CALL louvain('entity_graph')
            RETURN node.id AS id, community_id;
            """
        )
        for row in results:
            self.conn.execute(
                "MATCH (e:Entity {id: $id}) SET e.community_id = $cid;",
                parameters={"id": row[0], "cid": row[1]},
            )

    def compute_similar_chunks(self, top_k: int = 5):
        """Post-processing: add SIMILAR edges between semantically close chunks.

        This bridges gaps where entity extraction missed a connection.
        """
        chunks = self.conn.execute(
            "MATCH (c:Chunk) RETURN c.id, c.embedding;"
        )
        chunk_list = [(row[0], row[1]) for row in chunks]

        for i, (cid_a, emb_a) in enumerate(chunk_list):
            results = self.conn.execute(
                """
                CALL vector_search(Chunk, 'idx_chunk_embedding', $emb, $k)
                RETURN node.id AS id, distance;
                """,
                parameters={"emb": emb_a, "k": top_k + 1},
            )
            for row in results:
                cid_b, dist = row[0], row[1]
                if cid_b != cid_a:
                    similarity = 1.0 - dist  # cosine distance -> similarity
                    self.conn.execute(
                        """
                        MATCH (a:Chunk {id: $a}), (b:Chunk {id: $b})
                        MERGE (a)-[:SIMILAR {similarity: $sim}]->(b)
                        """,
                        parameters={"a": cid_a, "b": cid_b, "sim": similarity},
                    )

    # -- Retrieval -----------------------------------------------------------

    def _vector_search(
        self, query_embedding: list[float], top_k: int = 10
    ) -> list[RetrievalResult]:
        """Stage 1: HNSW vector search over chunks."""
        results = self.conn.execute(
            """
            CALL vector_search(Chunk, 'idx_chunk_embedding', $emb, $k)
            RETURN node.id, node.text, node.source, distance;
            """,
            parameters={"emb": query_embedding, "k": top_k},
        )
        return [
            RetrievalResult(
                chunk_id=row[0],
                text=row[1],
                source=row[2],
                score=1.0 - row[3],  # cosine distance -> similarity
                method="vector",
            )
            for row in results
        ]

    def _extract_seed_entities(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[str]:
        """Find seed entities via vector search on entity embeddings."""
        results = self.conn.execute(
            """
            CALL vector_search(Entity, 'idx_entity_embedding', $emb, $k)
            RETURN node.id;
            """,
            parameters={"emb": query_embedding, "k": top_k},
        )
        return [row[0] for row in results]

    def _graph_expand(
        self, seed_entity_ids: list[str], max_hops: int = 2, limit: int = 20
    ) -> list[RetrievalResult]:
        """Stage 2: Expand from seed entities via graph traversal.

        Follows MENTIONS edges back to chunks, and RELATES_TO edges
        to neighbor entities (then back to their chunks).
        Weights results by PageRank.
        """
        if not seed_entity_ids:
            return []

        results = self.conn.execute(
            """
            UNWIND $seeds AS seed_id
            MATCH (seed:Entity {id: seed_id})
            // Direct chunks mentioning seed entity
            MATCH (c:Chunk)-[:MENTIONS]->(seed)
            RETURN DISTINCT c.id AS chunk_id,
                            c.text AS text,
                            c.source AS source,
                            seed.pagerank AS pagerank
            ORDER BY pagerank DESC
            LIMIT $lim;
            """,
            parameters={"seeds": seed_entity_ids, "lim": limit},
        )

        direct_results = [
            RetrievalResult(
                chunk_id=row[0],
                text=row[1],
                source=row[2],
                score=row[3] if row[3] else 0.0,
                method="graph",
                metadata={"traversal": "direct"},
            )
            for row in results
        ]

        # Expand to neighbors
        neighbor_results_raw = self.conn.execute(
            """
            UNWIND $seeds AS seed_id
            MATCH (seed:Entity {id: seed_id})
                  -[:RELATES_TO*1..2]-(neighbor:Entity)
            WHERE neighbor.id <> seed_id
            MATCH (c:Chunk)-[:MENTIONS]->(neighbor)
            RETURN DISTINCT c.id AS chunk_id,
                            c.text AS text,
                            c.source AS source,
                            neighbor.pagerank AS pagerank
            ORDER BY pagerank DESC
            LIMIT $lim;
            """,
            parameters={"seeds": seed_entity_ids, "lim": limit},
        )

        neighbor_results = [
            RetrievalResult(
                chunk_id=row[0],
                text=row[1],
                source=row[2],
                score=(row[3] if row[3] else 0.0) * 0.8,  # discount neighbors
                method="graph",
                metadata={"traversal": "neighbor"},
            )
            for row in neighbor_results_raw
        ]

        return direct_results + neighbor_results

    def query(self, question: str, top_k: int = 10) -> list[RetrievalResult]:
        """Full hybrid retrieval pipeline.

        1. Vector search over chunks
        2. Entity seed identification via vector search on entities
        3. Graph traversal expansion from seed entities
        4. RRF fusion of vector and graph results
        """
        query_embedding = self.model.encode(question).tolist()

        # Parallel retrieval stages
        vector_results = self._vector_search(query_embedding, top_k=top_k)
        seed_entities = self._extract_seed_entities(query_embedding, top_k=5)
        graph_results = self._graph_expand(seed_entities, limit=top_k)

        # Fuse results
        fused = rrf_fusion(vector_results, graph_results, k=60)

        return fused[:top_k]

    # -- Context assembly ----------------------------------------------------

    def build_context(
        self,
        results: list[RetrievalResult],
        include_neighbors: bool = True,
        max_tokens_estimate: int = 4000,
    ) -> str:
        """Assemble LLM-ready context from retrieval results.

        Includes chunk text, related entity info, and optional
        neighboring chunks for continuity.
        """
        context_parts: list[str] = []
        char_budget = max_tokens_estimate * 4  # rough chars-per-token

        for result in results:
            if char_budget <= 0:
                break

            section = f"[Source: {result.source} | Score: {result.score:.4f}]\n"
            section += result.text + "\n"

            # Add entity context for this chunk
            if include_neighbors:
                entities = self.conn.execute(
                    """
                    MATCH (c:Chunk {id: $cid})-[:MENTIONS]->(e:Entity)
                    RETURN e.label, e.entity_type, e.pagerank
                    ORDER BY e.pagerank DESC
                    LIMIT 5;
                    """,
                    parameters={"cid": result.chunk_id},
                )
                entity_lines = []
                for row in entities:
                    entity_lines.append(
                        f"  - {row[0]} ({row[1]}, importance: {row[2]:.4f})"
                    )
                if entity_lines:
                    section += "Key entities:\n" + "\n".join(entity_lines) + "\n"

            context_parts.append(section)
            char_budget -= len(section)

        return "\n---\n".join(context_parts)

    # -- Community summaries -------------------------------------------------

    def get_community_summary_context(self, question: str) -> list[dict]:
        """For global questions: retrieve entities grouped by community.

        Returns community clusters with their top-ranked entities,
        suitable for map-reduce summarization.
        """
        results = self.conn.execute(
            """
            MATCH (e:Entity)
            WHERE e.community_id >= 0
            WITH e.community_id AS community, collect(e) AS members
            RETURN community,
                   [m IN members | m.label] AS labels,
                   size(members) AS member_count,
                   reduce(s = 0.0, m IN members | s + m.pagerank) AS total_pagerank
            ORDER BY total_pagerank DESC;
            """
        )
        communities = []
        for row in results:
            communities.append({
                "community_id": row[0],
                "entity_labels": row[1],
                "member_count": row[2],
                "total_pagerank": row[3],
            })
        return communities

    # -- Stats ---------------------------------------------------------------

    def stats(self) -> dict:
        """Return basic statistics about the knowledge graph."""
        chunk_count = self.conn.execute(
            "MATCH (c:Chunk) RETURN count(c);"
        ).get_next()[0]
        entity_count = self.conn.execute(
            "MATCH (e:Entity) RETURN count(e);"
        ).get_next()[0]
        mention_count = self.conn.execute(
            "MATCH ()-[m:MENTIONS]->() RETURN count(m);"
        ).get_next()[0]
        relation_count = self.conn.execute(
            "MATCH ()-[r:RELATES_TO]->() RETURN count(r);"
        ).get_next()[0]

        return {
            "chunks": chunk_count,
            "entities": entity_count,
            "mentions": mention_count,
            "relations": relation_count,
        }


# ---------------------------------------------------------------------------
# CLI example
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python hybrid_graph_rag.py <doc1.md> [doc2.md ...]")
        print("       python hybrid_graph_rag.py --query 'your question'")
        sys.exit(1)

    db_path = "knowledge.lbug"
    rag = HybridGraphRAG(db_path)

    if sys.argv[1] == "--query":
        question = " ".join(sys.argv[2:])
        results = rag.query(question)
        context = rag.build_context(results)
        print(f"\n=== Query: {question} ===\n")
        print(f"Retrieved {len(results)} results:\n")
        for r in results:
            print(f"  [{r.method}] {r.source} (score: {r.score:.4f})")
            print(f"    {r.text[:120]}...\n")
        print("\n=== Assembled Context ===\n")
        print(context)
    else:
        # Ingest mode
        doc_paths = sys.argv[1:]
        print(f"Ingesting {len(doc_paths)} documents into {db_path}...")
        rag.ingest_documents(doc_paths)
        print("Computing graph scores...")
        rag.compute_graph_scores()
        print("Computing chunk similarity links...")
        rag.compute_similar_chunks()
        stats = rag.stats()
        print(f"Done. Graph contains:")
        print(f"  {stats['chunks']} chunks")
        print(f"  {stats['entities']} entities")
        print(f"  {stats['mentions']} mention edges")
        print(f"  {stats['relations']} relation edges")
