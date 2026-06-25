# =====================================================
# GREENMIND RETRIEVER (PRODUCTION VERSION)
# =====================================================

import os
import pickle
import faiss
import numpy as np
import torch

from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder
)

from rag.router import DocumentRouter


# =====================================================
# PATHS
# =====================================================

VECTORSTORE_DIR = r"G:\GreenMind\rag\vectorstore"

INDEX_PATH = os.path.join(
    VECTORSTORE_DIR,
    "faiss_index.index"
)

METADATA_PATH = os.path.join(
    VECTORSTORE_DIR,
    "metadata.pkl"
)


# =====================================================
# CONFIGURATION
# =====================================================

TOP_K = 5
MIN_SIMILARITY = 0.35
MIN_RERANK_SCORE = -4.0


# =====================================================
# DEVICE
# =====================================================

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(f"Device: {device}")


# =====================================================
# LOAD EMBEDDING MODEL
# =====================================================

print("Loading embedding model...")

embed_model = SentenceTransformer(
    "BAAI/bge-base-en-v1.5",
    device=device
)


# =====================================================
# LOAD RERANKER
# =====================================================

print("Loading reranker...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device=device
)


# =====================================================
# LOAD VECTORSTORE
# =====================================================

print("Loading FAISS Index...")
index = faiss.read_index(INDEX_PATH)

print("Loading Metadata...")

with open(METADATA_PATH, "rb") as f:
    metadata = pickle.load(f)

print(f"Loaded {len(metadata):,} chunks")


# =====================================================
# ROUTER
# =====================================================

router = DocumentRouter()


# =====================================================
# RETRIEVER
# =====================================================

def retrieve(
        query,
        top_k=TOP_K,
        include_neighbors=True
):

    # =================================================
    # ROUTER
    # =================================================

    routing = router.route_query(query)

    categories = routing["categories"]
    expanded_query = routing["expanded_query"]
    
    


    # =================================================
    # NO MATCH
    # =================================================

    if not categories:

        return {
            "query": query,
            "categories": [],
            "num_chunks": 0,
            "avg_similarity": 0.0,
            "confidence": 0.0,
            "results": []
        }

    # =================================================
    # QUERY EMBEDDING
    # =================================================

    query_embedding = embed_model.encode(
        "query: " + expanded_query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = (
        query_embedding
        .astype(np.float32)
        .reshape(1, -1)
    )

    # =================================================
    # OVER FETCH
    # =================================================

    search_k = min(
    max(top_k * 100, 500),
    len(metadata)
    )

    distances, indices = index.search(
        query_embedding,
        search_k
    )

    # =================================================
    # COLLECT RESULTS
    # =================================================

    results = []
    seen_chunk_ids = set()

    keyword_chunks = [
        item
        for item in metadata
        if item["category"] in categories
    ]

    # =================================================
    # FAISS RESULTS
    # =================================================

    for idx, distance in zip(
            indices[0],
            distances[0]
    ):

        if idx == -1:
            continue

        chunk = metadata[idx]

        if (
                chunk["category"]
                not in categories
        ):
            continue

        chunk_ids_to_add = [idx]

        # =============================================
        # NEIGHBOR RETRIEVAL
        # =============================================

        if include_neighbors:

            prev_id = chunk.get(
                "prev_chunk"
            )

            next_id = chunk.get(
                "next_chunk"
            )

            if (
                    prev_id is not None
                    and
                    0 <= prev_id < len(metadata)
                    and
                    metadata[prev_id]["source"]
                    ==
                    chunk["source"]
            ):
                chunk_ids_to_add.append(
                    prev_id
                )

            if (
                    next_id is not None
                    and
                    0 <= next_id < len(metadata)
                    and
                    metadata[next_id]["source"]
                    ==
                    chunk["source"]
            ):
                chunk_ids_to_add.append(
                    next_id
                )

        # =============================================
        # STORE RESULTS
        # =============================================

        for cid in chunk_ids_to_add:

            if cid in seen_chunk_ids:
                continue

            c = metadata[cid]

            seen_chunk_ids.add(cid)

            similarity = float(
                1 - (distance / 2)
            )

            results.append(
                {
                    "similarity":
                        round(
                            similarity,
                            4
                        ),

                    "chunk_id":
                        c["chunk_id"],

                    "source":
                        c["source"],

                    "path":
                        c["path"],

                    "page":
                        c["page"],

                    "category":
                        c["category"],

                    "document_type":
                        c["document_type"],

                    "chunk_length":
                        c["chunk_length"],

                    "section_title":
                        c.get(
                            "section_title",
                            ""
                        ),

                    "citation":
                        c.get(
                            "citation",
                            ""
                        ),

                    "text":
                        c["text"]
                }
            )

    # =================================================
    # HYBRID RETRIEVAL
    # =================================================

    for item in keyword_chunks:

        cid = item["chunk_id"]

        if cid in seen_chunk_ids:
            continue

        seen_chunk_ids.add(cid)

        results.append(
            {
                "similarity": 0.50,
                "chunk_id":
                    item["chunk_id"],
                "source":
                    item["source"],
                "path":
                    item["path"],
                "page":
                    item["page"],
                "category":
                    item["category"],
                "document_type":
                    item["document_type"],
                "chunk_length":
                    item["chunk_length"],
                "section_title":
                    item.get(
                        "section_title",
                        ""
                    ),
                "citation":
                    item.get(
                        "citation",
                        ""
                    ),
                "text":
                    item["text"]
            }
        )

    # =================================================
    # SIMILARITY FILTER
    # =================================================

    results = [
        r
        for r in results
        if r["similarity"]
        >= MIN_SIMILARITY
    ]

    if not results:

        return {
            "query": query,
            "categories": categories,
            "num_chunks": 0,
            "avg_similarity": 0.0,
            "confidence": 0.0,
            "results": []
        }

    # =================================================
    # RERANK
    # =================================================

    pairs = [

        (
            query,
            chunk["text"]
        )

        for chunk in results
    ]

    scores = reranker.predict(
        pairs
    )

    filtered_results = []

    for chunk, score in zip(
            results,
            scores
    ):

        score = float(score)

        if score < MIN_RERANK_SCORE:
            continue

        chunk[
            "rerank_score"
        ] = round(
            score,
            4
        )

        filtered_results.append(
            chunk
        )

    results = filtered_results

    if not results:

        return {
            "query": query,
            "categories": categories,
            "num_chunks": 0,
            "avg_similarity": 0.0,
            "confidence": 0.0,
            "results": []
        }

    # =================================================
    # SORT
    # =================================================

    results = sorted(
        results,
        key=lambda x:
        x["rerank_score"],
        reverse=True
    )

        # CATEGORY DIVERSITY
    final_results = []
    seen_categories = set()

    # First pass: one chunk per category
    for r in results:

        category = r["category"]

        if category not in seen_categories:

            final_results.append(r)
            seen_categories.add(category)

        if len(final_results) >= top_k:
            break

    # Second pass: fill remaining slots
    for r in results:

        if len(final_results) >= top_k:
            break

        if r not in final_results:
            final_results.append(r)

    results = final_results[:top_k]

    # =================================================
    # CONFIDENCE
    # =================================================

    avg_similarity = round(
        sum(
            r["similarity"]
            for r in results
        )
        /
        len(results),
        4
    )

    avg_rerank = round(
        sum(
            r["rerank_score"]
            for r in results
        )
        /
        len(results),
        4
    )

    confidence = round(
        (
                avg_similarity
                +
                min(
                    avg_rerank / 10,
                    1
                )
        ) / 2,
        4
    )

    return {

        "query":
            query,

        "categories":
            categories,

        "num_chunks":
            len(results),

        "avg_similarity":
            avg_similarity,

        "confidence":
            confidence,

        "results":
            results
    }


# =====================================================
# TESTING
# =====================================================

if __name__ == "__main__":

    print("=" * 60)
    print("GREENMIND HVAC RETRIEVER")
    print("=" * 60)

    while True:

        question = input(
            "\nAsk HVAC Question "
            "(type 'exit' to quit): "
        )

        if question.lower() == "exit":
            break

        output = retrieve(question)

        print("\nCategories:")
        print(output["categories"])

        print(
            f"\nConfidence: "
            f"{output['confidence']}"
        )

        print(
            f"\nAverage Similarity: "
            f"{output['avg_similarity']}"
        )

        print(
            f"Retrieved Chunks: "
            f"{output['num_chunks']}"
        )

        print("\n" + "=" * 60)

        for i, result in enumerate(
                output["results"],
                start=1
        ):

            print(f"\nChunk {i}")

            print(
                f"Similarity : "
                f"{result['similarity']}"
            )

            print(
                f"Rerank Score : "
                f"{result['rerank_score']}"
            )

            print(
                f"Source : "
                f"{result['source']}"
            )

            print(
                f"Page : "
                f"{result['page']}"
            )

            print(
                f"Section : "
                f"{result['section_title']}"
            )

            print(
                f"Citation : "
                f"{result['citation']}"
            )

            print("\nText Preview:\n")
            print(result["text"][:600])

            print(
                "\n" +
                "-" * 60
            )