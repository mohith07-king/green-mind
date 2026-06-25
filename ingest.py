# =====================================================
# GREENMIND RAG INGESTION PIPELINE
# =====================================================

import os
import pickle
import hashlib
import pdfplumber
import faiss
import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)
from document_types import DOCUMENT_TYPES


# =====================================================
# CONFIGURATION
# =====================================================

DOCS_DIR = r"G:\GreenMind\rag\docs"

VECTORSTORE_DIR = (
    r"G:\GreenMind\rag\vectorstore"
)

INDEX_PATH = os.path.join(
    VECTORSTORE_DIR,
    "faiss_index.index"
)

METADATA_PKL = os.path.join(
    VECTORSTORE_DIR,
    "metadata.pkl"
)

METADATA_CSV = os.path.join(
    VECTORSTORE_DIR,
    "metadata.csv"
)

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
BATCH_SIZE = 64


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

embedding_dim = (
    embed_model.get_embedding_dimension()
)

print(
    f"Embedding Dimension: "
    f"{embedding_dim}"
)


# =====================================================
# TEXT SPLITTER
# =====================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]
)


# =====================================================
# CREATE FAISS INDEX
# =====================================================

index = faiss.IndexHNSWFlat(
    embedding_dim,
    32
)

metadata = []


# =====================================================
# PDF EXTRACTION
# =====================================================

def extract_pages(pdf_path):

    pages = []

    try:

        with pdfplumber.open(pdf_path) as pdf:

            for page_num, page in enumerate(
                    pdf.pages,
                    start=1
            ):

                text = page.extract_text(
                    x_tolerance=2,
                    y_tolerance=2,
                    
                )

                if (
                    text
                    and
                    text.strip()
                ):

                    pages.append(
                        {
                            "page": page_num,
                            "text": text
                        }
                    )

    except Exception as e:

        print(
            f"Error reading "
            f"{pdf_path}"
        )
        print(e)

    return pages


# =====================================================
# INGEST DOCUMENTS
# =====================================================

print("\nScanning PDFs...\n")

chunk_id = 0
processed_files = set()

for root, dirs, files in os.walk(
        DOCS_DIR
):

    files.sort()

    for file in files:

        if not file.lower().endswith(
                ".pdf"
        ):
            continue

        pdf_path = os.path.join(
            root,
            file
        )

        relative_path = os.path.relpath(
            pdf_path,
            DOCS_DIR
        )

        if relative_path in processed_files:
            continue

        processed_files.add(
            relative_path
        )

        category = os.path.basename(
            root
        )

        document_type = (
            DOCUMENT_TYPES.get(
                category,
                "general"
            )
        )

        print(
            f"Processing: "
            f"{relative_path}"
        )

        pages = extract_pages(
            pdf_path
        )

        for page_data in pages:

            page_number = (
                page_data["page"]
            )

            text = page_data["text"]

            # Remove excessive whitespace
            text = " ".join(text.split())

            chunks = splitter.split_text(text)

            chunks = [
                chunk.strip()
                for chunk in chunks
                if len(chunk.strip()) >= 50
            ]

            if not chunks:
                continue

            # Add BGE passage prefix
            embedding_chunks = [
                "passage: " + chunk
                for chunk in chunks
            ]

            embeddings = (
                embed_model.encode(
                    embedding_chunks,
                    batch_size=BATCH_SIZE,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False
                )
                .astype(np.float32)
            )

            index.add(embeddings)

            for i, chunk in enumerate(
                    chunks
            ):

                section_title = (
                    chunk[:150]
                    .replace("\n", " ")
                    .strip()
                )

                chunk_hash = hashlib.md5(
                    chunk.encode(
                        "utf-8"
                    )
                ).hexdigest()

                metadata.append(
                    {
                        # =====================
                        # IDS
                        # =====================
                        "chunk_id":
                            chunk_id,

                        "source_id":
                            relative_path,

                        # =====================
                        # FILE INFO
                        # =====================
                        "source":
                            file,

                        "path":
                            relative_path,

                        "category":
                            category,

                        "document_type":
                            document_type,

                        # =====================
                        # LOCATION
                        # =====================
                        "page":
                            page_number,

                        "chunk_index_on_page":
                            i,

                        # =====================
                        # CONTENT
                        # =====================
                        "text":
                            chunk,

                        "chunk_length":
                            len(chunk),

                        # =====================
                        # EXTRA METADATA
                        # =====================
                        "section_title":
                            section_title,

                        "citation":
                            (
                                f"{file}"
                                f" | "
                                f"Page "
                                f"{page_number}"
                            ),

                        "chunk_hash":
                            chunk_hash,

                        # =====================
                        # NEIGHBORS
                        # =====================
                        "prev_chunk":
                            (
                                chunk_id - 1
                                if chunk_id > 0
                                else None
                            ),

                        "next_chunk":
                            chunk_id + 1
                    }
                )

                chunk_id += 1


# =====================================================
# FIX NEIGHBOR POINTERS
# =====================================================

for i in range(len(metadata)):

    if i == len(metadata) - 1:
        metadata[i]["next_chunk"] = None

    if metadata[i]["prev_chunk"] is not None:

        prev = metadata[i]["prev_chunk"]

        if (
            metadata[prev]["source"]
            != metadata[i]["source"]
        ):
            metadata[i]["prev_chunk"] = None

    if metadata[i]["next_chunk"] is not None:

        nxt = metadata[i]["next_chunk"]

        if (
            nxt < len(metadata)
            and
            metadata[nxt]["source"]
            != metadata[i]["source"]
        ):
            metadata[i]["next_chunk"] = None


# =====================================================
# SMOKE TESTS
# =====================================================

assert len(metadata) > 0, \
    "No chunks created."

assert index.ntotal == len(
    metadata
), \
    "FAISS index and metadata mismatch."

assert embedding_dim > 0, \
    "Invalid embedding dimension."

assert len(
    processed_files
) > 0, \
    "No PDFs processed."

print(
    "\nSmoke Tests Passed"
)


# =====================================================
# SAVE
# =====================================================

os.makedirs(
    VECTORSTORE_DIR,
    exist_ok=True
)

print(
    "Saving FAISS Index..."
)

faiss.write_index(
    index,
    INDEX_PATH
)

print(
    "Saving Metadata..."
)

with open(
        METADATA_PKL,
        "wb"
) as f:

    pickle.dump(
        metadata,
        f
    )

pd.DataFrame(
    metadata
).to_csv(
    METADATA_CSV,
    index=False
)


# =====================================================
# REPORT
# =====================================================

print("\n" + "=" * 60)
print(
    "GREENMIND RAG "
    "INGESTION COMPLETE"
)
print("=" * 60)

print(
    f"Documents Processed : "
    f"{len(processed_files)}"
)

print(
    f"Total Chunks        : "
    f"{len(metadata):,}"
)

print(
    f"Embedding Size      : "
    f"{embedding_dim}"
)

print(
    f"FAISS Vectors       : "
    f"{index.ntotal}"
)

print(
    f"Metadata File       : "
    f"{METADATA_PKL}"
)

print(
    f"Metadata CSV        : "
    f"{METADATA_CSV}"
)

print(
    f"Index File          : "
    f"{INDEX_PATH}"
)


# =====================================================
# SAMPLE METADATA
# =====================================================

if metadata:

    sample = metadata[0]

    print(
        "\nExample Metadata\n"
    )

    print(
        f"Chunk ID      : "
        f"{sample['chunk_id']}"
    )

    print(
        f"Source        : "
        f"{sample['source']}"
    )

    print(
        f"Category      : "
        f"{sample['category']}"
    )

    print(
        f"Document Type : "
        f"{sample['document_type']}"
    )

    print(
        f"Page          : "
        f"{sample['page']}"
    )

    print(
        f"Chunk Length  : "
        f"{sample['chunk_length']}"
    )

    print(
        f"Section Title : "
        f"{sample['section_title']}"
    )

    print(
        f"Citation      : "
        f"{sample['citation']}"
    )

    print(
        f"Next Chunk    : "
        f"{sample['next_chunk']}"
    )