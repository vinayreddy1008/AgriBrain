import pickle
import numpy as np
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

# Input and output paths
SRC = Path("../sample_data/agri_clean_corpus.txt")

OUT_DIR = Path("../run_here")
OUT_INDEX = OUT_DIR / "agri_index.index"
OUT_DOCS = OUT_DIR / "agri_docs.pkl"






# Chunk settings
CHUNK_SIZE = 900      # characters per chunk
OVERLAP = 150         # overlap between nearby chunks
MIN_CHUNK = 200       # ignore very small chunks

# Embedding model
MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 256      # reduce if memory is low


def chunk_text(text: str, size: int, overlap: int, min_len: int) -> list[str]:
    """
    Split large text into overlapping chunks.

    Overlap helps preserve context.
    Attempts to cut near sentence endings when possible.
    """
    chunks = []
    start = 0
    step = size - overlap

    while start < len(text):
        end = start + size
        part = text[start:end]

        # Try to end near sentence boundary or newline
        if end < len(text):
            split_point = max(
                part.rfind(". "),
                part.rfind("\n")
            )

            if split_point > size // 2:
                part = part[:split_point + 1]

        part = part.strip()

        if len(part) >= min_len:
            chunks.append(part)

        start += step

    return chunks


def build_index(vectors: np.ndarray) -> faiss.Index:
    """
    Build FAISS search index.

    Small dataset:
        Flat exact search

    Large dataset:
        IVF faster approximate search
    """
    total_rows = vectors.shape[0]
    dim = vectors.shape[1]

    if total_rows >= 10000:
        cluster_count = min(int(total_rows ** 0.5), 512)

        quantizer = faiss.IndexFlatL2(dim)

        index = faiss.IndexIVFFlat(
            quantizer,
            dim,
            cluster_count,
            faiss.METRIC_L2
        )

        index.train(vectors)

        # Number of clusters checked during search
        index.nprobe = max(1, cluster_count // 8)

        print(
            f"Using IVF index | "
            f"clusters={cluster_count} | "
            f"nprobe={index.nprobe}"
        )

    else:
        index = faiss.IndexFlatL2(dim)
        print("Using Flat L2 index")

    index.add(vectors)
    return index


def main() -> None:
    """
    Build AgriBrain retrieval index from cleaned corpus.
    """
    if not SRC.exists():
        raise FileNotFoundError(f"Corpus file not found: {SRC}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load text corpus
    print(f"Loading corpus: {SRC}")

    text = SRC.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    print(f"Characters: {len(text):,}")

    # Create chunks
    print("\nCreating chunks...")

    chunks = chunk_text(
        text,
        CHUNK_SIZE,
        OVERLAP,
        MIN_CHUNK
    )

    avg_size = sum(len(chunk) for chunk in chunks) // len(chunks)

    print(f"Chunks created : {len(chunks):,}")
    print(f"Average size   : {avg_size} characters")

    # Load embedding model
    print(f"\nLoading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    # Convert chunks to vectors
    print("Encoding text chunks...")

    vectors = model.encode(
        chunks,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print(f"Vector shape: {vectors.shape}")
    print(f"Vector type : {vectors.dtype}")

    # Build search index
    print("\nBuilding FAISS index...")

    index = build_index(vectors)

    print(f"Vectors stored: {index.ntotal:,}")

    # Save index file
    faiss.write_index(index, str(OUT_INDEX))

    # Save chunk documents
    OUT_DOCS.write_bytes(
        pickle.dumps(
            chunks,
            protocol=pickle.HIGHEST_PROTOCOL
        )
    )

    print("\nSaved successfully:")
    print(f"Index file : {OUT_INDEX}")
    print(f"Chunk file : {OUT_DOCS}")
    print("Done.")


if __name__ == "__main__":
    main()
