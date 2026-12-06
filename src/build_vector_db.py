
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
DB_DIR = BASE_DIR / "data" / "chroma_db"

CSV_PATH = DATA_DIR / "products_with_embeddings.csv"
EMBEDDINGS_PATH = DATA_DIR / "product_embeddings.npy"

COLLECTION_NAME = "furniture_products"
BATCH_SIZE = 100


def clean_metadata(row):
    """Convert product metadata into Chroma-compatible values."""
    metadata = {}

    for key, value in row.items():
        if pd.isna(value):
            continue

        if isinstance(value, (np.integer,)):
            value = int(value)
        elif isinstance(value, (np.floating,)):
            value = float(value)
        elif isinstance(value, (np.bool_,)):
            value = bool(value)
        elif not isinstance(value, (str, int, float, bool)):
            value = str(value)

        metadata[key] = value

    return metadata


def main():
    print("Loading product data...")

    if not CSV_PATH.exists() or not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError("Required embedding files are missing.")

    df = pd.read_csv(CSV_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)

    # Validate data
    if len(df) != len(embeddings):
        raise ValueError("Product count and embedding count do not match.")

    if embeddings.shape[1] != 384:
        raise ValueError("Expected 384-dimensional embeddings.")

    if df["product_id"].duplicated().any():
        raise ValueError("Duplicate product IDs found.")

    if "embedding_index" in df.columns:
        indices = df["embedding_index"].to_numpy()
        if not np.array_equal(indices, np.arange(len(df))):
            raise ValueError(
                "Embedding indices do not match the CSV row order."
            )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid values.")

    print(f"Loaded {len(df)} products.")
    print("Embedding shape:", embeddings.shape)

    # Create persistent ChromaDB client
    DB_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(DB_DIR))

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # Insert products in batches
    for start in range(0, len(df), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(df))
        batch = df.iloc[start:end]

        ids = batch["product_id"].astype(str).tolist()

        documents = batch["Embedding_Text"].fillna(
            batch["description"].fillna("")
        ).astype(str).tolist()

        metadatas = [
            clean_metadata(row)
            for _, row in batch.iterrows()
        ]

        vectors = embeddings[start:end].astype(np.float32).tolist()

        collection.upsert(
            ids=ids,
            embeddings=vectors,
            metadatas=metadatas,
            documents=documents
        )

        print(f"Inserted products {start + 1} to {end}")

    print("\nVector database created successfully!")
    print("Collection:", COLLECTION_NAME)
    print("Total products:", collection.count())
    print("Database location:", DB_DIR)


if __name__ == "__main__":
    main()
