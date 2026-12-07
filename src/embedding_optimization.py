
from pathlib import Path
import time

import chromadb
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
DB_DIR = BASE_DIR / "data" / "chroma_db"

CSV_PATH = DATA_DIR / "products_with_embeddings.csv"

MODEL_NAME = "all-MiniLM-L6-v2"

print("Loading product data...")
df = pd.read_csv(CSV_PATH)

texts = df["Embedding_Text"].fillna("").astype(str).tolist()

print("Total products:", len(texts))

# Load model
print("\nLoading embedding model...")
model = SentenceTransformer(MODEL_NAME)

# Benchmark embedding generation
print("\n========== EMBEDDING GENERATION BENCHMARK ==========")

batch_sizes = [16, 32, 64]
benchmark_results = []

for batch_size in batch_sizes:

    # Warm-up
    model.encode(texts[:min(5, len(texts))])

    start = time.perf_counter()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    elapsed = time.perf_counter() - start

    benchmark_results.append({
        "Batch Size": batch_size,
        "Time (seconds)": round(elapsed, 4),
        "Products per second": round(len(texts) / elapsed, 2)
    })

    print(
        f"Batch size: {batch_size} | "
        f"Time: {elapsed:.4f}s | "
        f"Speed: {len(texts) / elapsed:.2f} products/sec"
    )

print("\n========== NORMALIZATION COMPARISON ==========")

normalized = model.encode(
    texts,
    normalize_embeddings=True,
    show_progress_bar=False
)

unnormalized = model.encode(
    texts,
    normalize_embeddings=False,
    show_progress_bar=False
)

normalized_norms = np.linalg.norm(normalized, axis=1)
unnormalized_norms = np.linalg.norm(unnormalized, axis=1)

print("Normalized average vector norm:",
      round(float(np.mean(normalized_norms)), 4))

print("Unnormalized average vector norm:",
      round(float(np.mean(unnormalized_norms)), 4))

print("\nNormalized vector shape:", normalized.shape)
print("Unnormalized vector shape:", unnormalized.shape)

# Benchmark ChromaDB search
print("\n========== VECTOR SEARCH BENCHMARK ==========")

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection(name="furniture_products")

query = "Modern wooden sofa for living room"

query_vector = model.encode(
    [query],
    normalize_embeddings=True
)[0].tolist()

# Warm-up
collection.query(
    query_embeddings=[query_vector],
    n_results=5
)

search_times = []

for _ in range(20):

    start = time.perf_counter()

    collection.query(
        query_embeddings=[query_vector],
        n_results=5
    )

    elapsed = time.perf_counter() - start
    search_times.append(elapsed)

average_search_time = np.mean(search_times)

print("Total products:", collection.count())
print("Search repetitions: 20")
print("Average search time:",
      round(float(average_search_time * 1000), 3), "ms")

print("\n========== OPTIMIZATION SUMMARY ==========")

results_df = pd.DataFrame(benchmark_results)
print(results_df.to_string(index=False))

print("\nEmbedding optimization benchmark completed!")
