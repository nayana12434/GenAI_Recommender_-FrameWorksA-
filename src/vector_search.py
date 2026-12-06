
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# Project configuration
BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "data" / "chroma_db"

COLLECTION_NAME = "furniture_products"
MODEL_NAME = "all-MiniLM-L6-v2"

print("Loading embedding model...")
model = SentenceTransformer(MODEL_NAME)

print("Connecting to ChromaDB...")
client = chromadb.PersistentClient(path=str(DB_DIR))

collection = client.get_collection(name=COLLECTION_NAME)

print("Vector search system ready!")
print("Products available:", collection.count())


def search_products(
    query,
    top_k=5,
    category=None,
    min_price=None,
    max_price=None,
    min_similarity=0.0
):
    """Search furniture using semantic similarity and filters."""

    if not query or not query.strip():
        raise ValueError("Please enter a search query.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if not 0 <= min_similarity <= 1:
        raise ValueError("min_similarity must be between 0 and 1.")

    if min_price is not None and min_price < 0:
        raise ValueError("Minimum price cannot be negative.")

    if max_price is not None and max_price < 0:
        raise ValueError("Maximum price cannot be negative.")

    if (
        min_price is not None
        and max_price is not None
        and min_price > max_price
    ):
        raise ValueError("Minimum price cannot exceed maximum price.")

    # Convert user query into a 384-dimensional embedding
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )[0].tolist()

    # Build metadata filters
    conditions = []

    if category:
        conditions.append({"category": {"$eq": category}})

    if min_price is not None:
        conditions.append({"price": {"$gte": float(min_price)}})

    if max_price is not None:
        conditions.append({"price": {"$lte": float(max_price)}})

    where_filter = None

    if len(conditions) == 1:
        where_filter = conditions[0]
    elif len(conditions) > 1:
        where_filter = {"$and": conditions}

    # Determine how many candidates to retrieve
    total_products = collection.count()

    if total_products == 0:
        return []

    candidate_count = min(
        total_products,
        max(top_k * 5, top_k)
    )

    # Search ChromaDB
    search_args = {
        "query_embeddings": [query_embedding],
        "n_results": candidate_count,
        "include": ["metadatas", "documents", "distances"]
    }

    if where_filter is not None:
        search_args["where"] = where_filter

    results = collection.query(**search_args)

    # Convert cosine distance into similarity
    matches = []

    for i, product_id in enumerate(results["ids"][0]):
        distance = results["distances"][0][i]
        similarity = max(0.0, min(1.0, 1.0 - distance))

        if similarity < min_similarity:
            continue

        metadata = results["metadatas"][0][i] or {}

        matches.append({
            "product_id": product_id,
            "name": metadata.get("name", "Unknown"),
            "category": metadata.get("category", "Unknown"),
            "material": metadata.get("material", "Unknown"),
            "colour": metadata.get("colour", "Unknown"),
            "price": metadata.get("price", "Unknown"),
            "room_type": metadata.get("room_type", "Unknown"),
            "similarity": round(similarity, 4),
            "description": results["documents"][0][i]
        })

    return matches[:top_k]


def display_results(results):
    if not results:
        print("\nNo matching products found.")
        return

    print("\n========== SEARCH RESULTS ==========")

    for rank, product in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print("Product ID:", product["product_id"])
        print("Name:", product["name"])
        print("Category:", product["category"])
        print("Material:", product["material"])
        print("Colour:", product["colour"])
        print("Price:", product["price"])
        print("Room:", product["room_type"])
        print("Similarity:", product["similarity"])
        print("Description:", product["description"])

    print("\n====================================")


if __name__ == "__main__":

    # Example 1: Basic semantic search
    results = search_products(
        query="Modern wooden sofa for living room",
        top_k=5
    )

    display_results(results)

    # Example 2: Search with category and price filters
    print("\nSEARCH WITH FILTERS")

    filtered_results = search_products(
        query="Comfortable modern furniture",
        top_k=5,
        category="Sofa",
        min_price=5000,
        max_price=30000,
        min_similarity=0.30
    )

    display_results(filtered_results)
