
from pathlib import Path
import chromadb

BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "data" / "chroma_db"

print("Connecting to furniture database...")

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection(name="furniture_products")

print("Database connected!")
print("Total products:", collection.count())


def recommend_similar_products(product_id, top_k=5, same_category=False):

    print("\nFinding selected product:", product_id)

    selected = collection.get(
        ids=[product_id],
        include=["embeddings", "metadatas"]
    )

    if not selected["ids"]:
        print("Product ID not found:", product_id)
        return []

    source_metadata = selected["metadatas"][0]
    source_embedding = selected["embeddings"][0]

    # Works whether embedding is a list or NumPy array
    source_embedding = source_embedding.tolist() if hasattr(
        source_embedding, "tolist"
    ) else source_embedding

    where_filter = None

    if same_category:
        where_filter = {
            "category": {
                "$eq": source_metadata["category"]
            }
        }

    results = collection.query(
        query_embeddings=[source_embedding],
        n_results=min(collection.count(), top_k + 1),
        where=where_filter,
        include=["metadatas", "distances"]
    )

    recommendations = []

    for i, result_id in enumerate(results["ids"][0]):

        if result_id == product_id:
            continue

        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        similarity = max(0.0, min(1.0, 1.0 - distance))

        recommendations.append({
            "product_id": result_id,
            "name": metadata.get("name", "Unknown"),
            "category": metadata.get("category", "Unknown"),
            "material": metadata.get("material", "Unknown"),
            "colour": metadata.get("colour", "Unknown"),
            "price": metadata.get("price", "Unknown"),
            "similarity": round(similarity, 4)
        })

        if len(recommendations) >= top_k:
            break

    return recommendations


if __name__ == "__main__":

    print("\n========== CONTENT-BASED RECOMMENDER ==========")

    selected_product = "FUR00481"

    recommendations = recommend_similar_products(
        product_id=selected_product,
        top_k=5,
        same_category=True
    )

    if recommendations:

        for rank, product in enumerate(recommendations, start=1):

            print(f"\nRecommendation {rank}")
            print("Product ID:", product["product_id"])
            print("Name:", product["name"])
            print("Category:", product["category"])
            print("Material:", product["material"])
            print("Colour:", product["colour"])
            print("Price:", product["price"])
            print("Similarity:", product["similarity"])

    else:
        print("No recommendations found.")

    print("\n========== RECOMMENDATION COMPLETED ==========")

