
import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Project paths
INPUT_FILE = "data/raw/products.csv"
OUTPUT_DIR = "data/processed"

EMBEDDINGS_FILE = os.path.join(
    OUTPUT_DIR, "product_embeddings.npy"
)

METADATA_FILE = os.path.join(
    OUTPUT_DIR, "products_with_embeddings.csv"
)

# Selected embedding model
MODEL_NAME = "all-MiniLM-L6-v2"


def generate_embedding_text(row):
    """Create text from product attributes for embedding."""

    style = str(row["style"]).strip()
    material = str(row["material"]).strip()
    category = str(row["category"]).strip()
    colour = str(row["colour"]).strip()
    price = row["price"]

    if pd.isna(price):
        price_text = "Not specified"
    else:
        price_text = f"{price:,.0f}"

    return (
        f"{style} {material} {category} "
        f"in {colour} colour. "
        f"Price: {price_text}."
    )


def main():

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load product dataset
    print("Loading product dataset...")
    df = pd.read_csv(INPUT_FILE)

    print("Total products loaded:", len(df))

    # Check required columns
    required_columns = [
        "product_id",
        "style",
        "material",
        "category",
        "colour",
        "price"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # Remove duplicate product IDs
    df = df.drop_duplicates(
        subset=["product_id"]
    ).copy()

    # Generate text for embeddings
    print("\nCreating product descriptions...")

    df["Embedding_Text"] = df.apply(
        generate_embedding_text,
        axis=1
    )

    # Check for missing descriptions
    if df["Embedding_Text"].isna().any():
        raise ValueError("Missing embedding descriptions found.")

    # Load sentence transformer model
    print("\nLoading embedding model:", MODEL_NAME)

    model = SentenceTransformer(MODEL_NAME)

    # Generate sentence embeddings
    print("\nGenerating sentence embeddings...")

    embeddings = model.encode(
        df["Embedding_Text"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    # Save embeddings as NumPy file
    np.save(EMBEDDINGS_FILE, embeddings)

    # Save metadata with corresponding embedding index
    df["embedding_index"] = range(len(df))
    df["embedding_model"] = MODEL_NAME

    df.to_csv(
        METADATA_FILE,
        index=False
    )

    # Verification
    print("\n========== EMBEDDING SUMMARY ==========")
    print("Products processed:", len(df))
    print("Embedding shape:", embeddings.shape)
    print("Embedding dimensions:", embeddings.shape[1])
    print("Model used:", MODEL_NAME)
    print("Embeddings saved to:", EMBEDDINGS_FILE)
    print("Metadata saved to:", METADATA_FILE)

    # Final checks
    assert embeddings.shape == (len(df), 384)
    assert np.isfinite(embeddings).all()

    print("\nSUCCESS: All product embeddings generated!")
    print("All embedding values are valid.")


if __name__ == "__main__":
    main()
