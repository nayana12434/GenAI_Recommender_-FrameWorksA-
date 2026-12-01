
import pandas as pd
import os

# Load original dataset
df = pd.read_csv("data/raw/products.csv")

print("Original dataset loaded successfully!")
print("Total rows:", len(df))

# Remove exact duplicate records
df = df.drop_duplicates()

# Normalize text columns
text_columns = [
    "Product_Name",
    "Category",
    "Material",
    "Colour",
    "Style",
    "Room_Type"
]

for col in text_columns:
    df[col] = df[col].astype("string").str.strip()

# Standardize capitalization
df["Product_Name"] = df["Product_Name"].str.title()
df["Category"] = df["Category"].str.title()
df["Material"] = df["Material"].str.title().replace({
    "Mdf": "MDF"
})
df["Colour"] = df["Colour"].str.title()
df["Style"] = df["Style"].str.title()
df["Room_Type"] = df["Room_Type"].str.title()

# Generate product descriptions
def generate_description(row):

    style = row["Style"]
    material = row["Material"]
    category = row["Category"]
    colour = row["Colour"]

    if pd.isna(row["Price"]):
        price = "Not specified"
    else:
        price = f"{row['Price']:,.0f}"

    description = (
        f"{style} {material} {category} "
        f"in {colour} colour. "
        f"Price: {price}."
    )

    return description


# Create embedding text column
df["Embedding_Text"] = df.apply(
    generate_description,
    axis=1
)

# Create output directory
os.makedirs("data/processed", exist_ok=True)

# Save processed dataset
output_path = "data/processed/products_with_descriptions.csv"

df.to_csv(output_path, index=False)

# Display generated descriptions
print("\nGenerated Product Descriptions:")
print(
    df[["Product_ID", "Embedding_Text"]].to_string(index=False)
)

# Processing summary
print("\n----- Processing Summary -----")
print("Total rows after duplicate removal:", len(df))
print("Descriptions generated:", df["Embedding_Text"].notna().sum())
print("Missing prices:", df["Price"].isna().sum())
print("Output saved to:", output_path)
