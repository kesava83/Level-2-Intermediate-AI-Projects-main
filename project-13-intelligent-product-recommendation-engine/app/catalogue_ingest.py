"""catalogue_ingest.py — Embed and upsert product catalogue to Pinecone"""
import os, argparse
import pandas as pd
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

load_dotenv()
client     = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
INDEX_NAME = os.getenv("PINECONE_INDEX", "product-catalogue")
BATCH_SIZE = 50


def embed_texts(texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [r.embedding for r in response.data]


def ingest_catalogue(csv_path: str):
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    if INDEX_NAME not in [i.name for i in pc.list_indexes()]:
        pc.create_index(INDEX_NAME, dimension=1536,
                        spec=ServerlessSpec(cloud="aws", region="us-east-1"))
    index = pc.Index(INDEX_NAME)

    df = pd.read_csv(csv_path)
    # Build text representation for embedding
    df["embed_text"] = (
        df["name"] + ". " + df["category"] + ". " +
        df["description"] + ". Tags: " + df["tags"].fillna("")
    )

    for start in range(0, len(df), BATCH_SIZE):
        batch = df.iloc[start:start + BATCH_SIZE]
        texts = batch["embed_text"].tolist()
        embeddings = embed_texts(texts)

        vectors = []
        for i, (_, row) in enumerate(batch.iterrows()):
            vectors.append({
                "id":     str(row["product_id"]),
                "values": embeddings[i],
                "metadata": {
                    "name":        row["name"],
                    "category":    row["category"],
                    "price":       float(row["price"]),
                    "rating":      float(row.get("rating", 4.0)),
                    "description": row["description"][:500],
                    "tags":        row.get("tags", ""),
                }
            })
        index.upsert(vectors=vectors)
        print(f"Upserted batch {start}–{start+len(batch)}")

    print(f"Ingestion complete. {len(df)} products in index.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="samples/sample_catalogue.csv")
    args = parser.parse_args()
    ingest_catalogue(args.csv)
