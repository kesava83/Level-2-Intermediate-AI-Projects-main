"""coder.py — RAG medical coding chain"""
import json, os
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv

load_dotenv()
client     = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
INDEX_NAME = os.getenv("PINECONE_INDEX", "icd10-codes")

CODING_PROMPT = """You are a certified medical coder (CPC). Using the ICD-10 reference below,
suggest the most appropriate diagnostic codes for this clinical note.

ICD-10 Reference:
{reference}

Clinical Note:
{note}

Return ONLY valid JSON — a list of up to 5 code suggestions:
[{{"code":"X00.0","description":"...","confidence":0.0-1.0,"reasoning":"one sentence"}}]

Rules:
- Only suggest codes supported by the clinical note
- Order by confidence (highest first)
- Include the full ICD-10 code and official description
- Never invent codes not present in the reference"""


def suggest_codes(clinical_note: str, top_k: int = 8) -> list[dict]:
    embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)
    docs        = vectorstore.similarity_search(clinical_note, k=top_k)
    reference   = "\n".join(d.page_content for d in docs)

    resp = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": CODING_PROMPT.format(
            reference=reference, note=clinical_note)}],
        temperature=0.1,
    )
    raw = json.loads(resp.choices[0].message.content)
    return raw if isinstance(raw, list) else raw.get("suggestions", [])
