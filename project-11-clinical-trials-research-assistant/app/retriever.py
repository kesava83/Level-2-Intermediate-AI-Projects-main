"""
retriever.py
Loads the FAISS index and builds a LangChain RetrievalQA chain.
"""
import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

INDEX_PATH = "vector_store/clinical_trials"

PROMPT_TEMPLATE = """
You are a clinical research assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I could not find relevant information in the loaded trials."
Always cite the source document and page number at the end of your answer.

Context:
{context}

Question: {question}

Answer (with citations):
"""

def build_qa_chain(k: int = 5) -> RetrievalQA:
    embeddings   = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore  = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
    retriever    = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})
    prompt       = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "question"])
    llm          = ChatOpenAI(model="gpt-4o", temperature=0.1)
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )
