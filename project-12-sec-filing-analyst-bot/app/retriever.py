"""retriever.py — Conversational RAG chain with Pinecone"""
import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

INDEX_NAME = os.getenv("PINECONE_INDEX", "sec-filings")

SYSTEM_PROMPT = """You are a financial analyst assistant specialising in SEC filings.
Answer questions using ONLY the provided context from the filing documents.
Always mention the specific filing (ticker, year, type) your answer comes from.
If the context does not contain the answer, say so clearly — do not speculate.

Context: {context}
Chat history: {chat_history}
Question: {question}
Answer:"""


def build_chain(ticker_filter: str = None):
    embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")
    search_kwargs = {"k": 6}
    if ticker_filter:
        search_kwargs["filter"] = {"ticker": ticker_filter.upper()}

    vectorstore = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)
    retriever   = vectorstore.as_retriever(search_kwargs=search_kwargs)
    memory      = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key="answer")
    llm         = ChatOpenAI(model="gpt-4o", temperature=0.1)

    return ConversationalRetrievalChain.from_llm(
        llm=llm, retriever=retriever, memory=memory,
        return_source_documents=True, verbose=False,
    )
