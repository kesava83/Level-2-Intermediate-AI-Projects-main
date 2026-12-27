"""agent.py — LangGraph support agent"""
import os
from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv

load_dotenv()

llm        = ChatOpenAI(model="gpt-4o", temperature=0.3)
INDEX_NAME = os.getenv("PINECONE_INDEX", "support-kb")


class AgentState(TypedDict):
    session_id:   str
    user_message: str
    intent:       str           # "product_question" | "general" | "escalation"
    kb_context:   str
    response:     str
    history:      Annotated[list, operator.add]
    escalated:    bool


def classify_intent(state: AgentState) -> dict:
    msg    = state["user_message"].lower()
    # Simple heuristic — in production use LLM classifier
    if any(w in msg for w in ["speak to human","agent","escalate","manager","complaint"]):
        return {"intent": "escalation"}
    elif any(w in msg for w in ["how","what","why","when","price","feature","plan","billing","cancel"]):
        return {"intent": "product_question"}
    else:
        return {"intent": "general"}


def retrieve_kb(state: AgentState) -> dict:
    if state["intent"] != "product_question":
        return {"kb_context": ""}
    embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)
    docs = vectorstore.similarity_search(state["user_message"], k=4)
    return {"kb_context": "\n".join(d.page_content for d in docs)}


def generate_response(state: AgentState) -> dict:
    history_str = "\n".join(
        f"{m['role'].title()}: {m['content']}" for m in state["history"][-6:]
    )
    if state["intent"] == "escalation":
        return {"response": "I understand you'd like to speak with a human agent. I'm creating a support ticket now and a team member will be in touch within 2 hours. Your ticket ID will be shared shortly.",
                "escalated": True}

    context = f"Knowledge Base:\n{state['kb_context']}\n\n" if state["kb_context"] else ""
    prompt  = f"""You are a helpful, friendly customer support agent.
{context}Conversation history:
{history_str}

Customer: {state['user_message']}

Provide a helpful, concise response. If you don't know, say so honestly and offer to escalate."""
    resp = llm.invoke(prompt)
    return {"response": resp.content, "escalated": False}


def should_escalate(state: AgentState) -> str:
    return "escalate" if state.get("escalated") else "done"


def handle_escalation(state: AgentState) -> dict:
    from ticket_logger import log_ticket
    ticket_id = log_ticket(state["session_id"], state["user_message"], state["history"])
    return {"response": state["response"] + f" (Ticket: {ticket_id})"}


def build_support_agent():
    g = StateGraph(AgentState)
    g.add_node("classify",  classify_intent)
    g.add_node("retrieve",  retrieve_kb)
    g.add_node("respond",   generate_response)
    g.add_node("escalate",  handle_escalation)
    g.set_entry_point("classify")
    g.add_edge("classify", "retrieve")
    g.add_edge("retrieve", "respond")
    g.add_conditional_edges("respond", should_escalate, {"escalate":"escalate","done":END})
    g.add_edge("escalate", END)
    return g.compile()
