from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
model = ChatGroq(model="llama-3.3-70b-versatile")
from langgraph.graph import START,END,StateGraph
from typing import TypedDict,List
import json
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import re

class state(TypedDict):
    topic:str
    plan:str
    needs_research:bool
    raw_docs:List[str]
    retrieved_context:List[str]
    answer:str
    confidence_score:int
    self_eval:dict
    needs_update:bool
    max_tries:int

def planner(state:dict)->dict:
    topic=state['topic']
    planner_prompt=f"""
You are a research assistant.

Given a topic, generate 3–5 focused search queries that would help gather high-quality factual information.

Topic:
{topic}

Return only a JSON list of search queries.

"""
    resp=model.invoke(planner_prompt)
    text = resp.content if hasattr(resp, "content") else resp
    queries = json.loads(text)
    return{'plan':queries}

def search(state:dict) -> dict:
    try:
        plan=state['plan']
        from langchain_community.tools.tavily_search import TavilySearchResults  
        tool = TavilySearchResults(max_results=2)
        out: List[dict] = []
        for q in plan:
            results = tool.invoke({"query": q})
            for r in results or []:
                out.append(
                    {
                        "title": r.get("title") or "",
                        "url": r.get("url") or "",
                        "snippet": r.get("content") or r.get("snippet") or "",
                        "published_at": r.get("published_date") or r.get("published_at"),
                        "source": r.get("source"),
                    }
                )
        return {"raw_docs":out}
    except Exception:
        return {"raw_docs":[]}

def self_rag(state:dict)->dict:
    topic=state['topic']
    docs=PyPDFLoader("dummy_rag_document.pdf").load()
    chunks=RecursiveCharacterTextSplitter(chunk_size=600,chunk_overlap=100).split_documents(docs)
    embeddings=HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
    vector_store=FAISS.from_documents(chunks,embeddings)
    retriever=vector_store.as_retriever(search_kwargs={'k':3})
    retrieved_docs = retriever.invoke(topic)
    return {"retrieved_context":[d.page_content for d in retrieved_docs]}

def answer(state:dict)->dict:
    topic=state['topic']
    raw_docs = state.get('raw_docs', [])
    retrieved_context = state.get('retrieved_context', [])
    context=[]
    if raw_docs:
        context=raw_docs
    else:
        context=retrieved_context

    rag_prompt=f"""
You are a research writer.

Using ONLY the provided sources, write a concise research summary on the topic.

Rules:
- Cite sources inline using [1], [2], etc.
- Do not invent facts not present in the sources.
- If information is missing, say so explicitly.

Topic:
{topic}

Sources:
{context}

Output:
- Summary (with citations)
"""
    response=model.invoke(rag_prompt)
    return{"answer": response.content if hasattr(response, "content") else response}

def self_evaluator(state:dict)->dict:
    answer=state["answer"]
    raw_docs = state.get('raw_docs', [])
    retrieved_context = state.get('retrieved_context', [])
    context=[]
    if raw_docs:
        context=raw_docs
    else:
        context=retrieved_context
    self_evaluator_prompt=f"""
You are a fact-checking agent.

Given the answer and its sources, evaluate whether:
- All claims are supported by sources
- Any claims appear hallucinated or weakly supported
- Important aspects of the topic are missing

answer:{answer}
context:{context}
Return ONLY valid JSON:

{{
  "confidence_score": 0.0–1.0,
  "hallucination_flags": ["..."],
  "missing_topics": ["..."],
  "needs_correction": true/false
}}
"""
    response=model.invoke(self_evaluator_prompt)
    content = response.content if hasattr(response, "content") else response
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
            except Exception:
                parsed = {
                    "confidence_score": 0.2,
                    "hallucination_flags": ["Invalid JSON from evaluator"],
                    "missing_topics": [],
                    "needs_correction": True,
                }
        else:
            parsed = {
                "confidence_score": 0.2,
                "hallucination_flags": ["Empty/invalid evaluator output"],
                "missing_topics": [],
                "needs_correction": True,
            }

    return {
        "confidence_score": float(parsed.get("confidence_score", 0.2)),
        "needs_update": bool(parsed.get("needs_correction", True)),
        "self_eval": parsed
    }

def corrective(state: dict) -> dict:
    topic = state["topic"]
    self_eval = state.get('self_eval', {})             
    prev_queries = state.get('plan', [])               
    max_tries = state.get('max_tries', 0) 

    hallucinations = self_eval.get("hallucination_flags")
    missing_topics = self_eval.get("missing_topics")

    corrective_prompt = f"""
You are a research planner improving search queries for an autonomous agent.

Original topic:
{topic}

Previous search queries:
{prev_queries}

Issues found:
Hallucinations:
{hallucinations}

Missing topics:
{missing_topics}

Generate 2–4 refined, focused search queries that would help retrieve better sources to fix the issues above.

Return ONLY valid JSON as a list of strings:
["query 1", "query 2", "query 3"]
"""

    resp = model.invoke(corrective_prompt)
    content = resp.content if hasattr(resp, "content") else resp
    new_queries = json.loads(content)
    
    return {
        "plan": new_queries,
        "max_tries": max_tries + 1
    }

def needs_research(state:dict)->dict:
    topic=state['topic']
    decision=model.invoke(f"""
You are a routing agent.

Decide whether the following topic can be answered using a fixed local knowledge base
(technical docs, PDFs, static content) or requires fresh web search.

Topic:
{topic}

Return only one word:
- "search" if web search is required
- "self_rag" if local RAG is sufficient
""")

    if "search" in decision:
        return "search"
    return "self_rag"

def router(state:dict):
    if state['needs_update']:
        return "corrective"
    return "end"

def router_2(state:dict):
    if state['max_tries']>2:
        return "end"
    return "search"


graph=StateGraph(state)
graph.add_node("planner",planner)
graph.add_node("search",search)
graph.add_node("self_rag",self_rag)
graph.add_node("answer",answer)
graph.add_node("self_evaluator",self_evaluator)
graph.add_node("corrective",corrective)
graph.add_edge(START,"planner")
graph.add_conditional_edges("planner",needs_research,{
    "search":"search",
    "self_rag":"self_rag"
})
graph.add_edge("search", "answer")
graph.add_edge("self_rag", "answer")
graph.add_edge("answer","self_evaluator")
graph.add_conditional_edges("self_evaluator",router,{
    "corrective":"corrective",
    "end":END
})
graph.add_conditional_edges("corrective",router_2,{
    "search":"search",
    "end":END
    })

app=graph.compile()
inp=input("Enter your topic here:")
result = app.invoke({
    "topic": inp,
    "max_tries": 0,
    "needs_update": False,
    "raw_docs": [],           
    "retrieved_context": [],  
    "plan": [],               
    "self_eval": {},          
})

print(result['answer'])


