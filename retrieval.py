from sqlalchemy.orm import Session
from qdrant_client.models import Filter, FieldCondition, MatchAny
from db import SessionLocal, Document
from qdrant import qdrant_client, COLLECTION_NAME
from langchain_community.embeddings import JinaEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
import os
import json

from dotenv import load_dotenv

load_dotenv()
# Initialize Jina Embeddings API
jina_token = os.getenv("JINA_API_KEY")
if not jina_token:
    raise ValueError("JINA_API_KEY is not set in the environment variables.")

embeddings_model = JinaEmbeddings(
    jina_api_key=jina_token,
    model_name="jina-code-embeddings-1.5b"
)

def extract_search_intent(query: str):
    """
    Uses a lightweight LLM to analyze the user query and decide
    which key terms/tags we should ideally filter by in PostgreSQL.
    """
    print(f"Analyzing query intent for: '{query}'")
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        print("GROQ_API_KEY not set. Returning empty tags.")
        return []

    try:
        # Use the highly-capable but extremely fast instant model to map query intent seamlessly
        llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name="llama-3.1-8b-instant",  
            temperature=0.0,
            max_retries=0 
        )
        
        system_prompt = """You are an expert search query analyzer.
Analyze the provided user query and extract 1-3 broad categorical keywords, acronyms, or tags that represent the main topic (e.g. "budget", "finance", "GSDP", "deficit").
DO NOT wrap the JSON in markdown code blocks. You MUST return ONLY a valid JSON array of string tags. 
Valid Example: ["budget", "finance"]"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Query:\n{query}")
        ]
        
        response = llm.invoke(messages)
        content = response.content.strip()
        
        # Clean stripping of common auto-generated markdown wrappings
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
            
        tags = json.loads(content.strip())
        
        if isinstance(tags, list) and len(tags) > 0:
            print(f"LLM dynamically extracted these search tags: {tags}")
            return tags
            
        return []

    except Exception as e:
        print(f"Error during intent extraction: {e}")
        return []

def get_filtered_document_ids(tags: list):
    """
    Step 1 of Hybrid Retrieval: 
    Query PostgreSQL to get the IDs of documents matching our extracted tags directly using SQL.
    """
    from sqlalchemy import or_, cast, String
    
    db = SessionLocal()
    try:
        # If we have dynamically extracted tags, we query the DB directly to save memory
        if tags:
            # We cast the JSONB tags column to String to allow case-insensitive ILIKE matching
            # This avoids pulling the entire database of documents into Python memory
            filter_conditions = [cast(Document.tags, String).ilike(f"%{tag}%") for tag in tags]
            filtered_docs = db.query(Document).filter(or_(*filter_conditions)).all()
            
            # If the SQL query found matches, use them to isolate the search!
            if filtered_docs:
                docs = filtered_docs
                print(f"PostgreSQL Pre-filter successfully narrowed search space to {len(docs)} documents based on tags.")
            else:
                print("Tags were extracted, but no exact DB matches found. Falling back to searching all documents.")
                docs = db.query(Document).all()
        else:
            print("No specific tags extracted. Searching across all uploaded documents.")
            docs = db.query(Document).all()
            
        doc_ids = [str(doc.id) for doc in docs]
        return doc_ids
    finally:
        db.close()

def retrieve_context(query: str, top_k: int = 8):
    """
    Step 2 of Hybrid Retrieval:
    Embed the query and search Qdrant ONLY within the pre-filtered document IDs.
    """
    # 1. Pipeline Routing -> Postgres
    tags = extract_search_intent(query)
    doc_ids = get_filtered_document_ids(tags)
    
    if not doc_ids:
        print("No matching documents found in Postgres. Aborting vector search.")
        return []

    # 2. Embed User Query
    print("Embedding user query...")
    query_vector = embeddings_model.embed_query(query)

    # 3. Create Qdrant Filter (The magic of avoiding hallucination from wrong documents)
    search_filter = Filter(
        must=[
            FieldCondition(
                key="document_id",
                match=MatchAny(any=doc_ids)
            )
        ]
    )

    # 4. Perform Dense Vector Search
    print(f"Searching Qdrant for top {top_k} chunks...")
    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=search_filter,
        limit=top_k
    ).points

    # 5. Format and return results
    retrieved_chunks = []
    for res in results:
        payload = res.payload
        retrieved_chunks.append({
            "filename": payload.get("filename", "Unknown"),
            "text": payload.get("text", ""),
            "score": res.score
        })
        
    return retrieved_chunks
