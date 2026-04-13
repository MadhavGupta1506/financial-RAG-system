from sqlalchemy.orm import Session
from qdrant_client.models import Filter, FieldCondition, MatchAny
from db import SessionLocal, Document
from qdrant import qdrant_client, COLLECTION_NAME
from langchain_community.embeddings import JinaEmbeddings
import os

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
    Simulates calling a lightweight LLM to analyze the user query
    and decide which PostgreSQL tags we need to filter by.
    """
    # Mocking semantic extraction
    print(f"Analyzing query intent for: '{query}'")
    return ["financial-dataset"] # Assuming we extracted this tag from the query

def get_filtered_document_ids(tags: list):
    """
    Step 1 of Hybrid Retrieval: 
    Query PostgreSQL to get the IDs of documents matching our extracted tags.
    """
    db = SessionLocal()
    try:
        # In a fully populated DB, you would filter by tags:
        # docs = db.query(Document).filter(Document.tags.contains(tags)).all()
        
        # For our current test, we'll just fetch all documents
        docs = db.query(Document).all()
        doc_ids = [str(doc.id) for doc in docs]
        print(f"PostgreSQL Pre-filter return {len(doc_ids)} relevant document IDs.")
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
