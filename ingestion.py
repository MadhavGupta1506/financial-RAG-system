import os
import uuid
import pdfplumber
import logging
from qdrant_client.models import PointStruct
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import JinaEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from db import SessionLocal, Document
import json
from qdrant import qdrant_client, COLLECTION_NAME
from dotenv import load_dotenv

# Set up comprehensive logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

load_dotenv()
# Initialize Jina Embeddings
jina_token = os.getenv("JINA_API_KEY")
if not jina_token:
    raise ValueError("JINA_API_KEY is not set in the environment variables.")

logger.info("Initializing Jina Embeddings API...")
embeddings_model = JinaEmbeddings(
    jina_api_key=jina_token,
    model_name="jina-code-embeddings-1.5b"
)

def extract_metadata(text_content):
    """
    Uses Groq LLM to generate a concise, accurate summary and relevant tags from the document.
    """
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        logger.warning("GROQ_API_KEY not set. Falling back to mocked metadata.")
        return {
            "summary": "Auto-generated summary fallback. " + text_content[:100].replace('\n', ' ') + "...",
            "tags": ["financial-dataset", "fallback"]
        }

    try:
        # Define the LLM with ZERO retries. If we hit a rate limit (429), it will immediately throw an exception.
        # This lets us catch it immediately and return fallback tags without freezing the user's UI for 20 seconds.
        llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name="llama-3.3-70b-versatile",  # Used 8B model which has much higher RPM tiers for ingestion mapping
            temperature=0.0,
            max_retries=0 # Do NOT stick in long retry queues! Throw 429 exceptions immediately.
        )
        
        system_prompt = """You are an expert financial data analyst and document archivist.
Analyze the provided document text and generate a comprehensive, densely packed summary (3-5 sentences) that captures the core subjects, key financial metrics, entities (like states/countries), and primary topics discussed. 
Then, extract 5-10 highly relevant and specific keywords or tags (e.g., specific target terms like "GSDP", "Union Budget 2025-26", "Fiscal Deficit", "Haryana").

You MUST return the output ONLY as a valid JSON object with EXACTLY these two keys:
{
  "summary": "your comprehensive summary here",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5"]
}
DO NOT wrap the JSON in markdown code blocks. Result must be completely parseable by Python's json.loads()."""

        # Truncate text drastically to avoid hitting Groq's extremely strict 
        # free-tier Tokens-Per-Minute (TPM) limits during ingestion
        truncated_text = text_content[:3000] 
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Document Text:\n{truncated_text}")
        ]
        
        response = llm.invoke(messages)
        content = response.content.strip()
        
        # Attempt to strip common markdown json wrappers just in case
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
            
        metadata = json.loads(content.strip())
        
        return {
            "summary": metadata.get("summary", "No summary generated."),
            "tags": metadata.get("tags", [])
        }
    except Exception as e:
        logger.error(f"Error extracting metadata with LLM (likely API rate limit or JSON parse failure): {e}")
        # Return generic structural info if the free tier API hard blocks us
        fallback_summary = "This document contains relevant structural text. Auto-LLM tagging failed."
        return {
            "summary": fallback_summary,
            "tags": []
        }

def extract_pdf_with_structure(filepath: str):
    """
    Extracts text from PDF while trying to maintain paragraph/table block structures.
    """
    full_text = ""
    # We will simply extract text page by page with pdfplumber which maintains layout better than basic PyPDF
    with pdfplumber.open(filepath) as pdf:
        for page in pdf.pages:
            extracted = page.extract_text(x_tolerance=2, y_tolerance=3)
            if extracted:
                full_text += extracted + "\n\n"
    return full_text

def smart_chunk_and_embed(document_id, filename, full_text, tags):
    """
    Chunks text and prepends context to every chunk before embedding it.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""] # Favors splitting at paragraphs
    )
    logger.info("Splitting text into smart chunks...")
    chunks = text_splitter.split_text(full_text)
    logger.info(f"Created {len(chunks)} smart chunks. Starting embedding process...")

    points = []
    for i, chunk_text in enumerate(chunks):
        try:
            logger.info(f"Embedding chunk {i+1}/{len(chunks)}...")
            
            # SMART EMBEDDING RULE 2: Contextual Prepending
            tag_str = ", ".join(tags)
            prepended_text = f"Source: {filename} | Tags: {tag_str}\n---\n{chunk_text}"
            
            # Heavy cleaning of text of null bytes and weird pdf artifacts that break API encodings
            # Strips ALL non-printable characters except standard newlines and tabs
            import re
            prepended_text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]', '', prepended_text)
            prepended_text = prepended_text.replace('\ufffd', '').strip()
            
            if not prepended_text:
                logger.warning(f"Chunk {i+1} became empty after cleaning. Skipping.")
                continue

            vector = embeddings_model.embed_query(prepended_text)
            logger.debug(f"Chunk {i+1} embedded successfully. Vector size: {len(vector)}")
            
            payload = {
                "document_id": document_id,
                "filename": filename,
                "chunk_index": i,
                "text": chunk_text,
                "tags": tags
            }
            
            point = PointStruct(
                id=str(uuid.uuid4()), 
                vector=vector, 
                payload=payload
            )
            points.append(point)
        except Exception as e:
            logger.error(f"Failed to embed chunk {i+1}. Error: {e}. Skipping this chunk to save the rest of the document.")
            continue # Instead of raising, we skip bad chunks so the upload completes
            
    logger.info(f"Finished embedding {len(points)} chunks.")
    return points

def ingest_document(filepath: str):
    if not os.path.exists(filepath):
        logger.error(f"File not found: {filepath}")
        return

    logger.info(f"Starting ingestion process for file: {filepath}")
    filename = os.path.basename(filepath)

    # 1. Load the document smartly
    logger.info("Extracting text from file...")
    if filepath.endswith('.pdf'):
        full_text = extract_pdf_with_structure(filepath)
    else:
        docs = TextLoader(filepath).load()
        full_text = "\n".join([doc.page_content for doc in docs])
    
    if not full_text.strip():
        logger.warning(f"Empty text returned from {filename}. Aborting.")
        return

    # 2. Extract Metadata via LLM (Mocked right now)
    logger.info("Extracting metadata...")
    metadata = extract_metadata(full_text)
    
    logger.info("Connecting to PostgreSQL...")
    db = SessionLocal()
    try:
        # 3. Create Postgres Record
        logger.info("Inserting document record into Postgres...")
        doc_record = Document(
            filename=filename,
            summary=metadata["summary"],
            tags=metadata["tags"]
        )
        db.add(doc_record)
        db.commit()
        db.refresh(doc_record)
        
        document_id = str(doc_record.id)
        logger.info(f"Stored metadata in Postgres. Document ID generated: {document_id}")

        # 4. Smart Chunking & Embedding
        points = smart_chunk_and_embed(document_id, filename, full_text, metadata["tags"])

        # 5. Batch upload to Qdrant
        logger.info(f"Connecting to Qdrant to upsert {len(points)} vectors...")
        res = qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )
        logger.info(f"Vector upsert completed! Qdrant status: {res.status}")

    except Exception as e:
        db.rollback()
        logger.error(f"CRITICAL ERROR during ingestion pipeline: {e}", exc_info=True)
        raise e
    finally:
        db.close()
        logger.info("Database session closed.")
    logger.info("=== SCRIPT END ===")