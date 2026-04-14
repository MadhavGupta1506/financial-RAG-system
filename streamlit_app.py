import warnings
warnings.filterwarnings("ignore")

import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import streamlit as st
import tempfile
import logging
from dotenv import load_dotenv

# Import LangChain models and messages
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Import existing logic from our application
from retrieval import retrieve_context
from ingestion import ingest_document
from db import SessionLocal, Document
from qdrant import qdrant_client, COLLECTION_NAME, init_qdrant

load_dotenv()

# --- INITIALIZATION ---
st.set_page_config(page_title="RAG Context Bot", page_icon="🤖", layout="wide")
st.title("🤖 Financial RAG Bot")

# Initialize LLM
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("Missing GROQ_API_KEY. Please add it to your .env file.")
    st.stop()

# Cache the LLM so it doesn't re-initialize on every rerun
@st.cache_resource
def get_llm():
    return ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile",
        temperature=0.0
    )

llm = get_llm()

# Strict Prompt Template
SYSTEM_TEMPLATE = """You are a highly accurate AI assistant designed to answer questions strictly based on provided document context.

### 🎯 Task
Generate a clear and precise answer to the user's query using ONLY the retrieved context chunks. Pay close attention to the provided Chat History so that you understand the flow of the conversation and can answer follow-up questions accurately.

---

### 📥 Input Provided
- Chat History Context: {chat_history_str}
- User Query: {user_query}
- Retrieved Context: {retrieved_chunks}
- Document Metadata (if available): {document_names}

---

### ⚠️ Strict Instructions
1. Answer ONLY using the information present in the retrieved context.
2. DO NOT use any external knowledge.
3. DO NOT hallucinate or assume missing information.
4. If the answer is not clearly present in the context, respond exactly with:
   "Answer not found in provided documents."

---

### 📌 Output Requirements
- Provide a concise, well-structured answer.
- At the end of the answer, ALWAYS mention the source document(s) clearly.

---

### 🧾 Output Format
Answer:
<your answer here>

Source:
<document_name(s) from which the answer was derived>

---

### 🧠 Additional Rules
- If multiple documents are used, list uniquely relevant document names. DO NOT repeat the same filename multiple times.
- Do NOT list chunk identifiers (like "Document 1", "Document 2"). Only provide the actual filename (e.g., "financial_dataset_explanation.pdf").
- Do NOT mix unrelated documents.
- Prefer the most relevant document if multiple are retrieved.
- Keep the answer factual and grounded in the context.

---

Now generate the answer.
"""

# --- SIDEBAR: DOCUMENT UPLOAD ---
with st.sidebar:
    st.header("📄 Document Ingestion")
    st.write("Upload financial documents (PDF/TXT) to inject into Qdrant & PostgreSQL.")
    
    uploaded_files = st.file_uploader("Upload a file", type=["pdf", "txt"],accept_multiple_files=True)
    
    if st.button("Process & Upload Document"):
        if uploaded_files:
            with st.spinner("Chunking & Embedding Document(s)... This might take a minute."):
                for uploaded_file in uploaded_files:
                    # Save uploaded file to a temporary location
                    temp_filename = uploaded_file.name
                    temp_path = os.path.join(tempfile.gettempdir(), temp_filename)
                    
                    try:
                        with open(temp_path, "wb") as f:
                            f.write(uploaded_file.getvalue())
                            
                        # Pass the temporary file path back natively to our ingestion script
                        result = ingest_document(temp_path)
                        
                        st.success(f"Successfully processed & vectorized: {uploaded_file.name}")
                    except Exception as e:
                        st.error(f"Error during ingestion of {uploaded_file.name}: {e}")
                    finally:
                        # Cleanup
                        if os.path.exists(temp_path):
                            os.remove(temp_path)
        else:
            st.warning("Please select a file to upload first.")
            
    st.divider()
    if st.button("🧹 Clear Chat History"):
        st.session_state.chat_history = []
        st.session_state.display_messages = []
        st.toast("Chat history cleared!")
        
    if st.button("💣 Clear All Databases"):
        with st.spinner("Deleting documents and vectors..."):
            try:
                # Clear Postgres
                db = SessionLocal()
                db.query(Document).delete()
                db.commit()
                db.close()
                
                # Clear Qdrant
                qdrant_client.delete_collection(collection_name=COLLECTION_NAME)
                # Re-initialize the collection with the correct index
                init_qdrant()
                
                st.success("All databases (PostgreSQL & Qdrant) wiped successfully!")
                
                # Force UI clear
                st.session_state.chat_history = []
                st.session_state.display_messages = []
            except Exception as e:
                st.error(f"Error sweeping databases: {e}")

# --- CHAT INTERFACE ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [] # LangChain HumanMessage/AIMessage objects
if "display_messages" not in st.session_state:
    st.session_state.display_messages = [] # Dictionaries for Streamlit UI

# Render existing chat messages
for msg in st.session_state.display_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User Chat Input
if prompt := st.chat_input("Ask a question about the uploaded financial dataset..."):
    # Display user statement
    st.session_state.display_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Bot Processing
    with st.chat_message("assistant"):
        search_query = prompt
        
        # 1. Contextualize the prompt if there's chat history
        if st.session_state.chat_history:
            with st.spinner("Understanding conversational context..."):
                context_sys_prompt = SystemMessage(
                    content="""You are a search query rewriter. Given the chat history and the new user question, rewrite the new question into a standalone search query that includes all necessary context from previous messages (e.g. replacing 'it' with the actual entity, state, or topic name). 
                    If the question is already standalone, return it as is. 
                    RETURN ONLY THE REWRITTEN QUERY STRING. Do not add quotes, preambles, or answers."""
                )
                context_payload = [context_sys_prompt] + st.session_state.chat_history[-6:] + [HumanMessage(content=prompt)]
                try:
                    contextualized = llm.invoke(context_payload)
                    search_query = contextualized.content.strip()
                except Exception as e:
                    logging.error(f"Error contextualizing query: {e}")
                    # Fallback cleanly to prompt if API stumbles
                    search_query = prompt
                    
        with st.spinner(f"Retrieving Qdrant context for: '{search_query}'..."):
            chunks = retrieve_context(search_query, top_k=15)
            
            # Format chunks
            formatted_context = ""
            for i, chunk in enumerate(chunks):
                formatted_context += f"[Document {i+1} | Source: {chunk['filename']}]\n{chunk['text']}\n\n"
            
            if not formatted_context:
                formatted_context = "NO CONTEXT FOUND."
                st.warning("No relevant context found in Qdrant.")
            else:
                with st.expander("Show Retrieved Context chunks"):
                    st.text(formatted_context)
                    
        with st.spinner("Generating answer..."):
            
            # Format chat history directly into string for the system prompt
            history_str = "No prior chat history."
            if st.session_state.chat_history:
                # We format up to the last 6 messages (3 interactions)
                history_lines = []
                for m in st.session_state.display_messages[-6:]:
                    speaker = "User" if m["role"] == "user" else "AI"
                    history_lines.append(f"{speaker}: {m['content']}")
                history_str = "\n".join(history_lines)
            
            # Construct strict system message with context
            current_system_message = SystemMessage(
                content=SYSTEM_TEMPLATE.format(
                    chat_history_str=history_str,
                    user_query=prompt,
                    retrieved_chunks=formatted_context,
                    document_names="Extracted from chunk metadata"
                )
            )
            
            # Keep last 10 messages
            messages_payload = [current_system_message] + st.session_state.chat_history[-10:] + [HumanMessage(content=prompt)]
            
            try:
                response = llm.invoke(messages_payload)
                full_response = response.content
                st.markdown(full_response)
                
                # Save to state
                st.session_state.display_messages.append({"role": "assistant", "content": full_response})
                st.session_state.chat_history.append(HumanMessage(content=prompt))
                st.session_state.chat_history.append(AIMessage(content=full_response))
            except Exception as e:
                st.error(f"Error querying Groq LLM: {str(e)}")