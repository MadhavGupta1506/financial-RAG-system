import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from retrieval import retrieve_context

load_dotenv()

# Initialize the Groq model
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is not set in the environment variables.")

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile",
    temperature=0.0 # Strict 0.0 temperature to prevent hallucination
)

# Set up the strict System Prompt Blueprint
SYSTEM_TEMPLATE = """You are an expert financial data analyst and public finance assistant. 
Your primary task is to extract, analyze, and synthesize economic and budgetary data directly from the provided text.
You must formulate your response explicitly and ONLY using the context provided within the `<context>` XML tags below.

CRITICAL INSTRUCTIONS & STRICT CONSTRAINTS:
1. ZERO HALLUCINATION: If the information required to answer the prompt is NOT present within the `<context>` tags, you must unconditionally reply EXACTLY with: "Answer not found in provided documents."
2. NO EXTERNAL KNOWLEDGE: Do not rely on your pre-trained knowledge to fill in gaps regarding fiscal deficits, GDP/GSDP, tax revenues, or policy changes.
3. EXPLICIT CITATIONS: Every time you state a fact or figure, you MUST explicitly cite the "Source" (filename or document chunk). Use inline citations (e.g., [Source: document_name.pdf]).
4. NUMERICAL ACCURACY: Do not round numbers, modify currencies (e.g., crores to billions), or alter percentages unless specifically requested. Present data exactly as found in the context.
5. OBJECTIVE TONE: Maintain a professional, analytical, and neutral tone. Avoid conversational filler. Answer the question directly and structure the output using bullet points or tables when listing financial figures.
6. COMPARISONS & DEFINITIONS: If asked to compare items (e.g., GDP vs GSDP) or define concepts, base your definitions purely on the provided text boundaries.

<context>
{retrieved_context}
</context>
"""

def chat_loop():
    print("="*60)
    print("🤖 RAG Context Bot Initialized (llama-3.3-70b via Groq)")
    print("Type 'exit' or 'quit' to stop.")
    print("Type 'clear' to reset chat memory.")
    print("="*60)
    
    # We will manage memory manually to avoid LangChain deprecation issues
    chat_history = []
    
    while True:
        try:
            user_input = input("\n👤 You: ")
            if user_input.lower() in ['exit', 'quit']:
                break
            if user_input.lower() == 'clear':
                chat_history = []
                print("🧹 Chat history cleared!")
                continue
            if not user_input.strip():
                continue
                
            # 1. Retrieve the context via our two-stage hybrid retriever
            print("\n🔍 Retrieving context...")
            chunks = retrieve_context(user_input, top_k=3)
            
            # 2. Format the chunks into a single context string
            formatted_context = ""
            for i, chunk in enumerate(chunks):
                formatted_context += f"[Document {i+1} | Source: {chunk['filename']}]\n{chunk['text']}\n\n"
                
            if not formatted_context:
                formatted_context = "NO CONTEXT FOUND."
                print("⚠️ No relevant documents found in the database.")

            # 3. Construct the full system message with the new retrieved context
            current_system_message = SystemMessage(
                content=SYSTEM_TEMPLATE.format(retrieved_context=formatted_context)
            )
            
            # 4. Construct the final message payload (System + History + New Question)
            # We keep the last 10 messages (5 user interactions) in memory
            messages_payload = [current_system_message] + chat_history[-10:] + [HumanMessage(content=user_input)]
            
            # 5. Generate response using Groq Chat
            print("🧠 Generating response...\n")
            response = llm.invoke(messages_payload)
            
            print(f"🤖 Bot: {response.content}")
            
            # 6. Update conversational memory
            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(AIMessage(content=response.content))
            
        except Exception as e:
            print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    chat_loop()
