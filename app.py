import pysqlite3
import sys
sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")

import os
import asyncio
import time
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
# from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import PromptTemplate

# Load environment variables
# load_dotenv()

# FastAPI setup
app = FastAPI(title="DevDocs Assistant", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class QuestionRequest(BaseModel):
    question: str

class QuestionResponse(BaseModel):
    answer: str
    processing_time: float
    source: str

# Vectorstore setup
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(
    persist_directory="vectorstore",
    embedding_function=embeddings,
    collection_name="devdocs"
)

# Optimized LLM configuration (Change this line to change MODELS)
llm = ChatOllama(
    model="tinyllama", 
    temperature=0.1,
    num_predict=200,
    num_thread=2,
    top_k=20,
    repeat_penalty=1.1,
    stop=["\n\n", "###", "Human:"]
)

# prompt templates
RAG_PROMPT = PromptTemplate.from_template("""
Use the context to answer the question. Be concise and accurate.

Context: {context}

Question: {question}

Answer: 
""")

SIMPLE_PROMPT = PromptTemplate.from_template("""
Answer the following question concisely:

Question: {question}

Answer:
""")

# Helper functions
def get_documents(question: str, k: int = 2):
    """Retrieve documents with error handling and timing"""
    try:
        start_time = time.time()
        docs = vectorstore.similarity_search(question, k=k)
        retrieval_time = time.time() - start_time
        
        if not docs:
            return "No relevant documents found.", retrieval_time
        
        # Limit context length for faster processing
        context_text = "\n\n".join([doc.page_content for doc in docs])
        if len(context_text) > 1500:
            context_text = context_text[:1500] + "..."
            
        return context_text, retrieval_time
    except Exception as e:
        return f"Error retrieving documents: {str(e)}", 0

def rag_chain(question: str):
    """Optimized RAG chain with timing"""
    total_start = time.time()
    
    try:
        # Retrieve documents
        context, retrieval_time = get_documents(question, k=2)
        
        # Format prompt
        prompt_start = time.time()
        formatted_prompt = RAG_PROMPT.format(context=context, question=question)
        prompt_time = time.time() - prompt_start
        
        # Generate response
        llm_start = time.time()
        response = llm.invoke(formatted_prompt)
        llm_time = time.time() - llm_start
        
        total_time = time.time() - total_start
        
        print(f"RAG Timing - Retrieval: {retrieval_time:.2f}s, Prompt: {prompt_time:.2f}s, LLM: {llm_time:.2f}s, Total: {total_time:.2f}s")
        
        return response, total_time
        
    except Exception as e:
        total_time = time.time() - total_start
        raise Exception(f"RAG processing failed after {total_time:.2f}s: {str(e)}")

def simple_chain(question: str):
    """Simple question answering without retrieval"""
    start_time = time.time()
    
    try:
        formatted_prompt = SIMPLE_PROMPT.format(question=question)
        response = llm.invoke(formatted_prompt)
        processing_time = time.time() - start_time
        
        print(f"Simple QA Time: {processing_time:.2f}s")
        return response, processing_time
        
    except Exception as e:
        processing_time = time.time() - start_time
        raise Exception(f"Simple QA failed after {processing_time:.2f}s: {str(e)}")

# API endpoints
@app.post("/ask", response_model=QuestionResponse)
async def ask_question(req: QuestionRequest):
    """
    Full RAG endpoint with document retrieval and context-aware answering.
    Uses timeout of 45 seconds.
    """
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    if len(question) > 500:
        raise HTTPException(status_code=400, detail="Question too long. Maximum 500 characters.")
    
    try:
        result, processing_time = await asyncio.wait_for(
            asyncio.get_event_loop().run_in_executor(None, rag_chain, question),
            timeout=45.0
        )
        
        return QuestionResponse(
            answer=result.content,
            processing_time=round(processing_time, 2),
            source="rag"
        )
        
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=408, 
            detail="Request timed out after 45 seconds. Please try a simpler question or use /simple_ask endpoint."
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"RAG processing error: {str(e)}"
        )

# @app.post("/simple_ask", response_model=QuestionResponse)
# async def simple_ask(req: QuestionRequest):
#     """
#     Fast question answering without document retrieval.
#     Uses timeout of 20 seconds.
#     """
#     question = req.question.strip()
#     if not question:
#         raise HTTPException(status_code=400, detail="Question cannot be empty")
    
#     if len(question) > 500:
#         raise HTTPException(status_code=400, detail="Question too long. Maximum 500 characters.")
    
#     try:
#         result, processing_time = await asyncio.wait_for(
#             asyncio.get_event_loop().run_in_executor(None, simple_chain, question),
#             timeout=20.0
#         )
        
#         return QuestionResponse(
#             answer=result.content,
#             processing_time=round(processing_time, 2),
#             source="direct"
#         )
        
#     except asyncio.TimeoutError:
#         raise HTTPException(
#             status_code=408, 
#             detail="Request timed out after 20 seconds. Please try a shorter question."
#         )
#     except Exception as e:
#         raise HTTPException(
#             status_code=500, 
#             detail=f"QA processing error: {str(e)}"
#         )

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "DevDocs Assistant API",
        "version": "1.0.0",
        "model": "tinyllama",
        "endpoints": {
            "POST /ask": "Full RAG with document retrieval (slower, more accurate)",
            "POST /simple_ask": "Direct question answering (faster, general knowledge)",
            "GET /health": "Health check",
            "GET /test_vectorstore": "Test document retrieval"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Test LLM
        test_response = llm.invoke("Say 'OK' if working.")
        llm_ok = "OK" in test_response.content
        
        # Test vectorstore
        test_docs = vectorstore.similarity_search("test", k=1)
        vectorstore_ok = len(test_docs) > 0
        
        return {
            "status": "healthy" if llm_ok and vectorstore_ok else "degraded",
            "llm": "working" if llm_ok else "error",
            "vectorstore": "working" if vectorstore_ok else "error",
            "timestamp": time.time()
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": time.time()
        }

@app.get("/test_vectorstore")
async def test_vectorstore():
    """Test document retrieval functionality"""
    try:
        start_time = time.time()
        test_docs = vectorstore.similarity_search("python programming", k=2)
        retrieval_time = time.time() - start_time
        
        return {
            "status": "success",
            "documents_found": len(test_docs),
            "retrieval_time_seconds": round(retrieval_time, 2),
            "sample_documents": [
                {
                    "content_preview": doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content,
                    "length": len(doc.page_content)
                }
                for doc in test_docs
            ] if test_docs else []
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )