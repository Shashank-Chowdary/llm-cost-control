"""
app.py — Entry point for HuggingFace Spaces deployment
(Renamed from main.py — HF Spaces requires app.py as entry point)
Run with: uvicorn app:app --host 0.0.0.0 --port 7860
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from dotenv import load_dotenv

load_dotenv()

from routing      import router as routing_router
from compression  import router as compression_router
from caching      import router as caching_router
from conversation import router as conversation_router
from rag          import router as rag_router
from budget       import router as budget_router

app = FastAPI(title="Cost Control Strategies Demo")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routing_router,      prefix="/api/routing")
app.include_router(compression_router,  prefix="/api/compression")
app.include_router(caching_router,      prefix="/api/caching")
app.include_router(conversation_router, prefix="/api/conversation")
app.include_router(rag_router,          prefix="/api/rag")
app.include_router(budget_router,       prefix="/api/budget")

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def index():
    return FileResponse("static/index.html")