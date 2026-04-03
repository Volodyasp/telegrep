import uvicorn
from fastapi import FastAPI

from src.lifespan import lifespan
from src.retrieval.routes import router
from src.mcp.tools import mcp as mcp_server

app = FastAPI(title="TelegramGroupParser", lifespan=lifespan)
app.include_router(router)
app.mount("/mcp/sse", mcp_server.sse_app())
app.mount("/mcp", mcp_server.streamable_http_app())

if __name__ == "__main__":
    uvicorn.run("src.main:app", host="0.0.0.0", port=8000, reload=False)
