"""FastAPI app."""

from fastapi import FastAPI

app = FastAPI(title="video-search")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
