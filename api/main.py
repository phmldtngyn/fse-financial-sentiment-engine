"""FastAPI entry point for FSE Financial Sentiment Engine."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import correlation, forecast, multimodel, rag, sentiment
from api.schemas import HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="FSE Engine API", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(sentiment.router, prefix="/api/v1")
app.include_router(rag.router, prefix="/api/v1")
app.include_router(correlation.router, prefix="/api/v1")
app.include_router(forecast.router, prefix="/api/v1")
app.include_router(multimodel.router)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        models_loaded={
            "sentiment": True,
            "rag": True,
            "correlation": True,
            "forecast": True,
            "multimodel_moe": True,
        },
    )
