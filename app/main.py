import logging
from pathlib import Path

from fastapi import FastAPI

from app.api.health import router as health_router
from app.api.routes_chat import router as chat_router
from app.api.routes_forecast import router as forecast_router
from app.config import settings
from app.data.cleaning import clean_all_datasets
from app.data.generate_mock_data import generate_all_datasets
from app.rag.chat_pipeline import ERPChatOrchestrator
from app.rag.doc_builder import build_erp_documents
from app.rag.vector_store import build_index, get_embeddings, load_index, save_index


def configure_logging() -> None:
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _ensure_mock_data_exists(mock_dir: Path) -> bool:
    required = [
        mock_dir / "sales.csv",
        mock_dir / "inventory.csv",
        mock_dir / "employee_tasks.csv",
        mock_dir / "commissions.csv",
    ]
    return all(p.exists() for p in required)


def _initialize_runtime(app: FastAPI) -> None:
    logger = logging.getLogger(__name__)

    mock_dir = Path("data/mock")
    clean_dir = Path("data/clean")
    index_dir = Path(settings.faiss_index_dir)

    if not _ensure_mock_data_exists(mock_dir):
        logger.info("Mock CSV files missing. Generating Step 2 data into %s", mock_dir)
        generate_all_datasets(record_count=settings.data_records_per_category, output_dir=mock_dir)

    logger.info("Running Step 4 cleaning pipeline...")
    clean_all_datasets(input_dir=mock_dir, output_dir=clean_dir)

    logger.info("Building Step 6 document corpus...")
    docs = build_erp_documents(clean_dir)

    logger.info("Preparing embeddings (prefer local Ollama)...")
    embeddings = get_embeddings(prefer_ollama=True)

    faiss_file = index_dir / "index.faiss"
    pkl_file = index_dir / "index.pkl"
    if faiss_file.exists() and pkl_file.exists():
        logger.info("Loading existing Step 7 FAISS index from %s", index_dir)
        try:
            index = load_index(index_dir, embeddings)
        except Exception as exc:
            logger.warning(
                "Existing FAISS index is incompatible with current embeddings (%s). Rebuilding...",
                exc,
            )
            index = build_index(docs, embeddings)
            save_index(index, index_dir)
    else:
        logger.info("FAISS index missing. Building new index at %s", index_dir)
        index = build_index(docs, embeddings)
        save_index(index, index_dir)

    app.state.chat_orchestrator = ERPChatOrchestrator(vector_index=index, top_k=5)
    app.state.runtime_ready = True
    app.state.runtime_status = {
        "docs": len(docs),
        "index_vectors": int(index.index.ntotal),
        "embed_model": type(embeddings).__name__,
        "faiss_dir": str(index_dir),
    }


def create_app() -> FastAPI:
    configure_logging()

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description="AI assistant backend for manufacturing ERP use cases.",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    @app.on_event("startup")
    async def on_startup() -> None:
        logger = logging.getLogger(__name__)
        logger.info("Starting %s in %s mode", settings.app_name, settings.app_env)
        app.state.runtime_ready = False
        app.state.runtime_status = {}
        try:
            _initialize_runtime(app)
            logger.info("Runtime initialization complete")
        except Exception as exc:
            logger.exception("Runtime initialization failed: %s", exc)
            app.state.runtime_ready = False
            app.state.runtime_status = {"error": str(exc)}

    app.include_router(health_router)
    app.include_router(chat_router)
    app.include_router(forecast_router)
    return app


app = create_app()
