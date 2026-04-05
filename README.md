# ERP AI Assistant

AI-powered local ERP copilot for retrieval, forecasting, and operational decision support.

## 1. Project Title 
Local-first AI assistant for manufacturing ERP use cases.

## 2. Key Features
- Retrieval-grounded chat with citations.
- One-turn clarification support using `conversation_id`.
- Anti-hallucination insufficient-data guardrails.
- 7-day demand forecasting per product.
- Reorder alert logic based on projected demand vs stock.
- Data quality pipeline (nulls, duplicates, canonical naming).
- FastAPI endpoints with Swagger UI.
- Local-first setup with Ollama and FAISS caching.

## 3. Architecture Overview
At startup, the app ensures mock ERP datasets exist, runs cleaning, builds retrieval documents, selects embeddings, and loads/builds a FAISS index. Chat requests pass through an orchestrator that detects ambiguity, routes analytical questions to a structured pandas Query Engine, and for qualitative questions performs vector retrieval and generates grounded responses with citations. Forecast requests run a deterministic 7-day demand pipeline using cleaned historical data.

High-level flow:
1. Data generation and cleaning.
2. Document creation with metadata.
3. Embedding and FAISS indexing.
4. API layer for health, chat, and forecast.
5. Chat orchestration: ambiguity check → Query Engine (pandas) → FAISS retrieval → LLM grounded answer.

## 4. Tech Stack
- Language: Python 3.11+
- API: FastAPI, Uvicorn
- Validation and settings: Pydantic, pydantic-settings
- Data processing: pandas, numpy
- RAG framework and integrations: LangChain, langchain-community, langchain-ollama, langchain-huggingface
- Vector store: FAISS (faiss-cpu)
- Local models: Ollama (`gemma:2b` for chat, `nomic-embed-text` for embeddings)
- Testing: pytest + smoke scripts

## 5. Datasets (with Description)
The project uses four ERP-style CSV datasets:
- Sales (`data/mock/sales.csv`): Product sales transactions with date, quantity, and revenue.
- Inventory (`data/mock/inventory.csv`): Product stock snapshots with reorder thresholds and update timestamps.
- Employee Tasks (`data/mock/employee_tasks.csv`): Assigned work items with status and deadlines.
- Commissions (`data/mock/commissions.csv`): Employee sales-linked commission records by period.

Cleaned versions are produced in `data/clean/` with provenance flags like `had_missing`, `is_duplicate`, and `renamed_from`.

## 6. Project Structure
```text
internship_assignment/
|-- INTERNSHIP_ASSIGNMENT_PLAN.md
|-- README.md
|-- readme1.md
|-- requirements.txt
|-- .env.example
|-- app/
|   |-- __init__.py
|   |-- config.py
|   |-- main.py
|   |-- api/
|   |   |-- __init__.py
|   |   |-- health.py
|   |   |-- routes_chat.py
|   |   |-- routes_forecast.py
|   |   |-- smoke_step9.py
|   |-- data/
|   |   |-- __init__.py
|   |   |-- api_layer.py
|   |   |-- cleaning.py
|   |   |-- generate_mock_data.py
|   |   |-- smoke_step3.py
|   |   |-- smoke_step4.py
|   |-- forecast/
|   |   |-- __init__.py
|   |   |-- demand_forecast.py
|   |   |-- smoke_step5.py
|   |-- rag/
|   |   |-- __init__.py
|   |   |-- chat_pipeline.py
|   |   |-- doc_builder.py
|   |   |-- query_engine.py
|   |   |-- vector_store.py
|   |   |-- smoke_step6.py
|   |   |-- smoke_step7.py
|   |   |-- smoke_step8.py
|-- data/
|   |-- mock/
|   |-- clean/
|-- documentation/
|   |-- ARCHITECTURE_AND_TRADEOFFS.md
|   |-- STEP_BY_STEP_RESULTS.md
```

## 7. Prerequisites
- Windows PowerShell
- Python 3.11+
- Ollama installed locally
- Git (optional)

## 8. Installation and Setup (Windows)
1. Install Ollama from https://ollama.com/download/windows
2. Start Ollama server:
```powershell
ollama serve
```
3. Pull required models:
```powershell
ollama pull gemma:2b
ollama pull nomic-embed-text
```
4. Verify Ollama:
```powershell
ollama list
Invoke-RestMethod -Uri http://localhost:11434/api/tags -Method Get
```
5. Create virtual environment:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
6. Install dependencies:
```powershell
pip install -r requirements.txt
```
7. Create environment file:
```powershell
Copy-Item .env.example .env
```

## 9. Running the Application
Start API server:
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open docs:
- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

Quick health check:
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health -Method Get
```

## 10. API Usage
### `/health` (GET)
Purpose: Check runtime readiness and startup status.

Example:
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health -Method Get
```

### `/chat` (POST)
Purpose: Retrieval-grounded ERP Q&A with citations and confidence.

Example request:
```powershell
$body = @{
  query = "What is the current stock level of Servo Motor?"
} | ConvertTo-Json

Invoke-RestMethod -Uri http://127.0.0.1:8000/chat -Method Post -ContentType "application/json" -Body $body
```

Clarification follow-up example:
```powershell
$body = @{
  query = "Inventory for Servo Motor this month"
  conversation_id = "98706e03-567e-4612-998f-0aa99edca1b4"
} | ConvertTo-Json

Invoke-RestMethod -Uri http://127.0.0.1:8000/chat -Method Post -ContentType "application/json" -Body $body
```

### `/forecast` (GET, POST)
Purpose: Generate 7-day demand forecasts for all products or a specific product.

GET all products:
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/forecast -Method Get
```

GET single product:
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/forecast?product=Servo Motor" -Method Get
```

POST single product:
```powershell
$body = @{
  product = "Servo Motor"
} | ConvertTo-Json

Invoke-RestMethod -Uri http://127.0.0.1:8000/forecast -Method Post -ContentType "application/json" -Body $body
```

## 11. Example Queries (Realistic ERP Queries)
- What employee is responsible for the most tasks?
- What is the current stock situation for Servo Motor?
- What is the stock level for Cooling Fan?
- Which product has the lowest stock level right now?
- Give me a sales breakdown by product.
- What is the total revenue from all sales from last month
- Compare Hydraulic Pump vs Pressure Sensor sales.


## 12. Testing (Smoke Tests)
Smoke tests validate end-to-end milestone behaviors.

Run:
```powershell
python app/data/smoke_step3.py
python app/data/smoke_step4.py
python app/forecast/smoke_step5.py
python app/rag/smoke_step6.py
python app/rag/smoke_step7.py
python app/rag/smoke_step8.py
python app/api/smoke_step9.py
```

What they cover:
- Step 3: Data access filtering and metadata.
- Step 4: Cleaning outputs and quality report.
- Step 5: Forecast generation and confidence.
- Step 6: Document corpus building.
- Step 7: Embedding and FAISS index search.
- Step 8: Chat clarification, grounding, insufficient-data handling.
- Step 9: API integration and response contract.

## 13. Limitations (Realistic Constraints)
- Local LLM quality and latency depend on available CPU/GPU and model size.
- Synthetic datasets represent realistic patterns but are not production ERP truth.
- Current clarification logic may still ask follow-ups for ambiguous prompts.
- Vector index cache can become stale if source data changes without rebuild.
- Basic auth/security and multi-user governance are not implemented.
