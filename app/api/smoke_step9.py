"""
Smoke test — Step 9 API integration.

Validates:
1. /health returns healthy + runtime status.
2. /forecast GET returns generated_at and products.
3. /chat POST returns either clarification or grounded answer structure.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi.testclient import TestClient

from app.main import create_app


def main() -> None:
    app = create_app()

    with TestClient(app) as client:
        h = client.get("/health")
        print("/health:", h.status_code)
        print(h.json())
        assert h.status_code == 200
        assert h.json().get("status") == "healthy"

        f = client.get("/forecast")
        print("/forecast:", f.status_code)
        data = f.json()
        assert f.status_code == 200
        assert "generated_at" in data
        assert "products" in data
        print("products count:", len(data["products"]))

        q = {"query": "What is the current stock level of Servo Motor?"}
        c = client.post("/chat", json=q)
        print("/chat:", c.status_code)
        cdata = c.json()
        print(cdata)
        assert c.status_code == 200
        assert "conversation_id" in cdata
        assert "answer" in cdata
        assert "confidence" in cdata
        assert "citations" in cdata

    print("Step 9 API smoke test passed.")


if __name__ == "__main__":
    main()
