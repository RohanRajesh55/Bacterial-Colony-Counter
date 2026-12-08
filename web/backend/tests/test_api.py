from pathlib import Path
import sys

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import Base, get_db  # noqa: E402
import db_models  # noqa: E402, F401
import main  # noqa: E402


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "api_test.db"
    test_engine = create_engine(
        f"sqlite:///{db_path}", connect_args={"check_same_thread": False}
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setenv("FEEDBACK_DIR", str(tmp_path / "feedback_data"))
    monkeypatch.setenv("RETRAINING_DIR", str(tmp_path / "retraining"))
    monkeypatch.setattr(main, "init_db", lambda: Base.metadata.create_all(bind=test_engine))
    main.app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(main.app) as tc:
            yield tc
    finally:
        main.app.dependency_overrides.clear()
        test_engine.dispose()


def test_read_main(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "Bacterial Colony Counter API"


def test_health_check(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["models"]["classic"] == "loaded"


def test_history_empty(client: TestClient):
    response = client.get("/api/history/")
    assert response.status_code == 200
    assert response.json() == []
