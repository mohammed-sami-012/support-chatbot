import pytest

from app.rag.ingest import ingest


@pytest.fixture(scope="session", autouse=True)
def load_documents():
    """Make sure the sample documents are in the database before any test runs."""
    ingest()