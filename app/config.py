from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"
    embedding_dim: int = 1536
    chunk_token_size: int = 1200
    chunk_overlap: int = 100

    base_dir: Path = Path(__file__).resolve().parent.parent
    data_raw_dir: Path = base_dir / "data" / "raw"
    data_processed_dir: Path = base_dir / "data" / "processed"
    data_index_dir: Path = base_dir / "data" / "index"
    results_dir: Path = base_dir / "results"

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
