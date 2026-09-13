import os
from pathlib import Path
import yaml
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load .env file automatically
load_dotenv(Path(__file__).parent / ".env")

class PathsConfig(BaseModel):
    videos: Path
    workspace: Path

class DatabaseConfig(BaseModel):
    connection_string: str

class TranscriptionConfig(BaseModel):
    model_size: str = "base"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str | None = None

class DiarizationConfig(BaseModel):
    model: str = "pyannote/speaker-diarization-3.1"

class LLMConfig(BaseModel):
    provider: str = "openai"
    base_url: str = "http://localhost:1234/v1"
    api_key: str = "lm-studio"
    model: str = "local-model"

class QdrantConfig(BaseModel):
    url: str = "http://localhost:6333"
    collection_name: str = "vlog_transcripts"

class Config(BaseModel):
    paths: PathsConfig
    database: DatabaseConfig
    transcription: TranscriptionConfig = Field(default_factory=TranscriptionConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)

def load_config(config_path: str = "config.yaml") -> Config:
    path = Path(__file__).parent / config_path
    if not path.exists():
        raise FileNotFoundError(f"Config file not found at {path}")
    
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
        
    # Override paths from environment variables if present
    env_videos = os.environ.get("VLOG_VIDEOS")
    env_workspace = os.environ.get("VLOG_WORKSPACE")
    if env_videos:
        data["paths"]["videos"] = env_videos
    if env_workspace:
        data["paths"]["workspace"] = env_workspace
        db_path = Path(env_workspace) / "db" / "vlog_knowledge.db"
        data["database"]["connection_string"] = f"sqlite:///{db_path.as_posix()}"
    
    return Config(**data)

# Singleton config access
cfg = load_config()
