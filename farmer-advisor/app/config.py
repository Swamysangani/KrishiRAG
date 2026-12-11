from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


# Base paths
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"

# Discover .env location (supports root workspace E:\KrishiRAG or farmer-advisor/)
def find_env_file() -> str:
    candidates = [
        PROJECT_ROOT / ".env",
        PROJECT_ROOT.parent / ".env",
        Path.cwd() / ".env",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return str(PROJECT_ROOT / ".env")


class EnvSettings(BaseSettings):
    """Environment configuration loaded from .env file."""
    model_config = SettingsConfigDict(
        env_file=find_env_file(),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    GROQ_API_KEY: Optional[str] = Field(default=None, description="Groq API key")
    OPENROUTER_API_KEY: Optional[str] = Field(default=None, description="OpenRouter API key")
    DATA_GOV_IN_API_KEY: Optional[str] = Field(default=None, description="data.gov.in Agmarknet API key")
    TELEGRAM_BOT_TOKEN: Optional[str] = Field(default=None, description="Telegram Bot token")
    
    DEFAULT_REGION: str = Field(default="Punjab", description="Default agricultural region")
    DEFAULT_LANGUAGE: str = Field(default="pa", description="Default farmer language (pa/hi/en)")
    LOG_LEVEL: str = Field(default="INFO", description="Logging level")
    APP_HOST: str = Field(default="0.0.0.0")
    APP_PORT: int = Field(default=8000)

    LANGCHAIN_TRACING_V2: bool = Field(default=False)
    LANGCHAIN_API_KEY: Optional[str] = Field(default=None)
    LANGCHAIN_PROJECT: str = Field(default="krishi-rag")


def load_yaml(file_path: Path) -> Dict[str, Any]:
    """Helper to safely load a YAML file."""
    if not file_path.exists():
        # Fallback to root config if running from different working directory
        alt_path = Path.cwd() / "config" / file_path.name
        if alt_path.exists():
            file_path = alt_path
        else:
            raise FileNotFoundError(f"Configuration file not found: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings:
    """Consolidated application settings: environment + YAML configurations."""
    def __init__(self):
        self.env = EnvSettings()
        self.models_config = load_yaml(CONFIG_DIR / "models.yaml")
        self.trusted_domains_config = load_yaml(CONFIG_DIR / "trusted_domains.yaml")
        
        # Paths
        self.project_root = PROJECT_ROOT
        self.data_dir = DATA_DIR
        self.raw_data_dir = DATA_DIR / "raw"
        self.processed_data_dir = DATA_DIR / "processed"
        self.chroma_dir = self.processed_data_dir / "chroma"
        self.profiles_db_path = DATA_DIR / "farmer_profiles.db"
        self.prompts_dir = CONFIG_DIR / "prompts"
        
        # Ensure directories exist
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.prompts_dir.mkdir(parents=True, exist_ok=True)

    @property
    def primary_provider(self) -> str:
        return self.models_config.get("llm", {}).get("primary_provider", "groq")

    @property
    def fallback_provider(self) -> str:
        return self.models_config.get("llm", {}).get("fallback_provider", "openrouter")

    @property
    def groq_models(self) -> Dict[str, Any]:
        return self.models_config.get("llm", {}).get("groq", {})

    @property
    def openrouter_models(self) -> Dict[str, Any]:
        return self.models_config.get("llm", {}).get("openrouter", {})

    @property
    def embeddings_config(self) -> Dict[str, Any]:
        return self.models_config.get("embeddings", {})

    @property
    def resilience_config(self) -> Dict[str, Any]:
        return self.models_config.get("resilience", {})

    @property
    def trusted_domains(self) -> List[str]:
        return self.trusted_domains_config.get("trusted_domains", [])


# Singleton settings instance
settings = Settings()
