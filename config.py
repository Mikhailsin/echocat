import os
from dotenv import load_dotenv

load_dotenv()

PORT = int(os.getenv("PORT", 8000))
HOST = os.getenv("HOST", "0.0.0.0")
DEBUG = os.getenv("DEBUG", "false").lower() == "true"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "phi")

MAX_TOKENS = int(os.getenv("MAX_TOKENS", 512)) 
CONTEXT_SIZE = int(os.getenv("CONTEXT_SIZE", 4096))
TEMPERATURE = float(os.getenv("TEMPERATURE", 0.7))

HEALTH_CHECK_TIMEOUT = int(os.getenv("HEALTH_CHECK_TIMEOUT", 15))
GENERATE_TIMEOUT = int(os.getenv("GENERATE_TIMEOUT", 90))
CONNECTION_TIMEOUT = int(os.getenv("CONNECTION_TIMEOUT", 20))

CORS_ALLOWED_ORIGINS = os.getenv("CORS_ALLOWED_ORIGINS", "").split(",")

RECOMMENDED_MODELS = [
    {
        "name": "phi", 
        "size": 2.7, 
        "description": "Быстрая и качественная модель от Microsoft, идеально для 4GB VRAM",
        "recommended": True,
        "default": True 
    },
    {
        "name": "tinyllama", 
        "size": 1.1, 
        "description": "Самая легкая модель, работает даже на слабых ПК",
        "recommended": True
    },
    {
        "name": "llama2-7b-optimized", 
        "size": 4.0, 
        "description": "Более мощная модель для сложных задач (требует 4GB VRAM)",
        "recommended": False
    },
    {
        "name": "mistral", 
        "size": 4.1, 
        "description": "Качественная модель, но требует 4GB VRAM",
        "recommended": False
    },
    {
        "name": "codellama", 
        "size": 3.8, 
        "description": "Специализированная модель для программирования",
        "recommended": False
    }
]