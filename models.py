from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

class ChatMessage(BaseModel):
    message: str
    model: str = "phi" 
    temperature: float = 0.7
    max_tokens: int = 512  

class ChatResponse(BaseModel):
    response: str
    model: str
    total_duration: Optional[int] = None
    tokens_per_second: Optional[float] = None
    model_size_gb: Optional[float] = None

class ModelInfo(BaseModel):
    name: str
    size: Optional[float] = None 
    modified_at: Optional[str] = None
    description: Optional[str] = None

class ModelsList(BaseModel):
    models: List[ModelInfo]

class HealthStatus(BaseModel):
    status: str
    ollama_available: bool
    backend: str = "running"
    timestamp: str = datetime.now().isoformat()
    recommended_model: str = "phi" 