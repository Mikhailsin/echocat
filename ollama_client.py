import requests
import json
import logging
from typing import Dict, Any, Optional
from requests.exceptions import RequestException
from config import OLLAMA_BASE_URL, DEFAULT_MODEL, MAX_TOKENS, TEMPERATURE, CONTEXT_SIZE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OllamaClient:
    def __init__(self, base_url: str = OLLAMA_BASE_URL):
        self.base_url = base_url
        self.session = requests.Session()
        self.session.timeout = 60
        self.default_model = DEFAULT_MODEL
        self.max_tokens = MAX_TOKENS
        self.temperature = TEMPERATURE
        self.context_size = CONTEXT_SIZE

    def check_connection(self) -> bool:
        """Проверяет подключение к серверу Ollama"""
        try:
            response = self.session.get(f"{self.base_url}/api/tags", timeout=20)
            return response.status_code == 200
        except RequestException as e:
            logger.error(f"Connection error to Ollama: {e}")
            return False

    def get_available_models(self) -> Optional[Dict[str, Any]]:
        """Получает список доступных моделей"""
        try:
            response = self.session.get(f"{self.base_url}/api/tags", timeout=20)
            if response.status_code == 200:
                return response.json()
            else:
                logger.error(f"Failed to get models: {response.status_code}")
                return None
        except RequestException as e:
            logger.error(f"Error getting models: {e}")
            return None

    def generate_response(
        self, 
        prompt: str, 
        model: str = None,
        temperature: float = None,
        max_tokens: int = None
    ) -> Optional[Dict[str, Any]]:
        """Генерирует ответ через Ollama с оптимизациями для phi"""

        model = model or self.default_model
        temperature = temperature or self.temperature
        max_tokens = max_tokens or self.max_tokens

     
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "top_p": 0.95, 
                "top_k": 40,
                "repeat_penalty": 1.1,
                "num_ctx": self.context_size,
                "num_gpu": 1,
            },
            "system": "Ты - ИИ ассистент TIMOLS. Твоя задача - отвечать на русском языке. Даже если пользователь пишет на другом языке, ты должен перевести его запрос и ответить на русском. Отвечай кратко и по делу. Не упоминай, что ты перевел запрос, просто ответь на русском."
        }
        
        try:
            logger.info(f"Генерация ответа с моделью: {model}, max_tokens: {max_tokens}")
            
            response = self.session.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=90
            )
            
            if response.status_code == 200:
                result = response.json()
                logger.info(f"Успешно сгенерирован ответ за {result.get('total_duration', 0)}ms")
                return result
            elif response.status_code == 404:
                logger.error(f"Модель {model} не найдена. Доступные модели: {self.get_available_models()}")
                return None
            else:
                logger.error(f"Ollama API error: {response.status_code} - {response.text}")
                return None
                
        except RequestException as e:
            logger.error(f"Request error: {e}")
            return None
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error: {e}")
            return None

ollama_client = OllamaClient()