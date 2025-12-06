from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
from typing import List
import os
import asyncio
import logging

from config import PORT, HOST, DEBUG, CORS_ALLOWED_ORIGINS, RECOMMENDED_MODELS
from models import ChatMessage, ChatResponse, ModelsList, HealthStatus
from ollama_client import ollama_client


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Ollama Chat API (phi)",
    description=f"API для взаимодействия с Ollama AI моделями. Текущая модель: {ollama_client.default_model}",
    version="1.1.0",
    debug=DEBUG
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOWED_ORIGINS if CORS_ALLOWED_ORIGINS else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", include_in_schema=False)
async def root():
    """Корневой маршрут"""
    return {
        "message": "Ollama Chat API для phi",
        "version": "1.1.0",
        "current_model": ollama_client.default_model,
        "optimized_for": "2.7GB VRAM (быстрая и легкая модель)",
        "max_tokens": ollama_client.max_tokens,
        "context_size": 4096,
        "endpoints": {
            "GET /api/health": "Проверка состояния сервера",
            "GET /api/models": "Получить список доступных моделей",
            "POST /api/chat": "Отправить сообщение и получить ответ",
            "GET /api/models/recommended": "Рекомендованные модели для 4GB VRAM",
            "GET /api/config": "Текущая конфигурация сервера"
        }
    }

@app.get("/api/config")
async def get_config():
    """Получить текущую конфигурацию сервера"""
    from config import (
        PORT, HOST, OLLAMA_BASE_URL, DEFAULT_MODEL, 
        MAX_TOKENS, TEMPERATURE, CONTEXT_SIZE
    )
    
    return {
        "server": {
            "host": HOST,
            "port": PORT,
            "debug": DEBUG
        },
        "ollama": {
            "base_url": OLLAMA_BASE_URL,
            "default_model": DEFAULT_MODEL,
            "model_size_gb": 2.7
        },
        "optimization": {
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "context_size": CONTEXT_SIZE,
            "note": "Оптимизировано для быстрой работы на 4GB VRAM"
        }
    }

@app.get("/api/health", response_model=HealthStatus)
async def health_check():
    """Проверка состояния сервера и подключения к Ollama"""
    try:
        try:
            ollama_available = await asyncio.wait_for(
                asyncio.to_thread(ollama_client.check_connection),
                timeout=15.0
            )
        except asyncio.TimeoutError:
            ollama_available = False
            logger.warning("Таймаут проверки подключения к Ollama")

        model_available = False
        if ollama_available:
            try:
                models = await asyncio.wait_for(
                    asyncio.to_thread(ollama_client.get_available_models),
                    timeout=10.0
                )
                if models and "models" in models:
                    model_available = any(
                        model["name"] == ollama_client.default_model 
                        for model in models["models"]
                    )
                    if not model_available:
                        logger.warning(f"Модель {ollama_client.default_model} не найдена. Доступные модели: {[m['name'] for m in models['models']]}")
            except asyncio.TimeoutError:
                logger.warning("Таймаут получения списка моделей")
                model_available = False
        
        if ollama_available and model_available:
            status = "healthy"
        elif ollama_available and not model_available:
            status = "degraded"
        else:
            status = "error"
        
        return HealthStatus(
            status=status,
            ollama_available=ollama_available,
            backend="running"
        )
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return HealthStatus(
            status="error",
            ollama_available=False,
            backend="running"
        )

@app.get("/api/models", response_model=ModelsList)
async def get_models():
    """Получить список моделей, доступных в Ollama"""
    try:
        models_data = ollama_client.get_available_models()
        if models_data and "models" in models_data:
            return ModelsList(models=models_data["models"])
        else:
            from models import ModelInfo
            models = [
                ModelInfo(
                    name=model["name"], 
                    size=model["size"],
                    modified_at=None
                ) 
                for model in RECOMMENDED_MODELS
            ]
            return ModelsList(models=models)
    except Exception as e:
        logger.error(f"Ошибка при получении списка моделей: {e}")
        raise HTTPException(
            status_code=500, 
            detail=f"Ошибка при получении списка моделей: {str(e)}"
        )

@app.get("/api/models/recommended")
async def get_recommended_models():
    """Получить список рекомендованных моделей для 4GB VRAM"""
    return RECOMMENDED_MODELS

@app.post("/api/chat", response_model=ChatResponse)
async def chat(chat_message: ChatMessage):
    """Отправить сообщение и получить ответ от AI"""

    if not ollama_client.check_connection():
        raise HTTPException(
            status_code=503,
            detail="Сервер Ollama недоступен. Убедитесь, что он запущен (команда: ollama serve)"
        )

    if len(chat_message.message.strip()) == 0:
        raise HTTPException(status_code=400, detail="Сообщение не может быть пустым")
    
    
    if len(chat_message.message) > 2000:  
        raise HTTPException(
            status_code=400, 
            detail="Сообщение слишком длинное (максимум 2000 символов)"
        )
 
    model = chat_message.model or ollama_client.default_model

    logger.info(f"Запрос к модели {model}: {chat_message.message[:100]}...")

    result = ollama_client.generate_response(
        prompt=chat_message.message,
        model=model,
        temperature=chat_message.temperature,
        max_tokens=chat_message.max_tokens
    )
    
    if result is None:
        raise HTTPException(
            status_code=500, 
            detail="Не удалось получить ответ от AI. Попробуйте:\n1. Проверить, что модель phi скачана (ollama pull phi)\n2. Убедиться, что Ollama запущен\n3. Перезапустить сервер"
        )

    response_text = result.get("response", "").strip()
    if not response_text:
        response_text = "Не удалось сгенерировать ответ. Попробуйте переформулировать вопрос."

    total_duration = result.get("total_duration", 0)
    eval_count = result.get("eval_count", 1)
    tokens_per_second = (eval_count / (total_duration / 1000)) if total_duration > 0 else 0
    
    logger.info(f"Ответ сгенерирован за {total_duration}ms, скорость: {tokens_per_second:.1f} токенов/сек")
    
    return ChatResponse(
        response=response_text,
        model=result.get("model", model),
        total_duration=total_duration,
        tokens_per_second=round(tokens_per_second, 2) if tokens_per_second else None
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Необработанная ошибка: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Внутренняя ошибка сервера: {str(exc)}"}
    )

if __name__ == "__main__":
    print("=" * 60)
    print("Запуск Ollama Chat API сервера (phi модель)")
    print(f"Сервер будет доступен по адресу: http://{HOST}:{PORT}")
    print("=" * 60)
    print(f"Текущая модель: {ollama_client.default_model}")
    print(f"Размер модели: 2.7GB")
    print(f"Максимальное количество токенов: {ollama_client.max_tokens}")
    print(f"Размер контекста: {ollama_client.context_size}")
    print(f"Температура: {ollama_client.temperature}")
    print("=" * 60)

    print("Проверка подключения к Ollama...")
    if ollama_client.check_connection():
        print("✓ Подключение к Ollama установлено")

        models = ollama_client.get_available_models()
        if models and "models" in models:
            print(f"✓ Доступно моделей: {len(models['models'])}")
            for model in models["models"]:
                if model['name'] == ollama_client.default_model:
                    print(f"  → {model['name']} (используется по умолчанию)")
                else:
                    print(f"  - {model['name']}")
            
            
            if not any(model['name'] == ollama_client.default_model for model in models["models"]):
                print(f"\n⚠ Модель {ollama_client.default_model} не найдена!")
                print(f"Для загрузки выполните: ollama pull {ollama_client.default_model}")
        else:
            print(f"⚠ Модели не обнаружены. Для загрузки выполните: ollama pull {ollama_client.default_model}")
    else:
        print("✗ Не удалось подключиться к Ollama. Убедитесь, что сервер запущен (ollama serve).")
        print("  Команда для запуска Ollama: ollama serve")
    
    print("=" * 60)

    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        reload=False
    )