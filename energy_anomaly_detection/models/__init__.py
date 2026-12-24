"""
LLM Models Module
=================

Provides interfaces for various LLM providers used in anomaly detection.

Supported Providers:
    - Ollama: Local LLM inference (llama, mistral, gemma, qwen, phi)
    - OpenRouter: Cloud API (free tier models)
    - Gemini: Google's Gemini API
    - DeepSeek: DeepSeek API

Components:
    - LLMInterface: Abstract base class with retry logic and parsing
    - OllamaModel: Local Ollama interface
    - APIModel: OpenRouter/Gemini/OpenAI interface
    - DeepSeekModel: DeepSeek API interface

Usage:
    from energy_anomaly_detection.models.ollama_models import OllamaModel
    from energy_anomaly_detection.models.api_models import APIModel
    
    model = OllamaModel("llama3:8b")
    response = model.generate_response(prompt)
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


from .llm_interface import LLMInterface
from .ollama_models import OllamaModel
from .api_models import APIModel
from .deepseek_models import DeepSeekModel

__all__ = [
    'LLMInterface',
    'OllamaModel',
    'APIModel',
    'DeepSeekModel'
]
