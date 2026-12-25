"""API-based LLM models with Pydantic validation

Supports multiple providers:
- OpenAI (GPT-4, GPT-4o, etc.)
- OpenRouter (free tier: Gemma, DeepSeek, Mistral, LLaMA, etc.)
- Google Gemini (Gemini 2.0 Flash, etc.)

Usage:
    # OpenRouter (free models)
    model = APIModel("google/gemma-3-27b-it:free", provider="openrouter", api_key="...")
    
    # Gemini
    model = APIModel("gemini-2.0-flash", provider="gemini", api_key="...")
    
    # OpenAI
    model = APIModel("gpt-4o", provider="openai", api_key="...")
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import os
import time
import requests
from typing import Dict, List, Optional, Any
import logging

from .llm_interface import LLMInterface
from ..schemas.response_schemas import AnomalyDetectionResponse


class APIModel(LLMInterface):
    """Interface for API-based LLMs with Pydantic validation
    
    Supports: openai, openrouter, gemini
    """
    
    PROVIDER_CONFIGS = {
        'openai': {
            'base_url': 'https://api.openai.com/v1/chat/completions',
            'env_key': 'OPENAI_API_KEY',
            'headers': lambda api_key: {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}"
            },
            'supports_json_mode': True
        },
        'openrouter': {
            'base_url': 'https://openrouter.ai/api/v1/chat/completions',
            'env_key': 'OPENROUTER_API_KEY',
            'headers': lambda api_key: {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer": "https://github.com/anomaly-detection",
                "X-Title": "Time Series Anomaly Detection"
            },
            'supports_json_mode': False  # Not all OpenRouter models support JSON mode
        },
        'gemini': {
            'base_url': 'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',
            'env_key': 'GEMINI_API_KEY',
            'headers': lambda api_key: {
                "Content-Type": "application/json"
            },
            'supports_json_mode': True
        },
        'deepseek': {
            'base_url': 'https://api.deepseek.com/v1/chat/completions',
            'env_key': 'DEEPSEEK_API_KEY',
            'headers': lambda api_key: {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}"
            },
            'supports_json_mode': False  # DeepSeek uses OpenAI-compatible format
        }
    }
    
    # OPENROUTER FREE MODELS
    OPENROUTER_TEXT_MODELS = [
        "meta-llama/llama-3.1-405b-instruct:free",
    ]
    
    OPENROUTER_MULTIMODAL_MODELS = [
        "allenai/molmo-2-8b:free",
        "nvidia/nemotron-nano-12b-v2-vl:free",
        "mistralai/mistral-small-3.1-24b-instruct:free",
        "google/gemma-3-12b-it:free",
        "google/gemma-3-27b-it:free",
        "google/gemini-2.0-flash-exp:free",
        "qwen/qwen-2.5-vl-7b-instruct:free",
    ]
    
    OPENROUTER_MOE_REASONING_MODELS = [
        "xiaomi/mimo-v2-flash:free",
        "nvidia/nemotron-3-nano-30b-a3b:free",
        "arcee-ai/trinity-mini:free",
        "qwen/qwen3-next-80b-a3b-instruct:free",
        "nvidia/nemotron-nano-9b-v2:free",
        "openai/gpt-oss-120b:free",
        "openai/gpt-oss-20b:free",
        "z-ai/glm-4.5-air:free",
        "tngtech/deepseek-r1t2-chimera:free",
        "deepseek/deepseek-r1-0528:free",
        "tngtech/deepseek-r1t-chimera:free",
    ]
    
    # Combined list for backward compatibility
    OPENROUTER_FREE_MODELS = (
        OPENROUTER_TEXT_MODELS + 
        OPENROUTER_MULTIMODAL_MODELS + 
        OPENROUTER_MOE_REASONING_MODELS
    )
    
    # OLLAMA MODEL CATEGORIES
    OLLAMA_TEXT_MODELS = [
        "qwen3.8:latest",
        "gemma4:12b",
        "llama3.1:8b",
        "llama3:8b",
    ]

    OLLAMA_REASONING_MODELS = [
        "qwen3.8:latest",
        "gpt-oss:20b",
        "deepseek-r1:32b",
    ]

    OLLAMA_LIGHTWEIGHT_MODELS = [
        "gemma4:e2b",
        "gemma4:e4b",
        "llama3.2:3b",
    ]

    OLLAMA_MULTIMODAL_MODELS = [
        "qwen3.8:latest",
        "gemma4:12b",
        "qwen3-vl:8b",
    ]

    OLLAMA_LARGE_MODELS = [
        "qwen3.6:35b-a3b",
        "gemma4:26b",
        "gemma4:31b",
        "muse-glimmer-1.5:30b",
        "inkling-2-mini:26b-a5b",
        "nemotron-3-nano:30b",
        "glm-4.7-flash:latest",
        "mistral-small3.2:24b",
    ]

    # Backward-compatible name used by older experiment scripts.
    OLLAMA_MOE_REASONING_MODELS = OLLAMA_REASONING_MODELS
    
    OLLAMA_ALL_MODELS = list(dict.fromkeys(
        OLLAMA_TEXT_MODELS + 
        OLLAMA_MULTIMODAL_MODELS + 
        OLLAMA_REASONING_MODELS +
        OLLAMA_LIGHTWEIGHT_MODELS +
        OLLAMA_LARGE_MODELS
    ))
    
    # Download sizes in the Ollama registry, in GB
    OLLAMA_MODEL_SIZES_GB = {
        "qwen3.8:latest": 17.7, "gemma4:12b": 8.0, "llama3.1:8b": 4.9, "llama3:8b": 4.7,
        "gpt-oss:20b": 13.8, "deepseek-r1:32b": 19.9, "qwen3-vl:8b": 6.2,
        "gemma4:e2b": 4.6, "gemma4:e4b": 6.6, "llama3.2:3b": 2.0,
        "qwen3.6:35b-a3b": 22.6, "gemma4:26b": 18.7, "gemma4:31b": 20.4,
        "muse-glimmer-1.5:30b": 19.2, "inkling-2-mini:26b-a5b": 19.0,
        "nemotron-3-nano:30b": 24.3, "glm-4.7-flash:latest": 19.0, "mistral-small3.2:24b": 15.2,
    }

    # Shown in the menu; before a run, the runner checks what a model really does
    OLLAMA_NO_THINKING = {"llama3.1:8b", "llama3:8b", "llama3.2:3b", "mistral-small3.2:24b"}
    OLLAMA_ALWAYS_THINKING = {"gpt-oss:20b", "deepseek-r1:32b"}

    # GEMINI PREMIUM MODELS
    GEMINI_MODELS = [
        "gemini-3-flash-preview",  # Primary model for experiments
    ]
    
    @classmethod
    def list_models(cls, provider: str = None, model_type: str = None) -> Dict[str, List[str]]:
        """List available models by provider and optionally by type.
        
        Args:
            provider: 'openrouter', 'ollama', or 'gemini'. None for all.
            model_type: 'text', 'multimodal', or 'moe_reasoning'. None for all.
            
        Returns:
            Dictionary mapping provider to list of models
        """
        models = {}
        
        if provider is None or provider == 'openrouter':
            if model_type is None:
                models['openrouter'] = cls.OPENROUTER_FREE_MODELS
            elif model_type == 'text':
                models['openrouter'] = cls.OPENROUTER_TEXT_MODELS
            elif model_type == 'multimodal':
                models['openrouter'] = cls.OPENROUTER_MULTIMODAL_MODELS
            elif model_type == 'moe_reasoning':
                models['openrouter'] = cls.OPENROUTER_MOE_REASONING_MODELS
                
        if provider is None or provider == 'ollama':
            if model_type is None:
                models['ollama'] = cls.OLLAMA_ALL_MODELS
            elif model_type == 'text':
                models['ollama'] = cls.OLLAMA_TEXT_MODELS
            elif model_type == 'multimodal':
                models['ollama'] = cls.OLLAMA_MULTIMODAL_MODELS
            elif model_type in {'reasoning', 'moe_reasoning'}:
                models['ollama'] = cls.OLLAMA_REASONING_MODELS
            elif model_type == 'lightweight':
                models['ollama'] = cls.OLLAMA_LIGHTWEIGHT_MODELS
            elif model_type == 'large':
                models['ollama'] = cls.OLLAMA_LARGE_MODELS
                
        if provider is None or provider == 'gemini':
            models['gemini'] = cls.GEMINI_MODELS
            
        return models

    def __init__(self, model_name: str, provider: str = "openai", 
                 api_key: Optional[str] = None, logger: Optional[logging.Logger] = None):
        super().__init__(model_name, logger)
        self.provider = provider.lower()
        
        # Get API key from argument or environment
        if self.provider not in self.PROVIDER_CONFIGS:
            raise ValueError(f"Unsupported provider: {provider}. Supported: {list(self.PROVIDER_CONFIGS.keys())}")
        
        env_key = self.PROVIDER_CONFIGS[self.provider]['env_key']
        self.api_key = api_key or os.getenv(env_key)
        
        if not self.api_key:
            raise ValueError(f"API key not provided and {env_key} environment variable not set")
        
        self.config = self.PROVIDER_CONFIGS[self.provider]
        self.logger.info(f"Initialized {provider} API interface with model: {model_name}")
    
    def generate_response(self, prompt: str, max_tokens: int = 8192, 
                         temperature: float = 0.2, **kwargs) -> Dict[str, Any]:
        """Generate response from the API"""
        start_time = time.time()
        
        try:
            if self.provider == 'gemini':
                return self._generate_gemini(prompt, max_tokens, temperature, start_time)
            else:
                return self._generate_openai_compatible(prompt, max_tokens, temperature, start_time)
                
        except Exception as e:
            self.logger.error(f"API request failed: {str(e)}")
            return {
                'content': f"ERROR: {str(e)}",
                'prompt_tokens': 0,
                'completion_tokens': 0,
                'total_tokens': 0,
                'inference_time': time.time() - start_time,
                'success': False,
                'model_name': self.model_name,
                'model_type': 'api',
                'error_message': str(e)
            }
    
    def _generate_openai_compatible(self, prompt: str, max_tokens: int, 
                                    temperature: float, start_time: float) -> Dict[str, Any]:
        """Generate response using OpenAI-compatible API (OpenAI, OpenRouter, DeepSeek)"""
        headers = self.config['headers'](self.api_key)
        
        # Check if this is a reasoning model (deepseek-reasoner, R1, etc.)
        is_reasoning_model = ('reasoner' in self.model_name.lower() or 
                              'r1' in self.model_name.lower() or
                              '-r1' in self.model_name.lower())
        
        # Build request data based on model type
        # Reasoning models (deepseek-reasoner) do NOT support temperature, max_tokens, or response_format
        if is_reasoning_model and self.provider == 'deepseek':
            data = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}]
            }
        else:
            data = {
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature
            }
            
            # Add JSON mode for providers that support it
            if self.config.get('supports_json_mode', False):
                data["response_format"] = {"type": "json_object"}
        
        response = requests.post(
            self.config['base_url'],
            headers=headers,
            json=data,
            timeout=180  # Increased timeout for reasoning models
        )
        response.raise_for_status()
        result = response.json()
        
        message = result['choices'][0]['message']
        content = message.get('content', '')
        
        # For reasoning models, log reasoning_content if present
        if is_reasoning_model and 'reasoning_content' in message:
            self.logger.debug(f"Reasoning content length: {len(message['reasoning_content'])} chars")
        
        usage = result.get('usage', {})
        
        return {
            'content': content,
            'prompt_tokens': usage.get('prompt_tokens', 0),
            'completion_tokens': usage.get('completion_tokens', 0),
            'total_tokens': usage.get('total_tokens', 0),
            'inference_time': time.time() - start_time,
            'success': True,
            'model_name': self.model_name,
            'model_type': 'api',
            'provider': self.provider
        }
    
    def _generate_gemini(self, prompt: str, max_tokens: int, 
                        temperature: float, start_time: float) -> Dict[str, Any]:
        """Generate response using Google Gemini API"""
        # Build URL with model name and API key
        url = self.config['base_url'].format(model=self.model_name)
        url = f"{url}?key={self.api_key}"
        
        headers = self.config['headers'](self.api_key)
        
        data = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json"
            }
        }
        
        response = requests.post(
            url,
            headers=headers,
            json=data,
            timeout=120
        )
        response.raise_for_status()
        result = response.json()
        
        # Extract content from Gemini response
        content = result['candidates'][0]['content']['parts'][0]['text']
        usage = result.get('usageMetadata', {})
        
        return {
            'content': content,
            'prompt_tokens': usage.get('promptTokenCount', 0),
            'completion_tokens': usage.get('candidatesTokenCount', 0),
            'total_tokens': usage.get('totalTokenCount', 0),
            'inference_time': time.time() - start_time,
            'success': True,
            'model_name': self.model_name,
            'model_type': 'api',
            'provider': 'gemini'
        }
    
    @classmethod
    def list_free_models(cls) -> Dict[str, List[str]]:
        """List available free models by provider"""
        return {
            'openrouter': cls.OPENROUTER_FREE_MODELS,
            'gemini': cls.GEMINI_MODELS
        }
    
    def parse_response(self, response_content: str, building_id: int, 
                      expected_length: int) -> Dict[int, List[int]]:
        """Use Pydantic-based parsing"""
        return self.parse_response_with_pydantic(response_content, building_id, expected_length)

    # Expose parsing helper from base class for static checkers/callers
    def parse_response_robust(self, response_content: str, building_id: int, expected_length: int, attempt: int = 0, previous_errors: Optional[List[str]] = None):
        return super().parse_response_robust(response_content=response_content, building_id=building_id, expected_length=expected_length, attempt=attempt, previous_errors=previous_errors)

    # Expose wrapped helpers from base class for static type checkers
    def generate_response_with_retry(self, prompt: str, expected_length: int, 
                                     base_temperature: float = 0.2, 
                                     max_retries: int = 5, 
                                     retry_delay: float = 1.0) -> Dict[str, Any]:
        return super().generate_response_with_retry(prompt=prompt, expected_length=expected_length, base_temperature=base_temperature, max_retries=max_retries, retry_delay=retry_delay)

    def generate_response_with_error_feedback(self, prompt: str, expected_length: int, 
                                             base_temperature: float = 0.2, 
                                             error_feedback: Optional[str] = None, 
                                             max_tokens_override: Optional[int] = None) -> Dict[str, Any]:
        return super().generate_response_with_error_feedback(prompt=prompt, expected_length=expected_length, base_temperature=base_temperature, error_feedback=error_feedback, max_tokens_override=max_tokens_override)
