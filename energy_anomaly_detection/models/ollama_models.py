"""Ollama-based LLM models with Pydantic validation"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import os
import time
import requests
from typing import Dict, List, Optional, Any
import logging

from .llm_interface import LLMInterface
from ..schemas.response_schemas import AnomalyDetectionResponse


def get_ollama_base_url() -> str:
    """Get Ollama API URL from OLLAMA_HOST env var or default to localhost:11434"""
    ollama_host = os.environ.get('OLLAMA_HOST', 'localhost:11434')
    # Handle different formats: "localhost:11434", "0.0.0.0:11434", "http://localhost:11434"
    if ollama_host.startswith('http://') or ollama_host.startswith('https://'):
        base = ollama_host.rstrip('/')
    else:
        base = f"http://{ollama_host}"
    return f"{base}/api/generate"


def model_is_available(model_name: str, available_models: List[str]) -> bool:
    """Match exact Ollama model names, defaulting an omitted tag to ``latest``."""
    requested = model_name.strip().lower()
    available = {name.strip().lower() for name in available_models}
    if requested in available:
        return True
    if ":" not in requested:
        return f"{requested}:latest" in available
    return False


def get_thinking_modes(model_name: str) -> List[str]:
    """Return the thinking modes a model really supports, in run order.

    Some models advertise thinking but keep reasoning when it is disabled, so the
    ``off`` mode is confirmed with a short request instead of trusted.
    """
    generate_url = get_ollama_base_url()
    show_url = generate_url[: -len("/generate")] + "/show"
    response = requests.post(show_url, json={"model": model_name}, timeout=30)
    response.raise_for_status()
    if "thinking" not in response.json().get("capabilities", []):
        return ["off"]

    response = requests.post(
        generate_url,
        json={
            "model": model_name,
            "prompt": "Reply with OK.",
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "num_predict": 64},
        },
        timeout=600,
    )
    response.raise_for_status()
    result = response.json()
    still_thinks = bool(result.get("thinking")) or "<think>" in result.get("response", "").lower()
    return ["on"] if still_thinks else ["off", "on"]


THINKING_LIMIT = 32768


def answer_limit(expected_length: int, thinks: bool) -> int:
    """Return the most tokens one answer may have.

    A model can get stuck repeating itself and, without a limit, never ends its answer. Normal answers
    for 6 hours used up to about 1,000 tokens, so this limit leaves room for a long comment on every hour.
    """
    return THINKING_LIMIT if thinks else 4096 + 40 * expected_length


class OllamaModel(LLMInterface):
    """Interface for Ollama local LLMs with Pydantic validation"""
    
    def __init__(self, model_name: str = "llama3", 
                 base_url: Optional[str] = None,
                 logger: Optional[logging.Logger] = None,
                 thinking: str = "default",
                 seed: Optional[int] = None):
        super().__init__(model_name, logger)
        if thinking not in ("default", "on", "off"):
            raise ValueError(f"Unsupported thinking mode: {thinking!r}")
        self.thinking = thinking
        self.seed = seed
        if thinking == "on":
            # Thinking shares the output budget, so use the reasoning-model limit.
            self.is_reasoning_model = True
        # Use provided base_url or get from environment
        self.base_url = base_url if base_url else get_ollama_base_url()
        self.logger.info(f"Initialized Ollama interface with model: {model_name}, URL: {self.base_url}")
    
    def calculate_dynamic_max_tokens(self, expected_length: int) -> int:
        return answer_limit(expected_length, self.is_reasoning_model or self.thinking == "default")

    def generate_response(self, prompt: str, max_tokens: int = -1, 
                         temperature: float = 0.2, **kwargs) -> Dict[str, Any]:
        start_time = time.time()
        
        try:
            data = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens  # -1 means unlimited
                }
            }
            
            if self.seed is not None:
                data["options"]["seed"] = self.seed
            if self.thinking != "default":
                data["think"] = self.thinking == "on"

            response = requests.post(
                self.base_url,
                json=data,
                timeout=120000
            )
            response.raise_for_status()
            result = response.json()
            
            content = result.get('response', '')
            prompt_eval_count = result.get('prompt_eval_count', 0)
            eval_count = result.get('eval_count', 0)
            # Cut off at the limit: the model was repeating itself, so its answer cannot be trusted
            endless = result.get('done_reason') == 'length'
            
            return {
                'content': content,
                'thinking': result.get('thinking') or '',
                'prompt_tokens': prompt_eval_count,
                'completion_tokens': eval_count,
                'total_tokens': prompt_eval_count + eval_count,
                'inference_time': time.time() - start_time,
                'success': not endless,
                'endless': endless,
                'model_name': self.model_name,
                'model_type': 'ollama'
            }
            
        except Exception as e:
            self.logger.error(f"Ollama request failed: {str(e)}")
            return {
                'content': f"ERROR: {str(e)}",
                'prompt_tokens': 0,
                'completion_tokens': 0,
                'total_tokens': 0,
                'inference_time': time.time() - start_time,
                'success': False,
                'model_name': self.model_name,
                'model_type': 'ollama',
                'error_message': str(e)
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
