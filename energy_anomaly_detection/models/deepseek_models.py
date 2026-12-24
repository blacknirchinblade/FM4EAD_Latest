"""DeepSeek-based LLM models interface"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import os
import time
import requests
from typing import Dict, List, Optional, Any
import logging

from .llm_interface import LLMInterface

class DeepSeekModel(LLMInterface):
    """Interface for DeepSeek API-based LLMs"""
    
    def __init__(self, model_name: str = "deepseek-v3.2", 
                 api_key: Optional[str] = None, 
                 logger: Optional[logging.Logger] = None):
        """
        Initialize DeepSeek model interface
        
        Args:
            model_name: Name of the DeepSeek model to use
            api_key: DeepSeek API key (if not provided, will use DEEPSEEK_API_KEY environment variable)
            logger: Logger instance for logging
        """
        super().__init__(model_name, logger)
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        
        if not self.api_key:
            raise ValueError("DeepSeek API key not provided and DEEPSEEK_API_KEY environment variable not set")
        
        self.base_url = "https://api.deepseek.com/v1/chat/completions"
        self.logger.info(f"Initialized DeepSeek interface with model: {model_name}")
    
    def generate_response(self, prompt: str, max_tokens: int = -1, 
                         temperature: float = 0.1, **kwargs) -> Dict[str, Any]:
        """
        Generate response from DeepSeek API
        
        Args:
            prompt: Input prompt/text
            max_tokens: Maximum tokens to generate
            temperature: Temperature for generation (0.0 to 1.0) - IGNORED for reasoner models
            **kwargs: Additional arguments
            
        Returns:
            Dictionary with response data including content, tokens, timing, etc.
        """
        start_time = time.time()
        
        # Check if this is a reasoning model (deepseek-reasoner, R1, etc.)
        is_reasoning_model = 'reasoner' in self.model_name.lower() or 'r1' in self.model_name.lower()
        
        try:
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
            
            # Build request data based on model type
            # Reasoning models (deepseek-reasoner) do NOT support temperature or response_format
            if is_reasoning_model:
                data = {
                    "model": self.model_name,
                    "messages": [{"role": "user", "content": prompt}]
                }
                # Only add max_tokens if explicitly set
                if max_tokens > 0:
                    data["max_tokens"] = max_tokens
            else:
                # Chat models support all parameters
                data = {
                    "model": self.model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "response_format": {"type": "json_object"}
                }
            
            response = requests.post(
                self.base_url,
                headers=headers,
                json=data,
                timeout=120  # Reasoning models may take longer
            )
            response.raise_for_status()
            result = response.json()
            
            message = result['choices'][0]['message']
            content = message.get('content', '')
            
            # For reasoning models, also capture reasoning_content if present
            reasoning_content = message.get('reasoning_content', '')
            if reasoning_content and is_reasoning_model:
                self.logger.debug(f"Reasoning content length: {len(reasoning_content)} chars")
            
            usage = result.get('usage', {})
            
            return {
                'content': content,
                'prompt_tokens': usage.get('prompt_tokens', 0),
                'completion_tokens': usage.get('completion_tokens', 0),
                'total_tokens': usage.get('total_tokens', 0),
                'inference_time': time.time() - start_time,
                'success': True,
                'model_name': self.model_name,
                'model_type': 'deepseek'
            }
            
        except requests.exceptions.RequestException as e:
            error_msg = f"DeepSeek API request failed: {str(e)}"
            if hasattr(e, 'response') and e.response is not None:
                error_msg += f", Status code: {e.response.status_code}"
                try:
                    error_detail = e.response.json()
                    error_msg += f", Response: {error_detail}"
                except:
                    error_msg += f", Response text: {e.response.text}"
            self.logger.error(error_msg)
            
            return {
                'content': f"ERROR: {error_msg}",
                'prompt_tokens': 0,
                'completion_tokens': 0,
                'total_tokens': 0,
                'inference_time': time.time() - start_time,
                'success': False,
                'model_name': self.model_name,
                'model_type': 'deepseek',
                'error_message': error_msg
            }
        except Exception as e:
            error_msg = f"Unexpected error in DeepSeek request: {str(e)}"
            self.logger.error(error_msg)
            
            return {
                'content': f"ERROR: {error_msg}",
                'prompt_tokens': 0,
                'completion_tokens': 0,
                'total_tokens': 0,
                'inference_time': time.time() - start_time,
                'success': False,
                'model_name': self.model_name,
                'model_type': 'deepseek',
                'error_message': error_msg
            }

    # Expose wrapped helpers from base class for callers/static checkers
    def generate_response_with_retry(self, prompt: str, expected_length: int,
                                     base_temperature: float = 0.2,
                                     max_retries: int = 5,
                                     retry_delay: float = 1.0) -> Dict[str, Any]:
        return super().generate_response_with_retry(prompt=prompt,
                                                    expected_length=expected_length,
                                                    base_temperature=base_temperature,
                                                    max_retries=max_retries,
                                                    retry_delay=retry_delay)

    def generate_response_with_error_feedback(self, prompt: str, expected_length: int,
                                             base_temperature: float = 0.2,
                                             error_feedback: Optional[str] = None,
                                             max_tokens_override: Optional[int] = None) -> Dict[str, Any]:
        return super().generate_response_with_error_feedback(
            prompt=prompt,
            expected_length=expected_length,
            base_temperature=base_temperature,
            error_feedback=error_feedback,
            max_tokens_override=max_tokens_override
        )

    # Expose parsing helper from base class for static checkers/callers
    def parse_response_robust(self, response_content: str, building_id: int, expected_length: int, attempt: int = 0, previous_errors: Optional[List[str]] = None):
        return super().parse_response_robust(response_content=response_content, building_id=building_id, expected_length=expected_length, attempt=attempt, previous_errors=previous_errors)