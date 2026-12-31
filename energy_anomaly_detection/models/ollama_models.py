"""Ollama-based LLM models with Pydantic validation"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import json
import logging
import os
import time
from functools import cached_property
from typing import Dict, List, Optional, Any

import requests

from .llm_interface import LLMInterface
from ..utils.token_speed import TokenSpeed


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


SMALLEST_CONTEXT = 32768  # Never tried below this, also where the GPU is too small for it
PROMPT_ROOM = 8192  # Tokens kept free for the prompt, which shares the context with the answer
SILENCE = 300  # Seconds without any new text after which a server of this run counts as stuck
RESTARTS = 3  # For one answer


def model_context(model_name: str, generate_url: str) -> int:
    """Return the largest context in tokens that the model supports."""
    response = requests.post(f"{generate_url[: -len('/generate')]}/show", json={"model": model_name}, timeout=30)
    response.raise_for_status()
    return next((value for key, value in response.json().get("model_info", {}).items()
                 if key.endswith(".context_length")), SMALLEST_CONTEXT)


def capabilities(model_name: str, generate_url: str) -> List[str]:
    """Return what the model can do, such as "thinking", or nothing when Ollama does not answer."""
    try:
        response = requests.post(f"{generate_url[: -len('/generate')]}/show", json={"model": model_name}, timeout=30)
        response.raise_for_status()
        return response.json().get("capabilities") or []
    except (requests.RequestException, ValueError):
        return []


def largest_context(model_name: str, generate_url: str) -> int:
    """Return the largest context in tokens that the model supports and that fits in GPU memory.

    A context that does not fit moves a part of the model to the CPU, which is many times slower.
    """
    api = generate_url[: -len("/generate")]
    context = model_context(model_name, generate_url)
    while context > SMALLEST_CONTEXT:
        # A request without a prompt only loads the model
        loaded = requests.post(generate_url, json={"model": model_name, "options": {"num_ctx": context}}, timeout=600)
        if loaded.ok:
            running = requests.get(f"{api}/ps", timeout=30).json().get("models", [])
            model = next((m for m in running if m.get("context_length") == context
                          and m["name"] in (model_name, f"{model_name}:latest")), None)
            if model and model["size_vram"] >= model["size"]:
                break
        context = max(context // 2, SMALLEST_CONTEXT)
    return context


def went_silent(error: Exception) -> bool:
    """Tell if a request ended because nothing arrived for too long, also in the middle of an answer."""
    return isinstance(error, requests.exceptions.ReadTimeout) or "Read timed out" in str(error)


def repeats_itself(text: str) -> bool:
    """Tell if the end of a text is one passage again and again, so waiting longer brings nothing new."""
    tail = text[-20000:]
    return len(tail) == 20000 and tail.count(tail[-200:]) >= 8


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
        self.more_room_later = False
        self.server = None  # The Ollama server of this run only, which may be restarted
        self.speed = TokenSpeed()
        self.ran_out_of_room = 0  # Answers that need a larger context than the one used now
        self.logger.info(f"Initialized Ollama interface with model: {model_name}, URL: {self.base_url}")
    
    @cached_property
    def can_think(self) -> bool:
        """Ask Ollama if the model can think, so that models of the future need no entry in a list."""
        return self.is_reasoning_model or "thinking" in capabilities(self.model_name, self.base_url)

    @cached_property
    def context_length(self) -> int:
        context = largest_context(self.model_name, self.base_url)
        self.logger.info(f"{self.model_name} uses a context of {context:,} tokens")
        return context

    def use_server(self, base_url: str, context: int, more_room_later: bool, server: Any = None) -> None:
        """Use another server, where each answer has ``context`` tokens. Later, a larger context may be possible."""
        self.base_url, self.context_length, self.more_room_later, self.server = base_url, context, more_room_later, server

    def calculate_dynamic_max_tokens(self, expected_length: int) -> int:
        """Return the most tokens one answer may have.

        Thinking may use everything that the model supports. Normal answers for 6 hours used up to about 1,000
        tokens, so their limit leaves room for a long comment on every hour. Without a limit, a model that
        repeats itself never ends its answer.
        """
        if self.thinking != "off":
            return max(self.context_length - PROMPT_ROOM, self.context_length // 2)
        # Some models still think a little when thinking is off. With several answers at once there is little room for
        # that, so an answer that needs more is asked again alone
        return SMALLEST_CONTEXT if self.can_think and not self.more_room_later else self.normal_answer_tokens(expected_length)

    @staticmethod
    def normal_answer_tokens(expected_length: int) -> int:
        return 4096 + 40 * expected_length

    def _read_stream(self, response, answer) -> Dict[str, Any]:
        """Collect an answer as it is written, and stop it when it only repeats itself."""
        result: Dict[str, Any] = {"response": "", "thinking": ""}
        for pieces, line in enumerate(response.iter_lines(), 1):
            answer.pieces = pieces
            piece = json.loads(line)
            if "error" in piece:
                raise RuntimeError(piece["error"])
            result["response"] += piece.pop("response", "")
            result["thinking"] += piece.pop("thinking", None) or ""
            result.update(piece)
            if pieces % 500 == 0 and repeats_itself(result["response"] or result["thinking"]):
                response.close()  # Ollama then stops writing
                return {**result, "done_reason": "repeating", "eval_count": pieces}
        if not result.get("done"):
            raise RuntimeError("Ollama ended the answer too early")
        return result

    def _ask(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Send a request, and send it again when the server of this run had to be restarted.

        Ollama can lose a place for an answer when a repeating answer is stopped. With no place
        left it accepts requests but never answers them, until it is restarted.
        """
        streams = data["stream"]
        for restarts_left in range(RESTARTS, -1, -1):
            seen = self.server.restarts if self.server else 0
            try:
                with self.speed.answer(streams) as answer:
                    response = requests.post(self.base_url, json=data, timeout=(30, SILENCE) if streams and self.server else 120000,
                                             **({"stream": True} if streams else {}))
                    response.raise_for_status()
                    result = self._read_stream(response, answer) if streams else response.json()
                    answer.tokens = result.get("eval_count")
                    return result
            except (requests.RequestException, RuntimeError, ValueError) as error:
                if not self.server or not restarts_left or not self.server.renewed(seen, went_silent(error)):
                    raise
                self.logger.warning("Ollama stopped answering and was restarted; the window is asked again")

    def generate_response(self, prompt: str, max_tokens: int = -1, 
                         temperature: float = 0.2, system: str = "",
                         answer_schema: Optional[Dict[str, Any]] = None, **kwargs) -> Dict[str, Any]:
        start_time = time.time()
        
        thinks = self.thinking != "off"
        
        try:
            data = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": thinks or max_tokens >= SMALLEST_CONTEXT,  # Read while it is written, to stop one that repeats itself
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens  # -1 means unlimited
                }
            }
            
            if thinks:
                # The server's own context may be smaller and would end the thinking early
                data["options"]["num_ctx"] = self.context_length
            if system:
                data["system"] = system
            if answer_schema and not thinks:
                # A forced format makes some models skip the thinking or write the answer inside it
                data["format"] = answer_schema
            if self.seed is not None:
                data["options"]["seed"] = self.seed
            if self.thinking != "default":
                data["think"] = self.thinking == "on"

            result = self._ask(data)
            
            content = result.get('response', '')
            prompt_eval_count = result.get('prompt_eval_count', 0)
            eval_count = result.get('eval_count', 0)
            # Cut off at the limit: the model was repeating itself, so its answer cannot be trusted
            endless = result.get('done_reason') in ('length', 'repeating')
            
            # More tries with the same context would end the same way
            wait_for_room = bool(self.more_room_later and result.get('done_reason') == 'length')
            self.ran_out_of_room += wait_for_room
            
            return {
                'content': content,
                'wait_for_room': wait_for_room,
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
