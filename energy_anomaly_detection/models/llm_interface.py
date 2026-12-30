"""Abstract LLM interface with dynamic token calculation based on window size and scientific integrity

Supports:
- Standard LLMs (llama, mistral, gemma, qwen, phi)
- Reasoning LLMs (deepseek-r1, phi4-reasoning) with <think>...</think> tag handling
- Comprehensive logging for debugging and analysis
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import time
import json
import re
from functools import lru_cache
from typing import Dict, List, Optional, Any, Tuple, Union
import logging
from pydantic import ValidationError
from pathlib import Path
from datetime import datetime, timedelta
import warnings
import pandas as pd
import numpy as np

from ..schemas.response_schemas import AnomalyPrediction, LLMResponseMetadata, AnomalyDetectionResponse, ParsingResult


# REASONING MODEL CONFIGURATION
# Models that use <think>...</think> tags for chain-of-thought reasoning
# The actual answer comes AFTER the </think> tag
REASONING_MODELS = [
    'deepseek-r1',
    'phi4-reasoning',
    'gpt-oss',
    'qwen3',
    'qwq',  # Qwen's reasoning model
    'o1',   # OpenAI's reasoning model (if used via API)
]

# Models known to have issues with exact array lengths
SMALL_MODELS_WITH_LENGTH_ISSUES = [
    'qwen2.5:0.5b',
    'phi3:mini',
    'gemma:2b',
]


# Signs that a model wrote a program instead of an answer
PROGRAM_CODE = re.compile(r"```(?:python|py)\b|^\s*(?:import|from) \w+|^\s*def \w+\(|\benumerate\(|\bnp\.", re.MULTILINE)

warnings.filterwarnings("ignore", category=UserWarning)

@lru_cache(maxsize=512)
def _cached_calculate_dynamic_max_tokens(expected_length: int) -> int:
    """Cached dynamic token calculation - UNLIMITED (returns -1 for Ollama)"""
    # Return -1 to signal unlimited generation to Ollama
    # Ollama interprets -1 as no limit on num_predict
    return -1


def explanation_list(written: Any) -> Optional[List[Any]]:
    """Return explanations as a list. Some models write a dictionary or one text, which must not lose their answer."""
    if isinstance(written, dict):
        if "index" in written:
            return [written]
        return [{"index": int(hour) if str(hour).isdecimal() else hour, "reason": reason} for hour, reason in written.items()]
    if isinstance(written, str):
        return [written]
    return written if isinstance(written, list) else None


FINISHED_LIST = re.compile(r'\s*(?:```(?:json)?\s*)?\{\s*"anomaly_indices"\s*:\s*\[([\d,\s]*)\]\s*,\s*"explanations"')


def begins_with_all_hours(answer: str) -> bool:
    """Tell if an answer begins with its complete list of hours, so that a cut-off explanation cannot change it.

    The hours must rise, because a list such as 0, 1, 0, 1 holds labels instead of hours.
    """
    begin = FINISHED_LIST.match(answer or "")
    hours = [int(number) for number in re.findall(r"\d+", begin[1])] if begin else []
    return bool(begin) and all(first < second for first, second in zip(hours, hours[1:]))


def hours_with_reasons(answer: Any) -> bool:
    """Tell if an answer is only the list of the anomalous hours with a reason for each."""
    return isinstance(answer, list) and bool(answer) and all(
        isinstance(item, dict) and set(item) == {"index", "reason"} and type(item["index"]) is int for item in answer)


class LLMInterface:
    """Abstract base class for LLM interfaces with dynamic token handling and scientific integrity
    
    Features:
    - Dynamic token calculation based on expected output length
    - Retry logic with temperature adjustment
    - Reasoning model support (extracts answer after <think> tags)
    - Comprehensive logging for debugging
    - Robust JSON parsing with multiple fallback strategies
    """
    
    def __init__(self, model_name: str, logger: Optional[logging.Logger] = None):
        self.model_name = model_name
        self.logger = logger or logging.getLogger(__name__)
        
        # Detect if this is a reasoning model
        self.is_reasoning_model = self._detect_reasoning_model(model_name)
        if self.is_reasoning_model:
            self.logger.info(f" Detected REASONING MODEL: {model_name} - will extract answer after </think> tags")
    
    def _detect_reasoning_model(self, model_name: str) -> bool:
        """Detect if the model is a reasoning model that uses <think> tags"""
        model_lower = model_name.lower()
        for reasoning_model in REASONING_MODELS:
            if reasoning_model in model_lower:
                return True
        return False
    
    def _extract_reasoning_answer(self, text: str) -> Tuple[str, Optional[str]]:
        """Extract the answer from a reasoning model response
        
        Reasoning models output: <think>...reasoning...</think>actual_answer
        
        Args:
            text: Raw response from reasoning model
            
        Returns:
            Tuple of (answer_text, thinking_text)
            - answer_text: The actual answer after </think> tag (or full text if no tags)
            - thinking_text: The reasoning/thinking content (or None if no tags)
        """
        if not text:
            return text, None
        
        # Check for <think> tags
        think_pattern = r'<think>(.*?)</think>(.*)'
        match = re.search(think_pattern, text, re.DOTALL | re.IGNORECASE)
        
        if match:
            thinking_content = match.group(1).strip()
            answer_content = match.group(2).strip()
            
            self.logger.debug(f" REASONING MODEL - Extracted thinking ({len(thinking_content)} chars) and answer ({len(answer_content)} chars)")
            self.logger.debug(f" Thinking preview: {thinking_content[:200]}..." if len(thinking_content) > 200 else f" Thinking: {thinking_content}")
            self.logger.debug(f" Answer: {answer_content[:500]}..." if len(answer_content) > 500 else f" Answer: {answer_content}")
            
            return answer_content, thinking_content
        
        # No think tags found - might be a simple response or different format
        # Also try without closing tag (in case model didn't finish thinking)
        if '<think>' in text.lower():
            # Model started thinking but didn't finish - this is a problem
            self.logger.warning(f" REASONING MODEL - Found <think> but no </think> - model may have been cut off")
            # Try to extract anything after the last <think> block
            parts = re.split(r'</?think>', text, flags=re.IGNORECASE)
            if len(parts) > 1:
                # Take the last non-empty part as the answer
                for part in reversed(parts):
                    if part.strip():
                        return part.strip(), None
        
        return text, None
    
    def generate_response(self, prompt: str, max_tokens: int = -1, 
                         temperature: float = 0.2, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError("Subclasses must implement generate_response")
    
    def calculate_dynamic_max_tokens(self, expected_length: int) -> int:
        """
        Calculate dynamic max_tokens based on expected prediction length
        
        For reasoning models, we add extra tokens to account for <think> blocks
        
        Args:
            expected_length: Expected number of predictions (window size in hours)
            
        Returns:
            int: Calculated max_tokens value
        """
        # Base calculation from cached helper
        base_tokens = _cached_calculate_dynamic_max_tokens(expected_length)
        
        # For reasoning models, we need much more tokens to accommodate thinking
        if self.is_reasoning_model:
            # Reasoning models output: <think>...long reasoning...</think>short_answer
            # The thinking can be extremely long (2000-50000+ tokens) depending on problem complexity
            # We should NOT restrict token length for reasoning models - let them think fully
            # Use -1 or a very high value to indicate "no limit" (model's context window is the limit)
            # Most Ollama models support 32K-128K context, so we use a high value
            reasoning_tokens = 131072  # 128K - effectively no limit for most models
            self.logger.debug(f" Reasoning model: no token limit (using {reasoning_tokens})")
            return reasoning_tokens
        
        return base_tokens
    
    def generate_response_batch(self, prompts: List[str], 
                               expected_lengths: Optional[List[Optional[int]]] = None, 
                               base_temperature: float = 0.2) -> List[Dict[str, Any]]:
        """Simple batch generator that calls `generate_response` for each prompt.

        Subclasses may override to provide efficient batching for API providers.
        """
        results = []
        if expected_lengths is None:
            expected_lengths = [None for _ in prompts]
        
        for prompt, exp_len in zip(prompts, expected_lengths):
            max_tokens = self.calculate_dynamic_max_tokens(exp_len or 0) if exp_len is not None else -1
            res = self.generate_response(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=base_temperature
            )
            results.append(res)
        return results
    
    def generate_response_with_retry(self, prompt: str, expected_length: int, 
                                    base_temperature: float = 0.2, 
                                    max_retries: int = 5, 
                                    retry_delay: float = 1.0,
                                    temperature_decay: float = 0.03,
                                    **options) -> Dict[str, Any]:
        """
        Generate response with retry logic and dynamic token calculation
        
        Args:
            prompt: Input prompt
            expected_length: Expected number of predictions (window size)
            base_temperature: Base temperature for generation (default 0.2)
            max_retries: Maximum number of retries
            retry_delay: Delay between retries in seconds
            temperature_decay: Amount to decrease temperature per retry (default 0.03)
            options: Passed on to generate_response, such as system or answer_schema
            
        Returns:
            Dictionary with response data including success flag
            
        Temperature Strategy:
            - Start with base_temperature (0.2 for base, 0.3 for COT)
            - Decrease by temperature_decay each retry for more deterministic fallback
            - Example with 5 retries: 0.2 -> 0.17 -> 0.14 -> 0.11 -> 0.08 -> 0.05
            - Thinking that never ended: the same prompt with a higher temperature, at least 0.6. A low one keeps
              the model in its loop: 15 of 26 such windows were answered with 0.17 and a reminder, 24 of 25 with 0.6
        """
        # Calculate dynamic max_tokens based on expected length
        dynamic_max_tokens = self.calculate_dynamic_max_tokens(expected_length)
        
        start_time = time.time()
        total_generation_time = 0.0
        all_responses = []
        successful_response = None
        endless_thinking = 0
        
        for attempt in range(max_retries):
            try:
                # Calculate temperature for this attempt (decrease with each retry for more deterministic output)
                temperature = max(0.0, base_temperature - (attempt * temperature_decay))
                question = self._apply_retry_strategy(prompt, attempt, options.get('system', ''))
                if endless_thinking:
                    # At least 0.6, then 0.7, and always higher than the try that never ended
                    temperature, question = max(0.5, base_temperature) + 0.1 * endless_thinking, prompt
                
                # Generate response with dynamic token count
                gen_start = time.time()
                response = self.generate_response(
                    prompt=question,
                    max_tokens=dynamic_max_tokens,  # DYNAMIC TOKEN COUNT
                    temperature=temperature,
                    **options
                )
                gen_time = time.time() - gen_start
                total_generation_time += gen_time
                
                # Store response for debugging
                response_debug = {
                    'attempt': attempt + 1,
                    'temperature': temperature,
                    'max_tokens': dynamic_max_tokens,  # Log the dynamic token count
                    'seconds': round(gen_time, 3),
                    'completion_tokens': response.get('completion_tokens', 0),
                    'problem': '',
                    'raw_response': response.get('content', '')
                }
                all_responses.append(response_debug)
                
                # Check if response contains valid anomaly predictions
                if response.get('endless') and not begins_with_all_hours(response.get('content')):
                    self.logger.warning(f"The model did not end its answer within {dynamic_max_tokens:,} tokens")
                    endless_thinking += getattr(self, 'thinking', 'off') != 'off'
                elif self._contains_valid_predictions(response.get('content', ''), expected_length):
                    successful_response = response
                    successful_response['inference_time'] = time.time() - start_time
                    successful_response['generation_time'] = total_generation_time
                    successful_response['retry_count'] = attempt
                    successful_response['temperature'] = temperature
                    successful_response['all_attempts'] = all_responses
                    successful_response['success'] = True
                    successful_response['dynamic_max_tokens'] = dynamic_max_tokens  # Track token count used
                    return successful_response
                
                response_debug['problem'] = self.describe_problem(response, expected_length)
                self.logger.warning(f"Attempt {attempt + 1}/{max_retries} failed: {response_debug['problem']}. Temperature: {temperature:.2f}, Tokens: {dynamic_max_tokens}")
                self.logger.debug(f"Raw response snippet: {response.get('content', '')[:200]}...")
                if response.get('wait_for_room'):
                    break
                
                # Add delay before retry
                if attempt < max_retries - 1:
                    delay = retry_delay * (1 + 0.1 * attempt)
                    time.sleep(delay)
            
            except Exception as e:
                self.logger.error(f"Attempt {attempt + 1}/{max_retries} failed with error: {str(e)}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
        
        # All retries failed - return best attempt with failure flag
        failure_response = {
            'content': successful_response.get('content', '') if successful_response else f"ERROR: Failed after {max_retries} attempts",
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
            'inference_time': time.time() - start_time,
            'generation_time': total_generation_time,
            'retry_count': max_retries,
            'success': False,
            'error_message': f"No usable answer in {len(all_responses) or max_retries} attempts; the last one "
                             f"{all_responses[-1]['problem'] if all_responses else 'could not be sent'}",
            'dynamic_max_tokens_used': dynamic_max_tokens,
            'all_attempts': all_responses
        }
        return failure_response
    
    def generate_response_with_error_feedback(self, prompt: str, 
                                            expected_length: int,  # NEW: Required for dynamic tokens
                                            base_temperature: float = 0.2,
                                            error_feedback: Optional[str] = None,
                                            max_tokens_override: Optional[int] = None,
                                            **options) -> Dict[str, Any]:
        """
        Generate response with specific error feedback and dynamic token handling
        
        Args:
            prompt: Original prompt
            expected_length: Expected number of predictions
            base_temperature: Base temperature for generation (default 0.2)
            error_feedback: Specific error feedback from previous attempts
            max_tokens_override: Override calculated max_tokens (optional)
            options: Passed on to generate_response, such as system or answer_schema
            
        Returns:
            Dictionary with response data
        """
        # Calculate dynamic max_tokens based on expected length
        dynamic_max_tokens = max_tokens_override or self.calculate_dynamic_max_tokens(expected_length)
        
        # Parser feedback describes full binary arrays, which contradicts sparse-index prompts
        if error_feedback and '"anomaly_indices"' in options.get('system', '') + prompt:
            error_feedback = (
                "Your previous response could not be parsed. Return only valid JSON with an "
                '"anomaly_indices" list of unique integer positions from '
                f"0 to {expected_length - 1}. Use [] when no anomalies are found. "
                "Do not return a value for every reading."
            )

        # If we have error feedback, incorporate it into the prompt
        if error_feedback:
            enhanced_prompt = f"""
{prompt}

=== ERROR CORRECTION INSTRUCTIONS ===
{error_feedback}
=== END ERROR CORRECTION ===
"""
        else:
            enhanced_prompt = prompt
        
        # Use lower temperature for correction attempts
        correction_temperature = max(0.0, base_temperature - 0.1)
        
        return self.generate_response(
            prompt=enhanced_prompt,
            max_tokens=dynamic_max_tokens,  # Use dynamic token count
            temperature=correction_temperature,
            **options
        )
    
    def _apply_retry_strategy(self, prompt: str, attempt: int, system: str = "") -> str:
        """Apply different strategies based on retry attempt"""
        if '"anomaly_indices"' in system + prompt:
            if attempt == 0:
                return prompt
            return prompt + (
                "\n\nFORMAT REMINDER: Return only valid JSON with an "
                '"anomaly_indices" list of zero-based integer positions from '
                "0 to the final input index. Use [] when no anomalies are found. "
                "Do not output a full binary array or explanations unless requested."
            )

        if attempt == 0:
            return prompt  # Original prompt
        
        elif attempt == 1:
            # Simplify JSON structure requirements
            return prompt + "\n\nSIMPLIFIED OUTPUT INSTRUCTIONS:\n- Output ONLY the JSON object\n- NO explanations or text before/after\n- Keys must be exactly as specified\n- Values must be integers 0 or 1 ONLY"
        
        elif attempt == 2:
            # Stricter formatting instructions
            return prompt + "\n\nSTRICT FORMAT REQUIREMENTS:\n1. ENTIRE response must be valid JSON\n2. NO text outside JSON object\n3. Key must be exactly: \"building_<ID>_status\"\n4. Value must be list of integers (0 or 1)\n5. List length must match input readings count EXACTLY\n6. If unsure, output all zeros"
        
        elif attempt == 3:
            # List only approach
            building_id_match = re.search(r'building (\d+)', prompt)
            building_id = building_id_match.group(1) if building_id_match else "935"
            
            return prompt + f"\n\nULTRA-STRICT OUTPUT:\nRespond ONLY with this format:\n[0,1,0,1,0,0,1,...]\n- NO JSON wrapper\n- NO keys\n- ONLY the list of 0s and 1s\n- Length must match input readings exactly\n- NO other text or characters"
        
        else:  # attempt == 4
            # Example format with explicit structure
            building_id_match = re.search(r'building (\d+)', prompt)
            building_id = building_id_match.group(1) if building_id_match else "935"
            window_size_match = re.search(r'(\d+) consecutive hourly', prompt)
            window_size = int(window_size_match.group(1)) if window_size_match else 48
            
            example_list = "[0, 1, 0, 0, 1, " + ", ".join(["0"] * (window_size - 5)) + "]"
            
            return prompt + f"\n\nEXAMPLE OUTPUT FORMAT:\n{{\"building_{building_id}_status\": {example_list}}}\n\nIMPORTANT:\n- Copy EXACTLY this format\n- Replace values with your predictions\n- Keep list length EXACTLY {window_size}\n- ONLY output the JSON - NO other text"
    
    def _read_answer(self, text: str) -> Optional[Dict]:
        """Return the JSON of an answer. Text that mentions anomaly_indices is only ever read from that list."""
        parsed = self._extract_and_clean_json(text)
        if hours_with_reasons(parsed) and "anomaly_indices" not in text:
            return {"anomaly_indices": sorted({item["index"] for item in parsed}), "explanations": parsed}
        if not text or "anomaly_indices" not in text or isinstance(parsed, dict) and isinstance(parsed.get("anomaly_indices"), list):
            return parsed

        # Another list, such as the meter readings, came first. A list inside program code is no answer.
        prose = re.sub(r"```(?:python|py)\b[\s\S]*?(?:```|\Z)", " ", text)
        found, position, decoder = None, prose.find("{"), json.JSONDecoder(strict=False)
        while position >= 0:
            try:
                value, length = decoder.raw_decode(prose[position:])
            except json.JSONDecodeError:
                length = 1
            else:
                if isinstance(value, dict) and isinstance(value.get("anomaly_indices"), list):
                    found = value  # The last one is the final answer
            position = prose.find("{", position + length)
        if found:
            return found

        # Broken JSON after a complete list, such as a missing bracket or explanations that never end. Otherwise the
        # answer must have ended by itself, because a cut-off one can miss indices.
        lists = re.findall(r'"anomaly_indices"\s*:\s*\[([\d,\s]*)\]', prose)
        if len(lists) == 1 and (prose.rstrip("` \n").endswith("}") or begins_with_all_hours(text)) and not PROGRAM_CODE.search(prose):
            self.logger.debug(" Read the index list from an answer with broken JSON")
            reasons = re.findall(r'"index"\s*:\s*(\d+)\s*,\s*"reason"\s*:\s*"((?:[^"\\]|\\.)*)"', prose)
            return {"anomaly_indices": [int(number) for number in re.findall(r"\d+", lists[0])],
                    "explanations": [{"index": int(index), "reason": reason} for index, reason in reasons]}
        return None

    def describe_problem(self, response: Dict[str, Any], expected_length: int) -> str:
        """Say in a few words why an answer cannot be used."""
        text = response.get("content") or ""
        if response.get("wait_for_room"):
            return "needs a larger context for its thinking"
        if response.get("endless"):
            return "did not end its answer"
        if response.get("error_message"):
            return f"request failed: {response['error_message']}"
        if not text.strip():
            return "empty answer"
        parsed = self._read_answer(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("anomaly_indices"), list):
            return f"index outside 0 to {expected_length - 1}, or not a whole number"
        if PROGRAM_CODE.search(text):
            return "wrote program code instead of an answer"
        return "broken JSON" if "anomaly_indices" in text else "no answer in the requested format"

    def _contains_valid_predictions(self, text: str, expected_length: Optional[int] = None) -> bool:
        """Check if response contains valid prediction structure
        
        Logs detailed information about what was found for debugging.
        """
        if not text or len(text.strip()) < 10:
            self.logger.debug(f" Response too short ({len(text) if text else 0} chars) to contain valid predictions")
            return False
        
        # For reasoning models, extract the answer first
        if self.is_reasoning_model:
            answer_text, thinking_text = self._extract_reasoning_answer(text)
            if answer_text != text:
                self.logger.debug(f" Using extracted answer from reasoning model for validation")
                text = answer_text

        parsed = self._read_answer(text)
        if "anomaly_indices" in text and not (isinstance(parsed, dict) and "anomaly_indices" in parsed):
            return False  # Positions must never be read as 0/1 labels
        if isinstance(parsed, dict) and "anomaly_indices" in parsed:
            indices = parsed["anomaly_indices"]
            return isinstance(indices, list) and all(
                isinstance(index, int)
                and not isinstance(index, bool)
                and index >= 0
                and (expected_length is None or index < expected_length)
                for index in indices
            )
        
        # Try multiple extraction strategies
        extraction_strategies = [
            ('json_object', self._extract_json_object),
            ('list_only', self._extract_list_only),
            ('text_extraction', self._extract_predictions_from_text)
        ]
        
        for strategy_name, strategy_func in extraction_strategies:
            try:
                result = strategy_func(text)
                if result and len(result) > 0:
                    # Validate predictions are 0/1 values
                    if all(isinstance(x, (int, float)) and x in [0, 1] for x in result):
                        self.logger.debug(f" Valid predictions found using '{strategy_name}' strategy: {len(result)} values")
                        return True
                    else:
                        invalid_values = [x for x in result if x not in [0, 1]]
                        self.logger.debug(f" Strategy '{strategy_name}' found {len(result)} values but some are invalid: {invalid_values[:5]}")
            except Exception as e:
                self.logger.debug(f" Strategy '{strategy_name}' failed with error: {str(e)[:100]}")
                continue
        
        self.logger.debug(f" No valid predictions found in response ({len(text)} chars)")
        return False
    
    def _extract_json_object(
        self, text: str, expected_length: Optional[int] = None
    ) -> Optional[List[int]]:
        """Extract predictions from JSON object"""
        try:
            # Handle markdown code blocks first
            text = self._remove_markdown_code_blocks(text)

            parsed = self._extract_and_clean_json(text)
            if not isinstance(parsed, dict):
                return None
            
            if isinstance(parsed.get("anomaly_indices"), list):
                indices = parsed["anomaly_indices"]
                if expected_length is None:
                    return None
                if all(
                    isinstance(index, int)
                    and not isinstance(index, bool)
                    and 0 <= index < expected_length
                    for index in indices
                ):
                    anomaly_positions = set(indices)
                    return [1 if i in anomaly_positions else 0 for i in range(expected_length)]
                return None

            # Try to find prediction key
            for key in parsed.keys():
                if isinstance(key, str) and ('status' in key.lower() or 'prediction' in key.lower()):
                    value = parsed[key]
                    if isinstance(value, list) and len(value) > 0:
                        # Convert values to 0/1 integers
                        return [1 if float(x) > 0.5 else 0 for x in value if isinstance(x, (int, float))]
            return None
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
    
    def _remove_markdown_code_blocks(self, text: str) -> str:
        """Remove markdown code blocks from text with comprehensive handling
        
        Handles:
        - ```json ... ``` blocks
        - ``` ... ``` blocks
        - Nested or malformed blocks
        - Newlines inside code blocks
        """
        if not text:
            return text
        
        original_text = text
        
        # Strategy 1: Handle ```json\n...\n``` format (most common)
        json_block_pattern = r'```(?:json)?\s*\n?([\s\S]*?)\n?```'
        matches = re.findall(json_block_pattern, text, re.IGNORECASE)
        if matches:
            # Take the longest match (most likely the full JSON)
            text = max(matches, key=len).strip()
            self.logger.debug(f" Removed markdown code block, extracted {len(text)} chars")
            return text
        
        # Strategy 2: Handle simple ``` blocks without regex
        if '```' in text:
            parts = text.split('```')
            if len(parts) >= 3:
                # Get the middle part (between backticks)
                middle = parts[1].strip()
                # Remove leading "json" if present
                if middle.lower().startswith('json'):
                    middle = middle[4:].strip()
                if middle:
                    self.logger.debug(f" Extracted content from markdown block: {len(middle)} chars")
                    return middle
            elif len(parts) == 2:
                # Only opening ``` found - take content after it
                content = parts[1].strip()
                if content.lower().startswith('json'):
                    content = content[4:].strip()
                if content:
                    self.logger.debug(f" Extracted content after opening markdown: {len(content)} chars")
                    return content
        
        # Strategy 3: Look for JSON-like content anywhere in the text
        # This handles cases where markdown wasn't properly closed
        if text.startswith('```'):
            # Remove the opening marker and any language hint
            text = re.sub(r'^```\w*\s*', '', text)
            text = text.rstrip('`').strip()
            self.logger.debug(f" Cleaned markdown markers, result: {len(text)} chars")
        
        return text
    
    def _extract_list_only(self, text: str) -> Optional[List[int]]:
        """Extract predictions from raw list format"""
        try:
            # Remove markdown and clean text
            text = self._remove_markdown_code_blocks(text)
            text = text.replace('\\n', ' ').replace('\n', ' ').replace('\r', ' ')
            
            # Find list pattern like [0,1,0,1,0]
            list_match = re.search(r'\[[01,\s]*\]', text)
            if not list_match:
                return None
            
            list_str = list_match.group()
            # Extract just the numbers
            numbers = re.findall(r'[01]', list_str)
            if len(numbers) > 0:
                return [int(x) for x in numbers]
            return None
        except Exception:
            return None
    
    def _extract_predictions_from_text(self, text: str) -> Optional[List[int]]:
        """Extract predictions from natural language text"""
        if "anomaly_indices" in text:
            return None  # Positions must never be read as 0/1 labels

        try:
            # Clean text first
            text = self._remove_markdown_code_blocks(text)
            text = text.replace('\\n', ' ').replace('\n', ' ').replace('\r', ' ')
            
            # Look for patterns like "0,1,0,1" or "0 1 0 1"
            patterns = [
                r'\b[01](?:,\s*[01])*\b',    # Comma-separated
                r'\b[01](?:\s+[01])*\b'      # Space-separated
            ]
            
            for pattern in patterns:
                matches = re.findall(pattern, text)
                if matches:
                    # Take the longest match (likely the full prediction list)
                    longest_match = max(matches, key=len)
                    # Extract just the 0s and 1s
                    predictions = re.findall(r'[01]', longest_match)
                    if len(predictions) > 5:  # Minimum reasonable length
                        return [int(x) for x in predictions]
            return None
        except Exception:
            return None
    
    def parse_response_robust(self, response_content: str, building_id: int, 
                             expected_length: int, attempt: int = 0, 
                             previous_errors: Optional[List[str]] = None) -> ParsingResult:
        """
        Parse LLM response with robust handling for malformed responses
        
        Supports:
        - Standard JSON responses
        - Markdown-wrapped JSON
        - Reasoning model responses with <think> tags
        - Plain list formats
        
        Args:
            response_content: Raw response from LLM
            building_id: Target building ID
            expected_length: Expected number of predictions
            attempt: Current retry attempt number
            previous_errors: List of errors from previous attempts
            
        Returns:
            ParsingResult with success status and predictions if successful
        """
        if previous_errors is None:
            previous_errors = []
        
        # COMPREHENSIVE LOGGING - START OF PARSING
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f" PARSING RESPONSE - Building {building_id}, Attempt {attempt + 1}")
        self.logger.info(f"{'='*60}")
        self.logger.info(f" Expected length: {expected_length} predictions")
        self.logger.info(f" Raw response length: {len(response_content) if response_content else 0} chars")
        
        # Log full raw response for debugging (truncate if very long)
        if response_content:
            if len(response_content) <= 1000:
                self.logger.info(f" Full raw response:\n{response_content}")
            else:
                self.logger.info(f" Raw response (first 500 chars):\n{response_content[:500]}")
                self.logger.info(f" Raw response (last 500 chars):\n{response_content[-500:]}")
        else:
            self.logger.warning(f" Empty response received!")
        
        # STEP 1: Handle reasoning models
        working_content = response_content
        thinking_content = None
        
        if self.is_reasoning_model:
            self.logger.info(f" REASONING MODEL DETECTED - Extracting answer from <think> tags")
            working_content, thinking_content = self._extract_reasoning_answer(response_content)
            
            if thinking_content:
                self.logger.info(f" Extracted thinking: {len(thinking_content)} chars")
                self.logger.info(f" Extracted answer: {len(working_content)} chars")
                self.logger.info(f" Answer content: {working_content[:500]}..." if len(working_content) > 500 else f" Answer content: {working_content}")
            else:
                self.logger.info(f" No <think> tags found, using full response")
        
        try:
            # Clean and extract JSON from response
            self.logger.info(f"\n--- Step 2: Extracting JSON ---")
            cleaned_json = self._read_answer(working_content)
            
            if not cleaned_json:
                self.logger.info(f" No JSON structure found, trying text extraction")
                
                # Try to extract predictions directly from text
                predictions = self._extract_predictions_from_text(working_content)
                if predictions:
                    self.logger.info(f" Text extraction found {len(predictions)} values: {predictions[:10]}{'...' if len(predictions) > 10 else ''}")
                    
                    # CRITICAL: Check if length matches EXACTLY - NO PADDING OR TRUNCATION
                    if len(predictions) == expected_length:
                        self.logger.info(f" SUCCESS: Got {len(predictions)} predictions (exact match for expected {expected_length})")
                        self.logger.info(f"{'='*60}\n")
                        return ParsingResult(
                            success=True,
                            predictions=predictions,
                            key_used=f"building_{building_id}_status",
                            raw_response=response_content,
                            raw_json=None,
                            error_message=None,
                            strategy_used='text_extraction',
                            confidence=0.9,
                            error_feedback=None
                        )
                    else:
                        error_msg = f"Length mismatch: got {len(predictions)}, expected {expected_length}"
                        self.logger.debug(f" FAILED: {error_msg}")
                        self.logger.debug(f" Predictions received: {predictions}")
                        self.logger.info(f"{'='*60}\n")
                        return ParsingResult(
                            success=False,
                            predictions=None,
                            error_message=error_msg,
                            key_used=None,
                            raw_response=response_content,
                            raw_json=None,
                            strategy_used='text_extraction',
                            confidence=0.0,
                            error_feedback=self._generate_error_feedback([error_msg], expected_length, attempt)
                        )
                
                self.logger.warning(f" No valid JSON or prediction list found in response")
                self.logger.info(f"{'='*60}\n")
                return ParsingResult(
                    success=False,
                    predictions=None,
                    error_message="No valid JSON structure or prediction list found in response",
                    key_used=None,
                    raw_response=response_content,
                    raw_json=None,
                    strategy_used=None,
                    confidence=0.0,
                    error_feedback=self._generate_error_feedback(previous_errors, expected_length, attempt)
                )
            
            # Log the cleaned JSON
            self.logger.info(f" Cleaned JSON type: {type(cleaned_json).__name__}")
            actual_list_length = None  # Track actual length for error feedback
            if isinstance(cleaned_json, dict):
                self.logger.info(f" JSON keys: {list(cleaned_json.keys())}")
                for key, value in cleaned_json.items():
                    if isinstance(value, list):
                        self.logger.info(f"   - {key}: list with {len(value)} items")
                        # Track the status list length for error feedback
                        if 'status' in key.lower() or key == 'predictions':
                            actual_list_length = len(value)
                    else:
                        self.logger.info(f"   - {key}: {type(value).__name__}")
            elif isinstance(cleaned_json, list):
                actual_list_length = len(cleaned_json)
            
            # Extract predictions with proper validation
            self.logger.info(f"\n--- Step 3: Extracting predictions from JSON ---")
            predictions = self._extract_predictions_from_json(cleaned_json, building_id, expected_length)
            
            # Also extract explanations if present
            explanations = None
            if isinstance(cleaned_json, dict) and 'explanations' in cleaned_json:
                explanations = explanation_list(cleaned_json['explanations'])
                if explanations:
                    self.logger.info(f" Extracted {len(explanations)} explanations")
            
            if predictions:
                self.logger.info(f" Extracted {len(predictions)} predictions: {predictions[:10]}{'...' if len(predictions) > 10 else ''}")
                
                # CRITICAL: Check if length matches EXACTLY - NO PADDING OR TRUNCATION
                if len(predictions) == expected_length:
                    self.logger.info(f" SUCCESS: Got {len(predictions)} predictions (exact match for expected {expected_length})")
                    self.logger.info(f"{'='*60}\n")
                    return ParsingResult(
                        success=True,
                        predictions=predictions,
                        explanations=explanations,  # Include extracted explanations
                        key_used=f"building_{building_id}_status",
                        raw_response=response_content,
                        raw_json=cleaned_json,
                        error_message=None,
                        strategy_used='json_extraction',
                        confidence=1.0,
                        error_feedback=None
                    )
                else:
                    error_msg = f"Prediction length mismatch: got {len(predictions)}, expected {expected_length}"
                    self.logger.warning(f" FAILED: {error_msg}")
                    self.logger.info(f" Full predictions received: {predictions}")
                    self.logger.info(f"{'='*60}\n")
                    
                    return ParsingResult(
                        success=False,
                        predictions=None,
                        error_message=error_msg,
                        key_used=None,
                        raw_response=response_content,
                        raw_json=cleaned_json,
                        strategy_used='json_extraction',
                        confidence=0.0,
                        error_feedback=self._generate_error_feedback([error_msg], expected_length, attempt)
                    )
            else:
                # No predictions extracted - check if it was due to length mismatch
                if actual_list_length is not None and actual_list_length != expected_length:
                    error_msg = f"Prediction length mismatch: got {actual_list_length}, expected {expected_length}"
                    self.logger.warning(f" FAILED: {error_msg}")
                    self.logger.info(f"{'='*60}\n")
                    return ParsingResult(
                        success=False,
                        predictions=None,
                        error_message=error_msg,
                        key_used=None,
                        raw_response=response_content,
                        raw_json=cleaned_json,
                        strategy_used='json_extraction',
                        confidence=0.0,
                        error_feedback=self._generate_error_feedback([error_msg], expected_length, attempt)
                    )
                else:
                    self.logger.debug(f" No valid predictions extracted from JSON structure")
                    self.logger.debug(f"{'='*60}\n")
                    return ParsingResult(
                        success=False,
                        predictions=None,
                        error_message="No valid predictions extracted from JSON",
                        key_used=None,
                        raw_response=response_content,
                        raw_json=cleaned_json,
                        strategy_used=None,
                        confidence=0.0,
                        error_feedback=self._generate_error_feedback(previous_errors, expected_length, attempt)
                    )
                    
        except Exception as e:
            error_msg = f"Unexpected parsing error: {str(e)}"
            self.logger.error(f" EXCEPTION during parsing: {error_msg}")
            self.logger.error(f" Exception type: {type(e).__name__}")
            import traceback
            self.logger.error(f" Traceback:\n{traceback.format_exc()}")
            self.logger.info(f"{'='*60}\n")
            return ParsingResult(
                success=False,
                predictions=None,
                error_message=error_msg,
                key_used=None,
                raw_response=response_content,
                raw_json=None,
                strategy_used=None,
                confidence=0.0,
                error_feedback=self._generate_error_feedback(previous_errors + [error_msg], expected_length, attempt)
            )
    
    def _generate_error_feedback(self, previous_errors: List[str], expected_length: int, attempt: int) -> str:
        """Generate specific error feedback for retry attempts"""
        # Check for length mismatch errors
        length_errors = [err for err in previous_errors if "length mismatch" in err.lower()]
        
        if length_errors:
            # Extract the actual count from the error message
            import re
            actual_count = None
            for err in length_errors:
                match = re.search(r'got (\d+)', err)
                if match:
                    actual_count = int(match.group(1))
                    break
            
            if actual_count and actual_count > expected_length:
                # Model gave TOO MANY predictions (e.g., 25 instead of 24)
                return f"""
CRITICAL ERROR: You output {actual_count} predictions but the input only has {expected_length} readings!
- YOUR OUTPUT: {actual_count} elements in the array
- REQUIRED: exactly {expected_length} elements
- PROBLEM: You counted wrong. There are only {expected_length} meter readings (indices 0 to {expected_length - 1}).
- FIX: Remove the extra {actual_count - expected_length} element(s) from the end of your array.
- REMEMBER: The array length must EXACTLY match the number of input readings.
"""
            elif actual_count and actual_count < expected_length:
                # Model gave TOO FEW predictions
                return f"""
CRITICAL ERROR: You output {actual_count} predictions but the input has {expected_length} readings!
- YOUR OUTPUT: {actual_count} elements in the array
- REQUIRED: exactly {expected_length} elements
- PROBLEM: You are missing {expected_length - actual_count} prediction(s).
- FIX: Make sure to output a 0 or 1 for EVERY input reading (indices 0 to {expected_length - 1}).
"""
            else:
                return f"""
CRITICAL ERROR: Prediction length mismatch detected.
- Expected: exactly {expected_length} predictions
- Common causes: 
  1. You truncated the array with "..." or ellipsis
  2. You stopped generating before completing the full array (token limit reached)
  3. You included explanatory text that cut off the array
- CORRECTION: You must output EXACTLY {expected_length} values in the array.
  NO truncation. NO ellipsis. NO explanatory text after the array.
"""
        
        # Check for JSON structure errors
        json_errors = [err for err in previous_errors if "json" in err.lower() or "parse" in err.lower()]
        
        if json_errors:
            return """
CRITICAL ERROR: Invalid JSON structure detected.
- Your response must be valid JSON with NO text before or after
- Common mistakes:
  1. Adding explanations before/after the JSON
  2. Using single quotes instead of double quotes
  3. Missing commas or brackets
  4. Including markdown formatting
- CORRECTION: Output ONLY the JSON object with NO additional text
  Example valid format: {"building_935_status": [0,1,0,0,1,...]}
"""
        
        # Generic error feedback
        return f"""
ERROR DETECTED: Your response could not be parsed successfully.
- Previous errors: {', '.join(previous_errors[-2:])}
- REQUIREMENTS:
  1. Output must be valid JSON
  2. Must contain exactly {expected_length} prediction values
  3. Values must be integers 0 or 1 only
  4. NO text before or after the JSON
- If uncertain, prefer 0 values, but DO NOT truncate the array
"""
    
    def _extract_and_clean_json(self, text: str) -> Optional[Dict]:
        """Extract and clean JSON from LLM response with robust handling of real-world outputs
        
        This method handles:
        - Markdown code blocks (```json ... ```)
        - Reasoning model output (already handled before this)
        - Various JSON formatting issues
        """
        if not text or not isinstance(text, str):
            self.logger.debug(" _extract_and_clean_json: Empty or non-string input")
            return None
        
        self.logger.debug(f" JSON extraction starting with {len(text)} chars")
        original_text = text
        
        # Step 1: Remove common LLM artifacts and formatting
        text = text.strip()
        
        # Handle markdown code blocks first (common in your outputs)
        if text.startswith('```json') or text.startswith('```'):
            self.logger.debug(" Found markdown code block at start")
            # Extract content between triple backticks
            parts = text.split('```')
            if len(parts) >= 3:
                # Get the middle part (between backticks)
                text = parts[1].strip()
                # Remove leading "json" if present
                if text.lower().startswith('json'):
                    text = text[4:].strip()
                self.logger.debug(f" Extracted from markdown: {len(text)} chars")
        elif "```" in text:
            # Handle cases where backticks are embedded in text
            start_marker = text.find('```')
            end_marker = text.find('```', start_marker + 3)
            if start_marker != -1 and end_marker != -1:
                text = text[start_marker + 3:end_marker].strip()
                if text.lower().startswith('json'):
                    text = text[4:].strip()
                self.logger.debug(f" Extracted from embedded markdown: {len(text)} chars")
        
        # Step 2: Handle newlines and carriage returns
        text = text.replace('\r', ' ')
        text = text.replace('\n', ' ')
        text = text.replace('\\n', ' ')  # Handle escaped newlines
        text = re.sub(r'\s+', ' ', text)  # Collapse multiple spaces
        
        self.logger.debug(f" After cleaning whitespace: {len(text)} chars")
        
        # Step 3: Find JSON-like content
        json_start = -1
        json_end = -1
        
        # Look for opening brace or bracket
        for i, char in enumerate(text):
            if char == '{' or char == '[':
                json_start = i
                break
        
        if json_start == -1:
            self.logger.debug(f" No JSON start character ({{ or [) found in text")
            self.logger.debug(f" Text preview: {text[:200]}..." if len(text) > 200 else f" Text: {text}")
            return None
        
        # Look for closing brace or bracket from the end
        for i in range(len(text) - 1, json_start, -1):
            if text[i] == '}' or text[i] == ']':
                json_end = i + 1
                break
        
        if json_end == -1:
            # Try to find the end of the array/object
            bracket_count = 0
            brace_count = 0
            for i in range(json_start, len(text)):
                if text[i] == '[':
                    bracket_count += 1
                elif text[i] == ']':
                    bracket_count -= 1
                    if bracket_count == 0:
                        json_end = i + 1
                        break
                elif text[i] == '{':
                    brace_count += 1
                elif text[i] == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        json_end = i + 1
                        break
        
        if json_end == -1:
            self.logger.debug(" No JSON end found in response - trying bracket counting")
            return None
        
        json_str = text[json_start:json_end]
        self.logger.debug(f" Extracted JSON string ({len(json_str)} chars): {json_str[:200]}{'...' if len(json_str) > 200 else ''}")
        
        # Valid JSON must not be repaired: the repairs below also rewrite quotes and colons inside text
        try:
            return json.loads(json_str, strict=False)
        except json.JSONDecodeError:
            pass

        # A cut-off index list can miss or shorten its last entries, so ask again instead of closing it
        if "anomaly_indices" in json_str and (
            json_str.count("[") != json_str.count("]") or json_str.count("{") != json_str.count("}")
        ):
            self.logger.debug(" Index answer is incomplete")
            return None

        # Step 4: Fix common JSON issues from your specific outputs
        json_str = self._fix_common_json_issues_from_actual_outputs(json_str)
        self.logger.debug(f" After fixing common issues ({len(json_str)} chars)")
        
        try:
            parsed_json = json.loads(json_str)
            self.logger.debug(f" Successfully parsed JSON: {type(parsed_json).__name__}")
            return parsed_json
        except json.JSONDecodeError as e:
            self.logger.debug(f" JSON decode error: {str(e)}")
            self.logger.debug(f" Attempting repair...")
            # Try to repair and parse again
            fixed_json = self._repair_incomplete_json_from_actual_outputs(json_str)
            if fixed_json:
                try:
                    result = json.loads(fixed_json)
                    self.logger.debug(f" Successfully parsed after repair")
                    return result
                except Exception as repair_error:
                    self.logger.debug(f" Repair failed: {repair_error}")
            self.logger.debug(f" Falling back to array extraction")
            return self._extract_prediction_array_fallback(text)
    
    def _fix_common_json_issues_from_actual_outputs(self, json_str: str) -> str:
        """Fix JSON issues specifically observed in your actual outputs"""
        # Fix incomplete array endings (common in your outputs)
        if json_str.endswith(',') or json_str.endswith('[...]'):
            json_str = re.sub(r',\s*$', '', json_str)  # Remove trailing commas
            json_str = re.sub(r'\[\.\.\.\]', '', json_str)  # Remove [...]
        
        # Fix truncated arrays (very common in your outputs)
        if json_str.count('[') > json_str.count(']'):
            # Add closing bracket if missing
            json_str += ']'
        
        # Fix unquoted keys (from your outputs) - but only if not already quoted
        # This regex matches word characters followed by colon that are NOT preceded by a quote
        json_str = re.sub(r'(?<!["\w])(\w+)\s*:', r'"\1":', json_str)
        
        # Fix single quotes to double quotes
        json_str = json_str.replace("'", '"')
        
        # Fix common patterns from your outputs
        json_str = re.sub(r'\\n', ' ', json_str)  # Remove literal \n
        json_str = re.sub(r'\s+', ' ', json_str)  # Collapse whitespace
        json_str = re.sub(r',\s*}', '}', json_str)  # Fix trailing commas before }
        json_str = re.sub(r',\s*\]', ']', json_str)  # Fix trailing commas before ]
        
        return json_str.strip()

    def _repair_incomplete_json_from_actual_outputs(self, json_str: str) -> Optional[str]:
        """Repair JSON that's been truncated or cut off (very common in your outputs)"""
        # Check if it's an incomplete array
        if json_str.startswith('[') and not json_str.endswith(']'):
            # Try to find the last complete element
            last_comma = json_str.rfind(',')
            last_bracket = json_str.rfind(']')
            
            if last_comma > last_bracket:
                # Truncate at the last comma and close the array
                json_str = json_str[:last_comma] + ']'
            else:
                json_str += ']'
        
        # Check if it's missing closing brace
        if json_str.count('{') > json_str.count('}'):
            json_str += '}' * (json_str.count('{') - json_str.count('}'))
        
        # Try to fix common patterns from your outputs
        if json_str.startswith('['):
            # This is likely just an array, wrap it in a JSON object
            try:
                # Extract the array content
                array_content = json_str.strip()[1:-1] if json_str.endswith(']') else json_str.strip()[1:]
                # Create a proper JSON object
                return f'{{"predictions": [{array_content}]}}'
            except:
                # Fallback to just closing the array
                if not json_str.endswith(']'):
                    json_str += ']'
                return f'{{"predictions": {json_str}}}'
        
        return json_str

    def _extract_prediction_array_fallback(self, text: str) -> Optional[Dict]:
        """Fallback method to extract prediction arrays when JSON parsing fails completely"""
        if "anomaly_indices" in text:
            return None  # Positions must never be read as 0/1 labels

        # Look for patterns like [0, 1, 0, 1...] or similar
        array_patterns = [
            r'\[[01,\s]+\]',           # Standard array format
            r'\[.*?[01].*?\]',         # Array with numbers
            r'[01](?:,\s*[01])*\b',    # Comma-separated 0s and 1s
            r'[01]\s*[01]\s*[01]'      # Space-separated 0s and 1s
        ]
        
        for pattern in array_patterns:
            match = re.search(pattern, text)
            if match:
                array_str = match.group()
                
                # Clean the array string
                array_str = array_str.replace('\\n', ' ')
                array_str = array_str.replace('\n', ' ')
                array_str = re.sub(r'\s+', ' ', array_str)
                
                # Try to parse the array
                try:
                    # If it's not wrapped in brackets, add them
                    if not array_str.startswith('['):
                        array_str = '[' + array_str + ']'
                    
                    # Fix common issues
                    array_str = re.sub(r',\s*\]', ']', array_str)  # Remove trailing commas
                    array_str = re.sub(r'\.\.\.', '', array_str)   # Remove ellipsis
                    
                    # Parse the array
                    predictions = json.loads(array_str)
                    
                    # Validate it's a list of integers
                    if isinstance(predictions, list) and all(isinstance(x, int) for x in predictions):
                        return {"predictions": predictions}
                except (json.JSONDecodeError, ValueError):
                    continue
        
        # Last resort: extract all 0s and 1s from the text
        all_digits = re.findall(r'[01]', text)
        if len(all_digits) > 10:  # Minimum reasonable length
            predictions = [int(x) for x in all_digits[:2000]]  # Cap at 2000 to prevent memory issues
            return {"predictions": predictions}
        
        return None
    
    def _extract_predictions_from_json(self, json_data: Union[Dict, List], building_id: int, expected_length: int) -> Optional[List[int]]:
        """Extract predictions from parsed JSON data - NO MODIFICATIONS ALLOWED
        
        Handles both:
        - Direct list format: [0,0,1,0,...] (common from reasoning models)
        - Dict format with keys: {"building_X_status": [...], "status": [...], etc.}
        
        Tries multiple key patterns to find predictions:
        - building_{id}_status (standard format)
        - building_{id}
        - status
        - predictions
        """
        # Handle direct list response (common from DeepSeek and other reasoning models)
        if isinstance(json_data, list):
            self.logger.debug(f" _extract_predictions_from_json: Input is a direct list with {len(json_data)} items")
            cleaned_predictions = []
            for idx, item in enumerate(json_data):
                try:
                    if isinstance(item, (int, float)):
                        cleaned_predictions.append(1 if float(item) > 0.5 else 0)
                    else:
                        cleaned_predictions.append(1 if float(item) > 0.5 else 0)
                except (ValueError, TypeError) as e:
                    self.logger.debug(f" Skipped item at index {idx}: {item} ({e})")
                    continue
            
            if len(cleaned_predictions) == expected_length:
                self.logger.debug(f" Direct list matches expected length! Returning {len(cleaned_predictions)} predictions")
                return cleaned_predictions
            else:
                self.logger.debug(f" Direct list length mismatch: got {len(cleaned_predictions)}, expected {expected_length}")
                return None
        
        if not isinstance(json_data, dict):
            self.logger.debug(f" _extract_predictions_from_json: Input is not a dict or list ({type(json_data).__name__})")
            return None
        
        self.logger.debug(f" Looking for predictions in JSON with keys: {list(json_data.keys())}")
        
        # Try different key patterns
        key_patterns = [
            "anomaly_indices",
            f"building_{building_id}_status",
            f"building_{building_id}",
            "status",
            "predictions",
            f"building_{building_id}_predictions"
        ]
        
        for key in key_patterns:
            if key in json_data:
                value = json_data[key]
                self.logger.debug(f" Found key '{key}' with value type: {type(value).__name__}")

                if key == "anomaly_indices":
                    if not isinstance(value, list):
                        return None
                    if any(
                        isinstance(index, bool)
                        or not isinstance(index, int)
                        or index < 0
                        or index >= expected_length
                        for index in value
                    ):
                        self.logger.debug("Sparse anomaly indices contain invalid positions")
                        return None
                    predictions = [0] * expected_length
                    for index in set(value):
                        predictions[index] = 1
                    return predictions
                
                if isinstance(value, list):
                    self.logger.debug(f" List has {len(value)} items")
                    
                    # Validate and clean the list - NO LENGTH ADJUSTMENTS
                    cleaned_predictions = []
                    skipped_items = 0
                    for idx, item in enumerate(value):
                        try:
                            # Make sure item is a number before comparing
                            if isinstance(item, (int, float)):
                                pred_val = float(item)
                                cleaned_predictions.append(1 if pred_val > 0.5 else 0)
                            elif isinstance(item, dict):
                                # Handle case where item is a dict - look for numeric values
                                numeric_values = [v for v in item.values() if isinstance(v, (int, float))]
                                if numeric_values:
                                    pred_val = float(numeric_values[0])
                                    cleaned_predictions.append(1 if pred_val > 0.5 else 0)
                                else:
                                    cleaned_predictions.append(0)
                            else:
                                # Try to convert non-numeric types
                                pred_val = float(item)
                                cleaned_predictions.append(1 if pred_val > 0.5 else 0)
                        except (ValueError, TypeError) as e:
                            # If conversion fails, skip this item
                            skipped_items += 1
                            self.logger.debug(f" Skipped item at index {idx}: {item} ({e})")
                            continue
                    
                    if skipped_items > 0:
                        self.logger.debug(f" Skipped {skipped_items} non-numeric items")
                    
                    self.logger.debug(f" Cleaned predictions: {len(cleaned_predictions)} items (expected {expected_length})")
                    
                    # CRITICAL: Return predictions ONLY if they have the correct length
                    if len(cleaned_predictions) == expected_length:
                        self.logger.debug(f" Length matches! Returning predictions")
                        return cleaned_predictions
                    else:
                        # Length mismatch - log details and return None
                        self.logger.debug(f" Length mismatch: got {len(cleaned_predictions)}, expected {expected_length}")
                        self.logger.debug(f" Full list received: {cleaned_predictions}")
                        return None
        
        # If we get here, try to find any list of numbers in the JSON
        self.logger.debug(f" Standard keys not found, searching all keys for numeric lists")
        for key, value in json_data.items():
            if isinstance(value, list):
                numeric_values = [v for v in value if isinstance(v, (int, float))]
                self.logger.debug(f" Key '{key}' has list with {len(numeric_values)} numeric values")
                # Values outside 0 to 1 are readings, not labels
                if len(numeric_values) == expected_length and all(0 <= v <= 1 for v in numeric_values):
                    self.logger.debug(f" Found matching list under key '{key}'")
                    return [1 if float(v) > 0.5 else 0 for v in numeric_values]
        
        self.logger.debug(f" No valid predictions found in JSON")
        return None
    
    def create_response_object(self, building_id: int, predictions: List[int], 
                             expected_length: int, response_data: Dict) -> AnomalyDetectionResponse:
        """Create a validated response object - NO MODIFICATIONS TO PREDICTIONS"""
        # CRITICAL: Only proceed if predictions have correct length - NO PADDING OR TRUNCATION
        if len(predictions) != expected_length:
            raise ValueError(f"Prediction length {len(predictions)} does not match expected length {expected_length}. Predictions should not be modified.")
        
        # Create predictions dict
        predictions_dict = {
            building_id: AnomalyPrediction(
                building_id=building_id,
                status=predictions,
                timestamps=None
            )
        }
        
        # Create metadata
        metadata = LLMResponseMetadata(
            model_name=response_data.get('model_name', self.model_name),
            model_type=response_data.get('model_type', 'unknown'),
            prompt_tokens=response_data.get('prompt_tokens', 0),
            completion_tokens=response_data.get('completion_tokens', 0),
            total_tokens=response_data.get('total_tokens', 0),
            inference_time=response_data.get('inference_time', 0.0),
            generation_time=response_data.get('generation_time', 0.0),
            cost=response_data.get('cost', 0.0),
            success=response_data.get('success', True),
            error_type=response_data.get('error_type', None),
            error_message=response_data.get('error_message', None),
            raw_response=response_data.get('content', ''),
            knowledge_level=response_data.get('knowledge_level', 0),
            window_size=response_data.get('window_size', expected_length),
            experiment_id=response_data.get('experiment_id', f"{int(time.time())}_{building_id}"),
            retry_count=response_data.get('retry_count', 0),
            final_temperature=response_data.get('final_temperature', 0.0),
            dynamic_max_tokens_used=response_data.get('dynamic_max_tokens_used', None)
        )
        
        return AnomalyDetectionResponse(
            predictions=predictions_dict,
            metadata=metadata
        )

    def validate_dataset_format(self, data_dir: Path) -> Tuple[str, Path]:
        """
        Validate and detect dataset format (legacy or full_dataset)
        
        Args:
            data_dir: Directory containing dataset files
            
        Returns:
            Tuple of (format_type, data_path) where format_type is 'legacy' or 'full_dataset'
        """
        # Check for full_dataset format first
        full_dataset_dir = data_dir / "full_dataset"
        if full_dataset_dir.exists() and full_dataset_dir.is_dir():
            csv_files = list(full_dataset_dir.glob("*.csv"))
            if csv_files:
                self.logger.info(f" Detected full_dataset format at {full_dataset_dir}")
                self.logger.info(f"Found {len(csv_files)} CSV files in full_dataset directory")
                return "full_dataset", full_dataset_dir
        
        # Check for legacy format
        train_csv = data_dir / "train.csv"
        train_features_csv = data_dir / "train_features.csv"
        
        if train_csv.exists() and train_features_csv.exists():
            self.logger.info(f" Detected legacy dataset format with files: {train_csv}, {train_features_csv}")
            return "legacy", data_dir
        
        # No valid format found
        error_msg = (
            f"No valid dataset format found in {data_dir}. Expected either:\n"
            f"1. 'full_dataset/' directory with CSV files, or\n"
            f"2. 'train.csv' and 'train_features.csv' in {data_dir}"
        )
        self.logger.error(error_msg)
        raise FileNotFoundError(error_msg)


    def load_and_validate_data(self, data_dir: Path) -> pd.DataFrame:
        """
        Load and validate data according to the detected format with comprehensive checks
        
        Args:
            data_dir: Directory containing dataset files
            
        Returns:
            Validated pandas DataFrame with all required columns
        """
        format_type, data_path = self.validate_dataset_format(data_dir)
        self.logger.info(f"Loading data in {format_type} format from {data_path}")
        
        try:
            if format_type == "full_dataset":
                # Load the first CSV file found in full_dataset directory
                csv_files = sorted(data_path.glob("*.csv"), key=lambda x: x.stat().st_mtime, reverse=True)
                data_file = csv_files[0]
                self.logger.info(f"Loading full dataset from: {data_file}")
                
                # Read with explicit timestamp parsing
                df = pd.read_csv(data_file, parse_dates=['timestamp'], infer_datetime_format=True)
                
                # Standardize column names
                df.columns = [col.strip().lower() for col in df.columns]
                
                # Validate required columns
                required_columns = ['building_id', 'timestamp', 'meter_reading', 'anomaly']
                missing_columns = [col for col in required_columns if col not in df.columns]
                
                if missing_columns:
                    raise ValueError(f"Missing required columns in full dataset: {missing_columns}")
                
                self.logger.info(f" Successfully loaded full dataset with {len(df)} records and {len(df['building_id'].unique())} buildings")
                return self._validate_and_preprocess_data(df)
            
            else:  # legacy format
                self.logger.info(f"Loading legacy dataset: {data_path}/train.csv and {data_path}/train_features.csv")
                
                train_df = pd.read_csv(data_path / "train.csv")
                features_df = pd.read_csv(data_path / "train_features.csv")
                
                # Validate required columns in train.csv
                train_required = ['building_id', 'timestamp', 'meter_reading', 'anomaly']
                missing_train_cols = [col for col in train_required if col not in train_df.columns]
                
                if missing_train_cols:
                    raise ValueError(f"Missing required columns in train.csv: {missing_train_cols}")
                
                # Validate required columns in features.csv
                features_required = ['building_id', 'timestamp']
                missing_features_cols = [col for col in features_required if col not in features_df.columns]
                
                if missing_features_cols:
                    raise ValueError(f"Missing required columns in train_features.csv: {missing_features_cols}")
                
                # Merge datasets
                merged_df = pd.merge(train_df, features_df, on=['building_id', 'timestamp'], how='inner')
                
                # Parse timestamps
                merged_df['timestamp'] = pd.to_datetime(merged_df['timestamp'])
                
                # Sort by building_id and timestamp
                merged_df = merged_df.sort_values(['building_id', 'timestamp']).reset_index(drop=True)
                
                self.logger.info(f" Successfully loaded legacy dataset with {len(merged_df)} records and {len(merged_df['building_id'].unique())} buildings")
                return self._validate_and_preprocess_data(merged_df)
                
        except Exception as e:
            self.logger.error(f"Error loading and validating data: {str(e)}", exc_info=True)
            raise
    

    def _validate_and_preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Comprehensive data validation and preprocessing"""
        self.logger.info("Starting comprehensive data validation and preprocessing...")
        
        # 1. Basic structure validation
        if df.empty:
            raise ValueError("Dataset is empty after loading")
        
        # 2. Missing value checks for critical columns
        critical_columns = ['building_id', 'timestamp', 'meter_reading', 'anomaly']
        for col in critical_columns:
            missing_count = df[col].isnull().sum()
            if missing_count > 0:
                self.logger.error(f"Critical column '{col}' has {missing_count} missing values")
                raise ValueError(f"Critical column '{col}' has missing values")
        
        # 3. Data type validation
        type_validations = {
            'building_id': ['int64', 'int32'],
            'meter_reading': ['float64', 'float32', 'int64', 'int32'],
            'anomaly': ['int64', 'int32', 'bool']
        }
        
        for col, valid_types in type_validations.items():
            if col in df.columns and not any(pd.api.types.is_dtype_equal(df[col].dtype, t) for t in valid_types):
                self.logger.error(f"Column '{col}' has invalid data type: {df[col].dtype}, expected one of {valid_types}")
                raise ValueError(f"Column '{col}' has invalid data type")
        
        # 4. Timestamp validation
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            self.logger.error("Timestamp column is not datetime type")
            raise ValueError("Timestamp column must be datetime type")
        
        # 5. Anomaly value validation
        invalid_anomalies = df[~df['anomaly'].isin([0, 1])]
        if not invalid_anomalies.empty:
            self.logger.error(f"Found {len(invalid_anomalies)} invalid anomaly values (must be 0 or 1)")
            raise ValueError("Anomaly column must contain only 0 or 1 values")
        
        # 6. Meter reading validation
        negative_readings = df[df['meter_reading'] < 0]
        if not negative_readings.empty:
            self.logger.warning(f"Found {len(negative_readings)} negative meter readings. Setting to zero.")
            df.loc[df['meter_reading'] < 0, 'meter_reading'] = 0
        
        # 7. Log basic statistics
        total_buildings = len(df['building_id'].unique())
        total_records = len(df)
        anomaly_ratio = df['anomaly'].mean()
        
        self.logger.info(f" Data validation passed. Dataset contains {total_records:,} records from {total_buildings} buildings")
        self.logger.info(f" Global anomaly ratio: {anomaly_ratio:.4f}")
        self.logger.info(f" Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        
        return df



    def create_windowed_data(self, building_data: pd.DataFrame, window_size_hours: int, 
                       max_windows: Optional[int] = None) -> List[Dict]:
        """
        Create windowed data with proper timestamp handling and gap management
        
        Args:
            building_ Building-specific data
            window_size_hours: Window size in hours
            max_windows: Maximum number of windows to create (None for all)
            
        Returns:
            List of window dictionaries with readings, labels, timestamps, and raw data
        """
        windows = []
        
        # Get timestamp range
        start_time = building_data['timestamp'].min()
        end_time = building_data['timestamp'].max()
        
        # Calculate number of windows
        total_hours = int((end_time - start_time).total_seconds() / 3600)
        step_size = window_size_hours  # No overlap for simplicity
        
        self.logger.info(
            f"Creating windows for building {building_data['building_id'].iloc[0]}: "
            f"{total_hours} total hours, window size: {window_size_hours} hours, "
            f"step size: {step_size} hours"
        )
        
        created_windows = 0
        excluded_periods = []
        
        for i in range(0, total_hours - window_size_hours + 1, step_size):
            if max_windows and created_windows >= max_windows:
                break
                
            window_start = start_time + timedelta(hours=i)
            window_end = window_start + timedelta(hours=window_size_hours)
            
            # Get data for this window
            window_data = building_data[
                (building_data['timestamp'] >= window_start) & 
                (building_data['timestamp'] < window_end)
            ].copy()
            
            # Validate window has sufficient data
            if len(window_data) == window_size_hours:
                window_record = {
                    'readings': window_data['meter_reading'].tolist(),
                    'labels': window_data['anomaly'].tolist(),
                    'timestamps': window_data['timestamp'].tolist(),
                    'data': window_data  # Include all features for category extraction
                }
                windows.append(window_record)
                created_windows += 1
            else:
                # Track excluded periods due to insufficient data
                excluded_periods.append({
                    'start': window_start,
                    'end': window_end,
                    'expected_records': window_size_hours,
                    'actual_records': len(window_data),
                    'reason': 'insufficient_data'
                })
                self.logger.debug(f"Excluded window {window_start} to {window_end} due to insufficient data: {len(window_data)}/{window_size_hours} records")
        
        # Log excluded periods
        if excluded_periods:
            self.logger.warning(f"Excluded {len(excluded_periods)} time periods due to insufficient data")
            for period in excluded_periods[:5]:  # Log first 5 periods
                self.logger.debug(
                    f"Excluded: {period['start']} to {period['end']} - "
                    f"{period['actual_records']}/{period['expected_records']} records"
                )
            if len(excluded_periods) > 5:
                self.logger.debug(f"... and {len(excluded_periods) - 5} more excluded periods")
        
        self.logger.info(f" Created {created_windows} valid windows of size {window_size_hours} hours")
        return windows


    def _extract_numeric_value(self, value: Any) -> float:
        """Robustly extract numeric value from potentially nested structures"""
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
        elif isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                return 0.0
        elif isinstance(value, dict):
            # If it's a dict, try to find the first numeric value
            for v in value.values():
                if isinstance(v, (int, float, np.integer, np.floating)):
                    return float(v)
                elif isinstance(v, str):
                    try:
                        return float(v)
                    except ValueError:
                        continue
            return 0.0
        elif isinstance(value, (list, tuple)) and len(value) > 0:
            # If it's a list/tuple, take the first numeric value
            for item in value:
                if isinstance(item, (int, float, np.integer, np.floating)):
                    return float(item)
                elif isinstance(item, dict):
                    # Recursively check nested dict
                    return self._extract_numeric_value(item)
                elif isinstance(item, str):
                    try:
                        return float(item)
                    except ValueError:
                        continue
            return 0.0
        else:
            # Try to convert to float if possible
            try:
                return float(value)
            except (ValueError, TypeError):
                return 0.0

    def parse_response_with_pydantic(self, response_content: str, building_id: int, 
                                   expected_length: int) -> Dict[int, List[int]]:
        """Parse response and return a simple mapping of building_id -> prediction list.

        This wraps the robust parser and constructs a validated `AnomalyDetectionResponse`.
        If parsing or validation fails an empty dict is returned.
        """
        try:
            parsing_result = self.parse_response_robust(response_content, building_id, expected_length)
            if not parsing_result.success or not parsing_result.predictions:
                return {}

            # Build a minimal response_data for metadata
            response_data = {
                'content': response_content,
                'model_name': getattr(self, 'model_name', 'unknown'),
                'model_type': getattr(self, 'model_type', 'unknown'),
                'prompt_tokens': 0,
                'completion_tokens': 0,
                'total_tokens': 0,
                'inference_time': 0.0,
                'generation_time': 0.0,
                'success': True,
                'window_size': expected_length,
                'retry_count': 0,
            }

            # Create validated response object
            response_obj = self.create_response_object(building_id, parsing_result.predictions, expected_length, response_data)
            # Return simple mapping
            return {building_id: response_obj.predictions[building_id].status}

        except Exception as e:
            self.logger.error(f"parse_response_with_pydantic failed: {e}")
            return {}
