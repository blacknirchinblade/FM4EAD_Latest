#!/usr/bin/env python3
"""
Quick Model Testing Script
===========================
Tests each model provider with a simple prompt to verify connectivity.
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import sys
import os
from pathlib import Path
from dotenv import load_dotenv
from rich.table import Table
import time

# Load environment variables
load_dotenv()

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from energy_anomaly_detection import palette
from energy_anomaly_detection.models.ollama_models import OllamaModel
from energy_anomaly_detection.models.api_models import APIModel

console = palette.Console()

# Simple test prompt
TEST_PROMPT = """You are an anomaly detection system. Respond with exactly this JSON:
{"anomaly": false, "confidence": 0.95, "reasoning": "Test response"}
Only output the JSON, nothing else."""


def test_model(provider: str, model_name: str, api_key: str = None) -> dict:
    """Test a single model with a simple prompt."""
    result = {
        'provider': provider,
        'model': model_name,
        'status': ' Failed',
        'response_time': None,
        'error': None
    }
    
    try:
        start_time = time.time()
        
        if provider == 'ollama':
            model = OllamaModel(model_name)
        else:
            model = APIModel(model_name, provider=provider, api_key=api_key)
        
        # Use generate_response method (returns dict with 'content' key)
        response = model.generate_response(TEST_PROMPT)
        elapsed = time.time() - start_time
        
        content = response.get('content', '') if isinstance(response, dict) else str(response)
        
        if content and len(content) > 0:
            result['status'] = ' Working'
            result['response_time'] = f"{elapsed:.2f}s"
            result['response_preview'] = content[:100] + "..." if len(content) > 100 else content
        else:
            result['status'] = ' Empty'
            result['error'] = 'Empty response'
            
    except Exception as e:
        result['status'] = ' Failed'
        result['error'] = str(e)[:80]
    
    return result


def main():
    console.print("\n[bold cyan]═══════════════════════════════════════════════════════════════[/bold cyan]")
    console.print("[bold cyan]              QUICK MODEL CONNECTIVITY TEST                     [/bold cyan]")
    console.print("[bold cyan]═══════════════════════════════════════════════════════════════[/bold cyan]\n")
    
    # Get API keys
    openrouter_key = os.getenv('OPENROUTER_API_KEY', '').strip().strip('"')
    gemini_key = os.getenv('GEMINI_API_KEY', '').strip().strip('"')
    
    # Models to test (comprehensive list)
    test_configs = [
        # =========== OLLAMA TESTS ===========
        # Text models
        ('ollama', 'mistral:7b', None),
        ('ollama', 'qwen2.5:14b', None),
        ('ollama', 'granite3.3:latest', None),
        ('ollama', 'phi3:14b', None),
        ('ollama', 'gemma3:27b', None),
        ('ollama', 'qwen2.5:32b', None),
        ('ollama', 'llava:34b', None),
        # Multimodal
        ('ollama', 'qwen2.5vl:32b', None),
        ('ollama', 'llama3.2-vision:11b', None),
        ('ollama', 'qwen3-vl:30b', None),
        ('ollama', 'qwen3-vl:32b', None),
        ('ollama', 'llama3.2-vision:latest', None),
        # MoE/Reasoning
        ('ollama', 'deepseek-r1:14b', None),
        ('ollama', 'phi4-reasoning:14b', None),
        ('ollama', 'deepseek-r1:32b', None),
        
        # =========== OPENROUTER TESTS ===========
        # Text
        ('openrouter', 'meta-llama/llama-3.1-405b-instruct:free', openrouter_key),
        # Multimodal
        ('openrouter', 'allenai/molmo-2-8b:free', openrouter_key),
        ('openrouter', 'nvidia/nemotron-nano-12b-v2-vl:free', openrouter_key),
        ('openrouter', 'mistralai/mistral-small-3.1-24b-instruct:free', openrouter_key),
        ('openrouter', 'google/gemma-3-12b-it:free', openrouter_key),
        ('openrouter', 'google/gemma-3-27b-it:free', openrouter_key),
        ('openrouter', 'google/gemini-2.0-flash-exp:free', openrouter_key),
        ('openrouter', 'qwen/qwen-2.5-vl-7b-instruct:free', openrouter_key),
        # MoE/Reasoning
        ('openrouter', 'xiaomi/mimo-v2-flash:free', openrouter_key),
        ('openrouter', 'nvidia/nemotron-3-nano-30b-a3b:free', openrouter_key),
        ('openrouter', 'arcee-ai/trinity-mini:free', openrouter_key),
        ('openrouter', 'qwen/qwen3-next-80b-a3b-instruct:free', openrouter_key),
        ('openrouter', 'nvidia/nemotron-nano-9b-v2:free', openrouter_key),
        ('openrouter', 'openai/gpt-oss-120b:free', openrouter_key),
        ('openrouter', 'openai/gpt-oss-20b:free', openrouter_key),
        ('openrouter', 'z-ai/glm-4.5-air:free', openrouter_key),
        ('openrouter', 'tngtech/deepseek-r1t2-chimera:free', openrouter_key),
        ('openrouter', 'deepseek/deepseek-r1-0528:free', openrouter_key),
        ('openrouter', 'tngtech/deepseek-r1t-chimera:free', openrouter_key),
        
        # =========== GEMINI TESTS ===========
        ('gemini', 'gemini-3-flash-preview', gemini_key),
    ]
    
    results = []
    
    for provider, model, api_key in test_configs:
        console.print(f"[yellow]Testing[/yellow] {provider}/{model}...", end=" ")
        result = test_model(provider, model, api_key)
        results.append(result)
        
        if result['status'].startswith(''):
            console.print(f"[green]{result['status']}[/green] ({result['response_time']})")
        else:
            console.print(f"[red]{result['status']}[/red] - {result.get('error', 'Unknown error')}")
    
    # Summary table
    console.print("\n")
    table = Table(title="Model Test Results Summary")
    table.add_column("Provider", style="cyan")
    table.add_column("Model", style="white")
    table.add_column("Status", style="bold")
    table.add_column("Time", style="green")
    table.add_column("Error", style="red")
    
    for r in results:
        table.add_row(
            r['provider'],
            r['model'],
            r['status'],
            r['response_time'] or '-',
            r.get('error', '-') or '-'
        )
    
    console.print(table)
    
    # Count results
    working = sum(1 for r in results if r['status'].startswith(''))
    console.print(f"\n[bold]Summary:[/bold] {working}/{len(results)} models working\n")


if __name__ == "__main__":
    main()
