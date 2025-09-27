#!/usr/bin/env python3
"""
Test Ollama connection and find the best reasoning model for 12GB VRAM
"""

import ollama
import json
from typing import List, Dict

OLLAMA_HOST = "http://192.168.0.225:11434"

def test_ollama_connection():
    """Test connection to Ollama server"""
    client = ollama.Client(host=OLLAMA_HOST)
    try:
        models = client.list()
        print(f"✓ Connected to Ollama at {OLLAMA_HOST}")
        return client, models
    except Exception as e:
        print(f"✗ Failed to connect to Ollama: {e}")
        return None, None

def get_reasoning_models(models_list) -> List[Dict]:
    """Filter for reasoning-capable models that fit in 12GB VRAM"""

    # Models known to be good for reasoning within ~12GB VRAM
    preferred_models = [
        "llama3.1:8b",
        "llama3.2:latest",
        "mistral:7b",
        "qwen2.5:7b",
        "gemma2:9b",
        "phi3:medium",  # 14B but often fits with 4-bit quant
        "deepseek-coder-v2:16b",
    ]

    if not models_list:
        return [{'name': m, 'size_gb': 0} for m in preferred_models]

    available = []
    # Handle the models_list structure from ollama
    if hasattr(models_list, 'models'):
        models_data = models_list.models
    else:
        models_data = models_list if isinstance(models_list, list) else []

    for model in models_data:
        # Access attributes properly
        if hasattr(model, 'model'):
            model_name = model.model
        else:
            continue

        if hasattr(model, 'size'):
            size_gb = model.size / (1024**3)  # Convert to GB
        else:
            size_gb = 0

        # Check if it's a reasoning model and fits in memory
        if size_gb < 10 or size_gb == 0:  # Leave some headroom or unknown size
            available.append({
                'name': model_name,
                'size_gb': round(size_gb, 2)
            })

    if not available:
        return [{'name': m, 'size_gb': 0} for m in preferred_models[:3]]

    return available

def test_reasoning_capability(client, model_name: str) -> bool:
    """Quick test of model's structured reasoning ability"""

    test_prompt = """Given the following variables and their relationships, identify the causal structure:

Variables: Smoking, Cancer, X-ray, Dyspnea
Relationships:
- Smoking may cause Cancer
- Cancer may cause positive X-ray
- Cancer may cause Dyspnea

Output a JSON list of directed edges like: [["parent", "child"], ...]
Only output the JSON, no explanation."""

    try:
        response = client.generate(
            model=model_name,
            prompt=test_prompt,
            options={"temperature": 0.1}
        )

        # Try to parse as JSON
        result = response['response'].strip()
        # Extract JSON if wrapped in markdown
        if "```" in result:
            result = result.split("```")[1].replace("json", "").strip()

        edges = json.loads(result)
        expected = [["Smoking", "Cancer"], ["Cancer", "X-ray"], ["Cancer", "Dyspnea"]]

        # Check if model understood the task
        if isinstance(edges, list) and len(edges) > 0:
            print(f"  ✓ {model_name}: Structured output working")
            print(f"    Output: {edges}")
            return True
    except Exception as e:
        print(f"  ✗ {model_name}: Failed - {e}")
        return False

    return False

def main():
    print("Testing Ollama Setup for LLM-Bayes Project")
    print("=" * 50)

    client, models = test_ollama_connection()
    if not client:
        print("\nPlease ensure Ollama is running at 192.168.0.225:11434")
        return

    print("\nAvailable models:")
    available = get_reasoning_models(models)

    if not available:
        print("No models found. Suggesting models to install:")
        print("Run on the Ollama server:")
        print("  ollama pull llama3.2")
        print("  ollama pull qwen2.5:7b")
        print("  ollama pull gemma2:9b")
        return

    for model in available:
        print(f"  - {model['name']} ({model['size_gb']} GB)")

    print("\nTesting reasoning capabilities...")
    best_model = None

    # Test each model
    for model in available[:3]:  # Test top 3 to save time
        if test_reasoning_capability(client, model['name']):
            best_model = model['name']
            break

    if best_model:
        print(f"\n✓ Recommended model: {best_model}")
        print(f"\nTo use in code:")
        print(f'  client = ollama.Client(host="{OLLAMA_HOST}")')
        print(f'  response = client.generate(model="{best_model}", prompt=...)')
    else:
        print("\n⚠ No suitable reasoning model found. Please install one of:")
        print("  - llama3.2 (best for structured tasks)")
        print("  - qwen2.5:7b (good reasoning)")
        print("  - gemma2:9b (strong on logic)")

if __name__ == "__main__":
    main()