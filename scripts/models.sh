#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# Ollama models shared by the experiment scripts. Source this file; do not run it.
# Keep it in step with energy_anomaly_detection/models/api_models.py.

TEXT_MODELS=("qwen3.8:latest" "gemma4:12b" "llama3.1:8b" "llama3:8b")
REASONING_MODELS=("qwen3.8:latest" "gpt-oss:20b" "deepseek-r1:32b")
MULTIMODAL_MODELS=("qwen3.8:latest" "gemma4:12b" "qwen3-vl:8b")
LIGHTWEIGHT_MODELS=("gemma4:e2b" "gemma4:e4b" "llama3.2:3b")
LARGE_MODELS=("qwen4:35b-a3b" "gemma4:26b")

# Every model once, in the order above
ALL_MODELS=()
for model in "${TEXT_MODELS[@]}" "${REASONING_MODELS[@]}" "${MULTIMODAL_MODELS[@]}" \
             "${LIGHTWEIGHT_MODELS[@]}" "${LARGE_MODELS[@]}"; do
    [[ " ${ALL_MODELS[*]} " == *" $model "* ]] || ALL_MODELS+=("$model")
done
unset model
