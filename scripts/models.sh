#!/bin/bash
# Author: Ganesh | Edge Intelligence Lab, IISc
# Ollama models shared by the experiment scripts. Source this file; do not run it.
# Keep it in step with energy_anomaly_detection/models/api_models.py.

TEXT_MODELS=("qwen3.8:latest" "gemma4:12b" "llama3.1:8b" "llama3:8b")
REASONING_MODELS=("qwen3.8:latest" "gpt-oss:20b" "deepseek-r1:32b")
MULTIMODAL_MODELS=("qwen3.8:latest" "gemma4:12b" "qwen3-vl:8b")
LIGHTWEIGHT_MODELS=("gemma4:e2b" "gemma4:e4b" "llama3.2:3b")
# 15-25 GB downloads, for a GPU with 32 GB. qwen4:35b-a3b (37 GB) does not fit.
LARGE_MODELS=("qwen3.6:35b-a3b" "gemma4:26b" "gemma4:31b" "muse-glimmer-1.5:30b"
              "inkling-2-mini:26b-a5b" "nemotron-3-nano:30b" "glm-4.7-flash:latest" "mistral-small3.2:24b")

# Every model once, in the order above
ALL_MODELS=()
for model in "${TEXT_MODELS[@]}" "${REASONING_MODELS[@]}" "${MULTIMODAL_MODELS[@]}" \
             "${LIGHTWEIGHT_MODELS[@]}" "${LARGE_MODELS[@]}"; do
    [[ " ${ALL_MODELS[*]} " == *" $model "* ]] || ALL_MODELS+=("$model")
done
unset model
