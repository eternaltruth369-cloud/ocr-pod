#!/bin/bash
cd /work && setsid nohup paddlex_genai_server --model_name PaddleOCR-VL-1.8-0.9B --model_dir /root/.paddlex/official_models/PaddleOCR-VL-1.8 --backend vllm --port 8118 > /work/server.log 2>&1 < /dev/null & disown
