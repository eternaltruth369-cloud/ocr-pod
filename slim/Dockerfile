# Bare-bones OCR pod: only what the job runs. Same program versions as the old image (pinned by its pip freeze).
# No CUDA toolkit: the GPU libraries come as pip packages, the driver comes from the GPU machine.
FROM python:3.11-slim-bookworm
LABEL org.opencontainers.image.source="https://github.com/eternaltruth369-cloud/ocr-pod"
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# system bits: ssh (how we drive the pod), curl+tar (fetch the books), gcc (vLLM/Triton compile small GPU kernels at start),
# libgl/glib/gomp (OpenCV and Paddle need them), runpodctl (the kill-switch deletes the pod with it)
RUN apt-get update && apt-get install -y --no-install-recommends openssh-server curl ca-certificates gcc libc6-dev \
        libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/* /usr/share/doc /usr/share/man \
 && curl -fsSL -o /usr/bin/runpodctl https://github.com/runpod/runpodctl/releases/latest/download/runpodctl-linux-amd64 \
 && chmod +x /usr/bin/runpodctl && runpodctl --version
COPY freeze.txt /tmp/c.txt
# each big program in its own layer so machines download them side by side; constraints keep every version identical
RUN pip install -c /tmp/c.txt $(grep -iE '^nvidia-(cublas|cudnn|cufft|cusparse|cusparselt|nccl|cusolver)-' /tmp/c.txt | cut -d= -f1) && rm -rf /root/.cache
RUN pip install -c /tmp/c.txt torch torchvision && rm -rf /root/.cache
RUN pip install -c /tmp/c.txt vllm && rm -rf /root/.cache
# Paddle pins older GPU libraries than vLLM's; the old image ended up with vLLM's newer ones and Paddle ran fine on them,
# so install Paddle without letting it swap them, then its few other needs
RUN pip install --no-deps paddlepaddle-gpu==3.2.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/ \
 && pip install -c /tmp/c.txt opt_einsum httpx protobuf Pillow networkx safetensors typing_extensions numpy && rm -rf /root/.cache
RUN pip install -c /tmp/c.txt "paddleocr[doc-parser]" pymupdf && rm -rf /root/.cache \
 && which paddlex_genai_server
# the three models, copied byte-for-byte out of the old image (no download, no change)
COPY official_models /root/.paddlex/official_models
RUN rm /tmp/c.txt
COPY pod_ocr.py pod_det.py start_server.sh /work/
COPY slim/start.sh /start.sh
RUN chmod +x /work/start_server.sh /start.sh
CMD ["/start.sh"]
