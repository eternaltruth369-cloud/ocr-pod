FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04
LABEL org.opencontainers.image.source="https://github.com/eternaltruth369-cloud/ocr-pod"
# everything the OCR pods need, preinstalled: PaddlePaddle GPU, PaddleOCR (VL + PP-OCRv5), vLLM, PyMuPDF, models
RUN for t in 1 2 3; do pip install --no-cache-dir --retries 10 --timeout 60 paddlepaddle-gpu==3.2.1 \
      -i https://www.paddlepaddle.org.cn/packages/stable/cu126/ && break; done \
 && pip install --no-cache-dir "paddleocr[doc-parser]==3.8.0" pymupdf \
 && paddleocr install_genai_server_deps vllm \
 && pip cache purge || true
# download the models into the image. There is no GPU here, so point paddle at CUDA's stub driver just for this step.
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 && \
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LD_LIBRARY_PATH && \
    (python -c "from paddleocr import PaddleOCRVL; PaddleOCRVL(device='cpu')" || true) && \
    (python -c "from paddleocr import TextDetection; TextDetection(device='cpu')" || true) && \
    rm -f /usr/local/cuda/lib64/stubs/libcuda.so.1 && \
    ls /root/.paddlex/official_models && test -d /root/.paddlex/official_models/PaddleOCR-VL-1.8
COPY pod_ocr.py pod_det.py start_server.sh /work/
RUN chmod +x /work/start_server.sh
