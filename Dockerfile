FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04
# everything the OCR pods need, preinstalled: PaddlePaddle GPU, PaddleOCR (VL + PP-OCRv5), vLLM, PyMuPDF, models
RUN for t in 1 2 3; do pip install --no-cache-dir --retries 10 --timeout 60 paddlepaddle-gpu==3.2.1 \
      -i https://www.paddlepaddle.org.cn/packages/stable/cu126/ && break; done \
 && pip install --no-cache-dir "paddleocr[doc-parser]==3.8.0" pymupdf \
 && paddleocr install_genai_server_deps vllm \
 && pip cache purge || true
# download the models into the image (construction may fail without a GPU; the files are fetched first)
RUN python -c "from paddleocr import PaddleOCRVL; PaddleOCRVL()" ; \
    python -c "from paddleocr import PaddleOCR; PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False)" ; \
    ls /root/.paddlex/official_models
COPY pod_ocr.py pod_pp.py start_server.sh /work/
RUN chmod +x /work/start_server.sh
