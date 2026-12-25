# PP-OCRv5 line + word positions for every rendered page (runs alongside the VL job on the same GPU)
import json, os, time
from paddleocr import PaddleOCR
files = [l.strip() for l in open('/work/files.txt') if l.strip()]
ocr = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False, return_word_box=True)
t = time.time(); n = 0
for s in range(0, len(files), 200):
    for res in ocr.predict(files[s:s + 200]):
        p = res['input_path']; k = p.split('/')[-2]; b = os.path.basename(p)[:-4]
        res.save_to_json(f'/work/res/{k}/{b}_pp.json'); n += 1
    print(n, 'pages lines', round(time.time() - t), 's', flush=True)
print('PP_DONE', n, round(time.time() - t), 's', flush=True)
