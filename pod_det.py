# line positions only (PP-OCR text detection), for every rendered page that has no _pp.json yet
import json, os, time
from paddleocr import TextDetection
files = [l.strip() for l in open('/work/files.txt') if l.strip()]
files = [f for f in files if not os.path.exists(f"/work/res/{f.split('/')[-2]}/{os.path.basename(f)[:-4]}_pp.json")]
det = TextDetection(); t = time.time(); n = 0
for s in range(0, len(files), 64):
    for res in det.predict(files[s:s + 64], batch_size=1):
        p = res['input_path']; k = p.split('/')[-2]; b = os.path.basename(p)[:-4]
        json.dump({'dt_polys': [[[int(x), int(y)] for x, y in poly] for poly in res['dt_polys']], 'dt_scores': [round(float(s), 3) for s in res['dt_scores']]},
                  open(f'/work/res/{k}/{b}_lines.json', 'w')); n += 1
    if n % 640 < 64: print(n, 'pages lines', round(time.time() - t), 's', flush=True)
print('PP_DONE', n, round(time.time() - t), 's', flush=True)
