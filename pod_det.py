# line positions only (PP-OCR text detection). Follows /work/files.txt as pages are rendered, until /work/render.done.
import json, os, time
from paddleocr import TextDetection
det = TextDetection(); t = time.time(); n = 0; done = 0
def go(files):
    global n
    for res in det.predict(files, batch_size=1):
        p = res['input_path']; k = p.split('/')[-2]; b = os.path.basename(p)[:-4]
        json.dump({'dt_polys': [[[int(x), int(y)] for x, y in poly] for poly in res['dt_polys']], 'dt_scores': [round(float(s), 3) for s in res['dt_scores']]},
                  open(f'/work/res/{k}/{b}_lines.json', 'w')); n += 1
while True:
    fin = os.path.exists('/work/render.done')                       # check before reading, so no page is missed
    lines = open('/work/files.txt').read().split('\n')[:-1] if os.path.exists('/work/files.txt') else []   # only complete lines
    new = [l for l in lines[done:] if l]; done += len(new)
    for s in range(0, len(new), 64):
        go(new[s:s + 64])
        if n % 640 < 64: print(n, 'pages lines', round(time.time() - t), 's', flush=True)
    if fin and not new: break
    if not new: time.sleep(2)
print('PP_DONE', n, round(time.time() - t), 's', flush=True)
