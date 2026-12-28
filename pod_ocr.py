# render every page of /work/pdfs/*.pdf, OCR with PaddleOCR-VL via the vLLM server, save one json per page.
# Pages go to the GPU as soon as they are rendered (no waiting for the whole render), blank pages are not sent at all,
# MAXH (env, default 2600) caps the rendered page height.
import fitz, os, glob, json, time, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
MAXH = int(os.environ.get('MAXH', 2600))
def blank(pix):
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)[::8, ::8].astype(np.int16)
    paper = np.median(a)
    return a.std() < 6 or (a < paper - 40).mean() < 0.001        # one flat tone, or (almost) no ink on the paper
def render(a):
    f, i = a; k = os.path.basename(f)[:-4]; d = fitz.open(f); pg = d[i]
    ims = pg.get_images(full=True); big = max(ims, key=lambda x: x[2] * x[3]) if ims else None
    H = min(big[3], MAXH) if big else MAXH; H = max(H, min(1200, MAXH)); z = H / pg.rect.height
    pix = pg.get_pixmap(matrix=fitz.Matrix(z, z), colorspace=fitz.csGRAY, annots=False)
    o = f'/work/pages/{k}/p{i+1:04d}.png'; b = blank(pix)
    if b:                                                          # nothing to read: empty result, no GPU time
        json.dump({'parsing_res_list': []}, open(f'/work/res/{k}/p{i+1:04d}.json', 'w'))
        json.dump({'dt_polys': [], 'dt_scores': []}, open(f'/work/res/{k}/p{i+1:04d}_lines.json', 'w'))
    else: pix.save(o)
    return o, k, i, [pg.rect.width, pg.rect.height], [pix.width, pix.height], b
if __name__ == '__main__':
    t0 = time.time(); jobs = []
    for f in sorted(glob.glob('/work/pdfs/*.pdf')):
        k = os.path.basename(f)[:-4]; os.makedirs(f'/work/pages/{k}', exist_ok=True); os.makedirs(f'/work/res/{k}', exist_ok=True)
        jobs += [(f, i) for i in range(len(fitz.open(f)))]
    import subprocess
    pp = subprocess.Popen(['python', '/work/pod_det.py'], stdout=open('/work/det.log', 'w'), stderr=subprocess.STDOUT)
    from paddleocr import PaddleOCRVL
    pipe = PaddleOCRVL(vl_rec_backend='vllm-server', vl_rec_server_url='http://127.0.0.1:8118/v1')
    sizes, meta, todo, n, nb = {}, {}, [], 0, 0; fl = open('/work/files.txt', 'w'); t1 = time.time()
    def run(batch):
        global n
        for res in pipe.predict(batch):
            k, i = meta[res['input_path']]; res.save_to_json(f'/work/res/{k}/p{i+1:04d}.json'); n += 1
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        for o, k, i, pr, ir, b in ex.map(render, jobs, chunksize=2):          # results arrive in order while rendering continues
            sizes[f'{k}/{i}'] = [pr, ir]
            if b: nb += 1; n += 1; continue
            meta[o] = (k, i); todo.append(o); fl.write(o + '\n'); fl.flush()
            if len(todo) >= 64:
                run(todo); todo = []
                if n % 500 < 64: print(n, 'pages OCRd', round(time.time() - t1), 's', flush=True)
        print('rendered', len(jobs), 'pages in', round(time.time() - t0), 's,', nb, 'blank pages skipped', flush=True)
    fl.close(); open('/work/render.done', 'w').close()
    if todo: run(todo)
    json.dump(sizes, open('/work/res/sizes.json', 'w'))
    print('VL_DONE', n, 'pages', round(time.time() - t1), 's', flush=True); pp.wait()
    print('ALL_DONE', n, 'pages', round(time.time() - t1), 's', flush=True)
