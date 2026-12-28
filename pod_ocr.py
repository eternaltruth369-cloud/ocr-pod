# render every page of /work/pdfs/*.pdf, OCR with PaddleOCR-VL via the vLLM server, save one json per page.
# Pages go to the OCR as soon as they are rendered, blank pages are never sent, WORKERS pipelines feed the one vLLM server,
# MAXH (env, default 2600) caps the rendered page height. Rendering uses the cores this pod is really allowed.
import fitz, os, glob, json, time, numpy as np, subprocess, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
MAXH = int(os.environ.get('MAXH', 2600))
WORKERS = int(os.environ.get('WORKERS', 3))      # tested 2026-12-29: 3 pipelines 21% faster than 1, same text
def cores():                                     # os.cpu_count() shows the whole host; the pod's share is in cgroup cpu.max
    for f, g in (('/sys/fs/cgroup/cpu.max', None), ('/sys/fs/cgroup/cpu/cpu.cfs_quota_us', '/sys/fs/cgroup/cpu/cpu.cfs_period_us')):
        try:
            q, p = open(f).read().split() if g is None else (open(f).read().strip(), open(g).read().strip())
            if q not in ('max', '-1'): return max(1, int(q) // int(p))
        except Exception: pass
    return len(os.sched_getaffinity(0))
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
def worker(q, done):
    from paddleocr import PaddleOCRVL
    pipe = PaddleOCRVL(vl_rec_backend='vllm-server', vl_rec_server_url='http://127.0.0.1:8118/v1')
    while (batch := q.get()) is not None:
        where = {o: (k, i) for o, k, i in batch}
        for res in pipe.predict(list(where)):
            k, i = where[res['input_path']]; res.save_to_json(f'/work/res/{k}/p{i+1:04d}.json')
        done.put(len(batch))
if __name__ == '__main__':
    t0 = time.time(); jobs = []
    for f in sorted(glob.glob('/work/pdfs/*.pdf')):
        k = os.path.basename(f)[:-4]; os.makedirs(f'/work/pages/{k}', exist_ok=True); os.makedirs(f'/work/res/{k}', exist_ok=True)
        jobs += [(f, i) for i in range(len(fitz.open(f)))]
    open('/work/files.txt', 'w').close()
    pp = subprocess.Popen(['python', '/work/pod_det.py'], stdout=open('/work/det.log', 'w'), stderr=subprocess.STDOUT)
    q, done = mp.Queue(), mp.Queue(); ws = [mp.Process(target=worker, args=(q, done)) for _ in range(WORKERS)]
    for w in ws: w.start()
    C = cores(); print('cores', C, 'workers', WORKERS, 'maxh', MAXH, 'pages', len(jobs), flush=True)
    sizes, todo, n, nb, last = {}, [], 0, 0, 0; fl = open('/work/files.txt', 'w'); t1 = time.time()
    def collect(block):
        global n, last
        try:
            while True:
                n += done.get(block, 5) if block else done.get_nowait()
                if n - last >= 500: last = n; print(n, 'pages OCRd', round(time.time() - t1), 's', flush=True)
                if block: return
        except Exception: return
    with ProcessPoolExecutor(C) as ex:
        for o, k, i, pr, ir, b in ex.map(render, jobs, chunksize=2):     # results arrive in order while rendering continues
            sizes[f'{k}/{i}'] = [pr, ir]
            if b: nb += 1; n += 1; continue
            todo.append((o, k, i)); fl.write(o + '\n'); fl.flush()
            if len(todo) >= 128: q.put(todo); todo = []      # big handovers keep many requests in flight at the server
            collect(False)
    print('rendered', len(jobs), 'pages in', round(time.time() - t0), 's,', nb, 'blank pages skipped', flush=True)
    fl.close(); open('/work/render.done', 'w').close()
    if todo: q.put(todo)
    for w in ws: q.put(None)
    while n < len(jobs) and any(w.is_alive() for w in ws): collect(True)
    while True:                                   # count anything still queued after the workers ended
        try: n += done.get_nowait()
        except Exception: break
    for w in ws: w.join()
    json.dump(sizes, open('/work/res/sizes.json', 'w'))
    print('VL_DONE', n, 'pages', round(time.time() - t1), 's', flush=True); pp.wait()
    print('ALL_DONE', n, 'pages', round(time.time() - t1), 's', flush=True)
