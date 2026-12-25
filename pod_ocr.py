# render every page of /work/pdfs/*.pdf, OCR with PaddleOCR-VL via the vLLM server, save one json per page
import fitz, os, glob, json, time, sys
from concurrent.futures import ProcessPoolExecutor
def render(a):
    f, i = a; k = os.path.basename(f)[:-4]; d = fitz.open(f); pg = d[i]
    ims = pg.get_images(full=True); big = max(ims, key=lambda x: x[2] * x[3]) if ims else None
    H = min(big[3], 2600) if big else 2600; H = max(H, 1200); z = H / pg.rect.height
    pix = pg.get_pixmap(matrix=fitz.Matrix(z, z), colorspace=fitz.csGRAY, annots=False)
    o = f'/work/pages/{k}/p{i+1:04d}.png'; pix.save(o)
    return o, k, i, [pg.rect.width, pg.rect.height], [pix.width, pix.height]
if __name__ == '__main__':
    t0 = time.time(); jobs = []
    for f in sorted(glob.glob('/work/pdfs/*.pdf')):
        k = os.path.basename(f)[:-4]; os.makedirs(f'/work/pages/{k}', exist_ok=True); os.makedirs(f'/work/res/{k}', exist_ok=True)
        jobs += [(f, i) for i in range(len(fitz.open(f)))]
    with ProcessPoolExecutor(96) as ex: info = list(ex.map(render, jobs, chunksize=4))
    meta = {o: (k, i, pr, ir) for o, k, i, pr, ir in info}
    json.dump({f'{k}/{i}': [pr, ir] for o, (k, i, pr, ir) in meta.items()}, open('/work/res/sizes.json', 'w'))
    print('rendered', len(info), 'pages in', round(time.time() - t0), 's', flush=True)
    open('/work/files.txt', 'w').write('\n'.join(o for o, *_ in info))
    import subprocess; pp = subprocess.Popen(['python', '/work/pod_det.py'], stdout=open('/work/det.log', 'w'), stderr=subprocess.STDOUT)
    from paddleocr import PaddleOCRVL
    pipe = PaddleOCRVL(vl_rec_backend='vllm-server', vl_rec_server_url='http://127.0.0.1:8118/v1')
    files = [o for o, *_ in info]; t1 = time.time(); n = 0
    for s in range(0, len(files), 500):
        for res in pipe.predict(files[s:s + 500]):
            k, i, pr, ir = meta[res['input_path']]
            res.save_to_json(f'/work/res/{k}/p{i+1:04d}.json'); n += 1
        print(n, 'pages OCRd', round(time.time() - t1), 's', flush=True)
    print('VL_DONE', n, 'pages', round(time.time() - t1), 's', flush=True); pp.wait()
    print('ALL_DONE', n, 'pages', round(time.time() - t1), 's', flush=True)
