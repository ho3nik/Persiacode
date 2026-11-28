"""Batch-digitize the 12 MoA/AMGI watershed maps from the pptx into GeoJSON polygons.

Pipeline per map: detect map frame -> detect axis-label centroids and fit a
linear pixel->deg transform (labels read visually, hardcoded below) ->
segment the DEM fill (backgrounds are flat solid colors = high-frequency
quantized codes; the elevation ramp is a gradient = low-frequency) ->
pick the connected component anchored by the red dam marker -> vectorize,
simplify, and QA (area vs the map's stated Ha, dam-to-boundary distance).
"""
import numpy as np, json, os
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage import measure

MEDIA = 'pptx/ppt/media'

def dms(d, m, s=0): return d + m/60 + s/3600

CONFIG = [
 dict(img='image14.jpeg', fid='ws_01', name='Qetina',
      lon=[(39,0,50),(39,1,40),(39,2,30),(39,3,20)], lat=[(15,14,10),(15,13,20)],
      dam=(15.24,39.03), area=439.82),
 dict(img='image17.jpeg', fid='ws_02', name='Tsabra',
      lon=[(38,22,30),(38,23,20),(38,24,10),(38,25,0),(38,25,50),(38,26,40)],
      lat=[(16,44,10),(16,43,20),(16,42,30),(16,41,40)], dam=(16.70,38.44), area=2211.7),
 dict(img='image25.jpeg', fid='ws_03', name='Adi-Tekeliezan',
      lon=[(38,45,50),(38,46,40),(38,47,30),(38,48,20),(38,49,10)],
      lat=[(15,35,50),(15,35,0),(15,34,10),(15,33,20),(15,32,30)], dam=(15.58,38.78), area=None),
 dict(img='image23.jpeg', fid='ws_04', name='Elabered',
      lon=[(38,36,40),(38,37,30),(38,38,20),(38,39,10)],
      lat=[(15,44,10),(15,43,20),(15,42,30)], dam=(15.73,38.61), area=None),
 dict(img='image29.jpeg', fid='ws_05', name='Belta',
      lon=[(38,39,10),(38,40,0),(38,40,50),(38,41,40)],
      lat=[(15,50,50),(15,50,0),(15,49,10)], dam=(15.81,38.68), area=None),
 dict(img='image32.jpeg', fid='ws_06', name='Kieru',
      lon=[(37,5,50),(37,6,40),(37,7,30),(37,8,20),(37,9,10)],
      lat=[(15,37,30),(15,36,40),(15,35,50),(15,35,0),(15,34,10)], dam=(15.62,37.13), area=1317.31),
 dict(img='image35.jpeg', fid='ws_07', name='Ainebi',
      lon=[(37,21,40),(37,22,30),(37,23,20),(37,24,10),(37,25,0)],
      lat=[(14,42,30),(14,41,40),(14,40,50),(14,40,0)], dam=(14.71,37.40), area=1493.0),
 dict(img='image37.jpeg', fid='ws_08', name='Mehandus',
      lon=[(38,m,0) for m in range(14,22)], lat=[(14,m,0) for m in range(52,45,-1)],
      dam=(14.85,38.26), area=7011.69),
 dict(img='image40.jpeg', fid='ws_09', name='Emnihaili',
      lon=[(38,38,0),(38,41,30),(38,45,0),(38,48,30),(38,52,0),(38,55,30),(38,59,0)],
      lat=[(15,0,0),(14,56,30),(14,53,0),(14,49,30),(14,46,0)], dam=(14.82,38.83), area=None),
 dict(img='image20.jpeg', fid='ws_10', name='Teareshi',
      lon=[(38,47,20),(38,48,0),(38,48,40),(38,49,20),(38,50,0),(38,50,40),(38,51,20)],
      lat=[(15,29,20),(15,28,40),(15,28,0),(15,27,20),(15,26,40)], dam=(15.47,38.81), area=None),
 dict(img='image43.jpeg', fid='ws_11', name='Maimne',
      lon=[(38,30,0),(38,30,30),(38,31,0),(38,31,30),(38,32,0)],
      lat=[(14,34,0),(14,33,30),(14,33,0)], dam=None, area=None),  # label box is a copy-paste of Emnihaili's -> untrusted
 dict(img='image48.jpeg', fid='ws_12', name='Adi_Tsenaf',
      lon=[(38,53,20),(38,54,0)], lat=[(15,13,20),(15,12,40)], dam=(15.21,38.90), area=None),
]

def clusters1d(counts, gap, minpix=1):
    idx = np.where(counts >= minpix)[0]
    out = []
    if len(idx) == 0: return out
    s = p = idx[0]
    for i in idx[1:]:
        if i - p > gap: out.append((s, p)); s = i
        p = i
    out.append((s, p))
    return out

def centroid(counts, s, p):
    xs = np.arange(s, p+1); w = counts[s:p+1]
    return float((xs*w).sum()/w.sum())

def find_frame(a):
    """Return (left, right, top, bottom) of the main map frame.

    Left frame: thin dark vertical line in the left 12%. Top/bottom frames:
    rows whose contiguous dark run starting at the left frame extends ~across
    the map (interior features start dark at the frame column too, but hit
    light map background within a few pixels). The run ends give the right
    frame, immune to dark DEM fills inside the map.
    """
    h, w, _ = a.shape
    dark = a.mean(2) < 120
    colc = dark.sum(0)
    vc = clusters1d((colc > 0.6*h).astype(int)*colc, 4)
    lefts = [(s+p)/2 for s, p in vc if (s+p)/2 < 0.12*w]
    if not lefts: raise RuntimeError('left frame not found')
    L = int(max(lefts))
    # per row: first x > L+6 where 5 consecutive non-dark pixels occur
    allnd = ndi.uniform_filter1d((~dark).astype(float), 5, axis=1) >= 0.999
    run_end = np.full(h, w, int)
    seg = allnd[:, L+6:]
    hasend = seg.any(1)
    run_end[hasend] = L + 6 + np.argmax(seg[hasend], axis=1)
    good = (run_end > 0.7*w) & (run_end < 0.97*w)   # <0.97w rejects page-wide bands
    tops = np.where(good[:int(0.30*h)])[0]
    bots = np.where(good)[0]; bots = bots[bots > 0.5*h]
    if len(tops) == 0 or len(bots) == 0: raise RuntimeError('horizontal frame not found')
    T, B = int(tops.max()), int(bots.max())
    R = int(max(run_end[T], run_end[B]))   # max: one of the two runs may be broken by JPEG noise
    return L, R, T, B

def axis_fit(px, vals, name):
    """Least-squares deg = m*px + b with iterative worst-point trimming."""
    px, vals = np.array(px, float), np.array(vals, float)
    while True:
        m, b = np.polyfit(px, vals, 1)
        resid = np.abs((vals - b)/m - px)
        if resid.max() < 3.0 or len(px) <= 2: break
        k = np.argmax(resid)
        px, vals = np.delete(px, k), np.delete(vals, k)
    return m, b, resid.max()

def digitize(cfg):
    im = Image.open(os.path.join(MEDIA, cfg['img'])).convert('RGB')
    a = np.array(im).astype(int)
    h, w, _ = a.shape
    L, R, T, B = find_frame(a)

    dark = a.mean(2) < 110
    # bottom strip: longitude labels
    strip = dark[B+3:min(B+int(0.035*h), h), :]
    cc = strip.sum(0)
    cc[:max(L-15, 0)] = 0; cc[R-2:] = 0     # keep only the area under the map frame
    cl = [c for c in clusters1d(cc, int(0.010*w)) if cc[c[0]:c[1]+1].sum() >= 25]
    lon_px = [centroid(cc, s, p) for s, p in cl]
    # left strip: latitude labels (rotated text)
    stripL = dark[:, max(L-int(0.030*w), 0):L-2]
    rr = stripL.sum(1); rr[:T] = 0; rr[B:] = 0
    clv = clusters1d(rr, int(0.010*h))
    lat_px = [centroid(rr, s, p) for s, p in clv]

    lon_vals = [dms(*t) for t in cfg['lon']]
    lat_vals = [dms(*t) for t in cfg['lat']]
    if len(lon_px) != len(lon_vals) or len(lat_px) != len(lat_vals):
        raise RuntimeError(f"{cfg['name']}: label count mismatch lon {len(lon_px)}/{len(lon_vals)} lat {len(lat_px)}/{len(lat_vals)} px={lon_px}|{lat_px}")
    mx, bx, rx = axis_fit(lon_px, lon_vals, 'lon')
    my, by, ry = axis_fit(lat_px, lat_vals, 'lat')

    # --- segmentation inside the frame ---
    pan = (slice(T+3, B-2), slice(L+3, R-2))
    sub = a[pan]
    med = np.stack([ndi.median_filter(sub[:, :, i], 3) for i in range(3)], -1)
    q = (med // 16)
    codes = q[:, :, 0]*4096 + q[:, :, 1]*64 + q[:, :, 2]
    cnt = np.bincount(codes.ravel(), minlength=4096*16)
    N = codes.size
    # background = colors common in the panel's border ring: background zones
    # always touch the panel edges, the watershed fill never does. (A global
    # frequency rule misfires when a big watershed has a dominant ramp color.)
    H, W = codes.shape
    ring = np.zeros((H, W), bool); k = 25
    ring[:k, :] = ring[-k:, :] = True; ring[:, :k] = ring[:, -k:] = True
    rc = np.bincount(codes[ring], minlength=4096*16)
    bg_codes = np.where(rc > 0.02*ring.sum())[0]
    kill = np.zeros(4096*16, bool); kill[bg_codes] = True
    cand = ~kill[codes]
    # erase red annotation (dam markers + red label text): never part of the
    # fill, and bold red text survives the opening and can graft spikes on
    reddish = (sub[:, :, 0] > 165) & (sub[:, :, 1] < 95) & (sub[:, :, 2] < 95)   # bright red only — dark red-brown DEM ridges must survive
    cand &= ~ndi.binary_dilation(reddish, iterations=2)
    # darker red label text: erase red-family components that are text-shaped
    # (short + wide, or tiny); large blobs are DEM ridge browns — keep those
    broad = (sub[:, :, 0] > 100) & (sub[:, :, 0] > 1.6*sub[:, :, 1]) & (sub[:, :, 0] > 1.6*sub[:, :, 2])
    bl, bn = ndi.label(ndi.binary_dilation(broad, iterations=2))
    if bn:
        sizes_b = np.bincount(bl.ravel())
        for i, sl in enumerate(ndi.find_objects(bl), start=1):
            if sl is None: continue
            bh, bw = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if (bh < 0.05*H and bw > 2*bh) or sizes_b[i] < 400:
                cand[sl] &= (bl[sl] != i)
    # erase the bottom-left photo inset (dense non-background rectangle); it can
    # touch the watershed and merge with it
    reg = cand[int(0.5*H):, :int(0.5*W)]
    rowd = reg.mean(1)
    rcl = clusters1d((rowd > 0.6).astype(int)*100, 5, minpix=1)
    if rcl:
        r0, r1 = max(rcl, key=lambda c: rowd[c[0]:c[1]+1].sum())
        cold = reg[r0:r1+1].mean(0)
        ccl = clusters1d((cold > 0.6).astype(int)*100, 5, minpix=1)
        if ccl and (r1-r0) > 0.06*H:
            c0, c1 = max(ccl, key=lambda c: cold[c[0]:c[1]+1].sum())
            cand[int(0.5*H)+r0-6:int(0.5*H)+r1+7, max(c0-6, 0):c1+7] = False
    # kill thin linear structures FIRST (graticule lines, zone borders, roads,
    # text) — otherwise they form a lattice that fill_holes floods wholesale
    cand = ndi.binary_opening(cand, structure=np.ones((3, 3)))
    cand = ndi.binary_closing(cand, structure=np.ones((7, 7)))
    cand = ndi.binary_fill_holes(cand)
    cand = ndi.binary_opening(cand, structure=np.ones((5, 5)))
    lab, n = ndi.label(cand)
    if n == 0: raise RuntimeError(f"{cfg['name']}: no candidate components")
    sizes = np.bincount(lab.ravel()); sizes[0] = 0

    # red dam marker anchor
    red = (sub[:, :, 0] > 170) & (sub[:, :, 1] < 95) & (sub[:, :, 2] < 95)
    red = ndi.binary_dilation(red, iterations=8)
    best, bestscore = None, -1
    for i in range(1, n+1):
        if sizes[i] < 0.002*N: continue
        score = (red & (lab == i)).sum()
        if score > bestscore or (score == bestscore and best and sizes[i] > sizes[best]):
            best, bestscore = i, score
    if bestscore == 0:   # no red overlap anywhere -> largest component
        best = int(np.argmax(sizes))
    mask = ndi.binary_fill_holes(lab == best)

    # --- vectorize + georeference ---
    cont = max(measure.find_contours(mask.astype(float), 0.5), key=len)
    poly = measure.approximate_polygon(cont, tolerance=1.5)
    lon = mx*(poly[:, 1] + L + 3) + bx
    lat = my*(poly[:, 0] + T + 3) + by

    lat0 = lat.mean()
    x = (lon - lon.mean())*111320*np.cos(np.radians(lat0))
    y = (lat - lat.mean())*110570
    area_ha = 0.5*abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))/1e4

    dam_d = None
    if cfg['dam']:
        dla, dlo = cfg['dam']
        d = np.hypot((lon-dlo)*111320*np.cos(np.radians(lat0)), (lat-dla)*110570)
        dam_d = float(d.min())

    # QA overlay
    qa = im.copy(); dr = ImageDraw.Draw(qa)
    pix = [(c + L + 3, r + T + 3) for r, c in poly]
    dr.line(pix + [pix[0]], fill=(255, 0, 255), width=3)
    if cfg['dam']:
        dx, dy = (cfg['dam'][1]-bx)/mx, (cfg['dam'][0]-by)/my
        dr.ellipse([dx-6, dy-6, dx+6, dy+6], outline=(0, 0, 255), width=3)
    qa.save(f"qa_{cfg['fid']}_{cfg['name']}.png")

    coords = [[round(float(o), 6), round(float(t), 6)] for o, t in zip(lon, lat)]
    if coords[0] != coords[-1]: coords.append(coords[0])
    props = dict(field_id=cfg['fid'], name=cfg['name'],
                 source=f"digitized from MoA AMGI map ({cfg['img']}, deck 'Characterization of 12 Wds', Oct-Nov 2025)",
                 digitized_area_ha=round(area_ha, 1))
    if cfg['area']: props['map_area_ha'] = cfg['area']
    if cfg['dam']: props['dam_lat'], props['dam_lon'] = cfg['dam']
    feat = {"type": "Feature", "properties": props,
            "geometry": {"type": "Polygon", "coordinates": [coords]}}
    stated = f"{cfg['area']:.0f}" if cfg['area'] else "  — "
    damtxt = f"{dam_d:5.0f} m" if dam_d is not None else "    —"
    print(f"{cfg['fid']} {cfg['name']:<15} area {area_ha:7.1f} ha (map {stated:>6})  "
          f"dam->boundary {damtxt}  fit resid px: lon {rx:.1f} lat {ry:.1f}  verts {len(coords)}")
    return feat

feats, fails = [], []
for cfg in CONFIG:
    try:
        feats.append(digitize(cfg))
    except Exception as e:
        fails.append((cfg['name'], str(e)))
        print(f"{cfg['fid']} {cfg['name']:<15} FAILED: {e}")

out = {"type": "FeatureCollection", "features": feats}
with open('eritrea_watersheds_12.geojson', 'w') as f:
    json.dump(out, f)
print(f"\nwrote eritrea_watersheds_12.geojson with {len(feats)} features; {len(fails)} failures")
