"""
Forest Watch - live deforestation analysis API
------------------------------------------------
POST /analyze  {"west": .., "south": .., "east": .., "north": ..}
  -> cleared-area polygons (GeoJSON) + stats (hectares, CO2, agreement with Hansen)

How it works:
  1. Earth Engine builds 2019 and 2024 Sentinel-2 yearly composites for the box
  2. A 3-model U-Net ensemble predicts forest / tree-cover loss
  3. Cleared pixels become polygons with area in hectares
  4. NASA GEDI forest biomass near the box gives a CO2 estimate

Built to fit a small free server (512 MB RAM): the image is processed in small tiles.

Environment variables (set on the hosting service, never in the code):
  EE_KEY      the full text of the Earth Engine service-account JSON key
  EE_PROJECT  (optional) Cloud project id, default forest-watch-517713
"""

import gc
import json
import math
import os
import threading
import time
from collections import defaultdict, deque
from functools import lru_cache

import ee
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pyproj import Transformer
from rasterio.features import shapes, sieve
from rasterio.transform import Affine
from shapely.geometry import mapping, shape
from shapely.ops import transform as shp_transform

# ======================= SETTINGS =======================
MAX_KM = 5                           # biggest box side allowed (km) - keeps the free server fast
MIN_KM = 0.5                         # smallest box side allowed (km)
YEARS = (2019, 2024)                 # same years the model was trained on
BANDS = ['B2', 'B3', 'B4', 'B8']
HANSEN = 'UMD/hansen/global_forest_change_2025_v1_13'
GEDI = 'LARSE/GEDI/GEDI04_B_002'
CO2_PER_T_BIOMASS = 0.47 * 44 / 12   # carbon fraction x (CO2 / C)
TILE, OVERLAP = 256, 32              # model runs on 256 x 256 pieces to save memory
MAX_REQUESTS_PER_HOUR = 20           # per visitor, protects the free quota
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
torch.set_num_threads(1)

# ======================= EARTH ENGINE LOGIN =======================
_key_text = os.environ.get('EE_KEY')
if not _key_text:
    raise RuntimeError('EE_KEY is missing. Add it as an environment variable on the server.')
_email = json.loads(_key_text)['client_email']
ee.Initialize(ee.ServiceAccountCredentials(_email, key_data=_key_text),
              project=os.environ.get('EE_PROJECT', 'forest-watch-517713'))
del _key_text


# ======================= MODEL (same U-Net as training) =======================
def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch=15):
        super().__init__()
        self.d1, self.d2, self.d3 = block(in_ch, 32), block(32, 64), block(64, 128)
        self.mid = block(128, 256)
        self.u3, self.c3 = nn.ConvTranspose2d(256, 128, 2, stride=2), block(256, 128)
        self.u2, self.c2 = nn.ConvTranspose2d(128, 64, 2, stride=2), block(128, 64)
        self.u1, self.c1 = nn.ConvTranspose2d(64, 32, 2, stride=2), block(64, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(F.max_pool2d(d1, 2))
        d3 = self.d3(F.max_pool2d(d2, 2))
        m = self.mid(F.max_pool2d(d3, 2))
        x = self.c3(torch.cat([self.u3(m), d3], 1))
        x = self.c2(torch.cat([self.u2(x), d2], 1))
        x = self.c1(torch.cat([self.u1(x), d1], 1))
        return self.out(x)


MODELS = []
for seed in [0, 1, 2]:
    m = UNet(15)
    m.load_state_dict(torch.load(os.path.join(MODEL_DIR, f'unet_optical_seed{seed}.pt'),
                                 map_location='cpu'))
    m.eval()
    MODELS.append(m)


# ======================= EARTH ENGINE HELPERS =======================
def s2_composite(region, year):
    """Yearly cloud-masked median, same settings as the training data."""
    col = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region)
           .filterDate(f'{year}-01-01', f'{year}-12-31')
           .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20)))

    def mask(img):
        scl = img.select('SCL')
        return img.updateMask(scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)))

    return col.map(mask).select(BANDS).median().unmask(0).toUint16()


def utm_epsg(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return f'EPSG:{326 if lat >= 0 else 327}{zone:02d}'


def fetch_pixels(image, region, epsg):
    """Download the image for the box as a numpy array on a 10 m UTM grid."""
    pts = region.transform(epsg, 1).bounds(1, epsg).coordinates().getInfo()[0]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    width, height = math.ceil((xmax - xmin) / 10), math.ceil((ymax - ymin) / 10)
    grid = {'dimensions': {'width': width, 'height': height},
            'affineTransform': {'scaleX': 10, 'shearX': 0, 'translateX': xmin,
                                'shearY': 0, 'scaleY': -10, 'translateY': ymax},
            'crsCode': epsg}
    arr = ee.data.computePixels({'expression': image, 'fileFormat': 'NUMPY_NDARRAY', 'grid': grid})
    return arr, Affine(10, 0, xmin, 0, -10, ymax)


@lru_cache(maxsize=256)
def forest_biomass(lon_r, lat_r):
    """GEDI biomass (t/ha) of untouched forest near a point. Cached per ~0.25 degree cell."""
    center = ee.Geometry.Point([lon_r, lat_r])
    gedi = ee.Image(GEDI).select('MU')
    hansen = ee.Image(HANSEN)
    intact = hansen.select('treecover2000').gte(60).And(hansen.select('lossyear').unmask(0).eq(0))
    frac = intact.reduceResolution(ee.Reducer.mean(), maxPixels=65535).reproject(crs=gedi.projection())
    reducer = (ee.Reducer.mean().combine(ee.Reducer.count(), None, True)
               .combine(ee.Reducer.percentile([25, 75]), None, True))
    for km in [60, 100]:
        st = gedi.updateMask(frac.gte(0.8)).reduceRegion(
            reducer=reducer, geometry=center.buffer(km * 1000),
            crs=gedi.projection(), maxPixels=1e9).getInfo()
        if st.get('MU_count') and st['MU_count'] >= 10:
            return {'mean': st['MU_mean'], 'low': st['MU_p25'], 'high': st['MU_p75'],
                    'cells': int(st['MU_count']), 'radius_km': km}
    return None


# ======================= MODEL HELPERS =======================
def features(bef, aft):
    nb, na = np.clip(bef / 3000, 0, 1), np.clip(aft / 3000, 0, 1)

    def nd(im):
        return (im[3] - im[2]) / (im[3] + im[2] + 1e-6)

    return np.concatenate([nb, na, na - nb, nd(bef)[None], nd(aft)[None],
                           (nd(aft) - nd(bef))[None]], 0).astype('float32')


def predict(model, x):
    t = torch.from_numpy(np.ascontiguousarray(x[None]))
    h, w = x.shape[1:]
    pad_w, pad_h = (-w) % 8, (-h) % 8
    if pad_w or pad_h:
        mode = 'reflect' if (pad_w < w and pad_h < h) else 'replicate'
        t = F.pad(t, (0, pad_w, 0, pad_h), mode=mode)
    with torch.no_grad():
        return torch.sigmoid(model(t))[0, 0, :h, :w].numpy()


def _starts(n):
    """Tile start positions that cover 0..n with overlap."""
    if n <= TILE:
        return [0]
    s = list(range(0, n - TILE + 1, TILE - OVERLAP))
    if s[-1] + TILE < n:
        s.append(n - TILE)
    return s


def predict_ensemble(x):
    """Average of the 3 models, run tile by tile to keep memory low."""
    _, h, w = x.shape
    total = np.zeros((h, w), 'float32')
    count = np.zeros((h, w), 'float32')
    for y0 in _starts(h):
        for x0 in _starts(w):
            patch = x[:, y0:y0 + TILE, x0:x0 + TILE]
            p = np.mean([predict(m, patch) for m in MODELS], 0)
            total[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] += p
            count[y0:y0 + p.shape[0], x0:x0 + p.shape[1]] += 1
    return total / np.maximum(count, 1)


# ======================= MAIN ANALYSIS =======================
def box_size_km(west, south, east, north):
    cy = (south + north) / 2
    return ((east - west) * 111.32 * math.cos(math.radians(cy)), (north - south) * 110.57)


def analyze(west, south, east, north):
    t0 = time.time()
    cx, cy = (west + east) / 2, (south + north) / 2
    km_w, km_h = box_size_km(west, south, east, north)
    region = ee.Geometry.Rectangle([west, south, east, north])
    epsg = utm_epsg(cx, cy)

    # 1. Satellite data + Hansen labels for the box (one download)
    b = s2_composite(region, YEARS[0]).rename(['b_' + n for n in BANDS])
    a = s2_composite(region, YEARS[1]).rename(['a_' + n for n in BANDS])
    ly = ee.Image(HANSEN).select('lossyear').unmask(0)
    loss = ly.gte(YEARS[0] - 1999).And(ly.lte(YEARS[1] - 2000)).rename('loss').toUint16()  # 2020-2024
    arr, transform = fetch_pixels(b.addBands(a).addBands(loss), region, epsg)
    bef = np.stack([arr['b_' + n] for n in BANDS]).astype('float32')
    aft = np.stack([arr['a_' + n] for n in BANDS]).astype('float32')
    hansen = arr['loss'] > 0
    del arr
    valid = (bef[0] > 0) & (aft[0] > 0)
    if valid.mean() < 0.2:
        raise HTTPException(422, 'Too many cloud gaps in this area to analyse it. Try a nearby area.')

    # 2. Run the 3-model team
    prob = predict_ensemble(features(bef, aft))
    del bef, aft
    pred = (prob > 0.5) & valid
    del prob

    # 3. Agreement with Hansen in this box
    p, t = pred[valid], hansen[valid]
    tp = int((p & t).sum())
    agree = {'iou': round(tp / max(int((p | t).sum()), 1), 3),
             'precision': round(tp / max(int(p.sum()), 1), 3),
             'recall': round(tp / max(int(t.sum()), 1), 3)}

    # 4. CO2 factor from GEDI forest biomass (only where GEDI has data: 51.6 N - 51.6 S)
    bio = forest_biomass(round(cx * 4) / 4, round(cy * 4) / 4) if abs(cy) < 51.6 else None

    # 5. Polygons with hectares and CO2
    to_wgs84 = Transformer.from_crs(epsg, 'EPSG:4326', always_xy=True).transform
    m = sieve(pred.astype('uint8'), size=50)          # drop blobs under 0.5 ha
    feats, total_ha, co2 = [], 0.0, [0.0, 0.0, 0.0]
    for geom, _ in shapes(m, mask=(m == 1), transform=transform):
        poly = shape(geom)                            # in metres (UTM)
        ha = poly.area / 10000
        props = {'area_ha': round(ha, 1)}
        if bio:
            vals = [ha * bio[k] * CO2_PER_T_BIOMASS for k in ('mean', 'low', 'high')]
            props.update({'co2_t': round(vals[0], -2), 'co2_low': round(vals[1], -2),
                          'co2_high': round(vals[2], -2)})
            co2 = [c + v for c, v in zip(co2, vals)]
        total_ha += ha
        simple = poly.simplify(10, preserve_topology=True)
        feats.append({'type': 'Feature', 'properties': props,
                      'geometry': mapping(shp_transform(to_wgs84, simple))})

    stats = {
        'years': list(YEARS),
        'box_km': [round(km_w, 1), round(km_h, 1)],
        'cleared_areas': len(feats),
        'cleared_ha': round(total_ha, 1),
        'cleared_pct': round(float(pred[valid].mean() * 100), 1),
        'cloud_gap_pct': round(float((~valid).mean() * 100), 1),
        'hansen_cleared_pct': round(float(hansen[valid].mean() * 100), 1),
        'hansen_agreement': agree,
        'biomass_t_ha': bio,
        'co2_t': round(co2[0], -2) if bio else None,
        'co2_range_t': [round(co2[1], -2), round(co2[2], -2)] if bio else None,
        'seconds': round(time.time() - t0, 1),
    }
    gc.collect()
    return {'stats': stats, 'geojson': {'type': 'FeatureCollection', 'features': feats}}


# ======================= WEB API =======================
app = FastAPI(title='Forest Watch API')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['GET', 'POST'],
                   allow_headers=['*'])

_busy = threading.Semaphore(1)               # one analysis at a time on the small free server
_history = defaultdict(deque)                # visitor -> request times (for the hourly limit)


class Box(BaseModel):
    west: float
    south: float
    east: float
    north: float


@app.get('/')
def home():
    """Health check. The website calls this to wake the server up."""
    return {'service': 'Forest Watch API', 'status': 'ok',
            'usage': 'POST /analyze with JSON {west, south, east, north} in degrees',
            'max_box_km': MAX_KM, 'years': list(YEARS)}


@app.post('/analyze')
def analyze_endpoint(box: Box, request: Request):
    # --- check the box ---
    if not (-180 <= box.west < box.east <= 180 and -60 <= box.south < box.north <= 75):
        raise HTTPException(400, 'Invalid box coordinates.')
    km_w, km_h = box_size_km(box.west, box.south, box.east, box.north)
    if km_w > MAX_KM + 0.3 or km_h > MAX_KM + 0.3:
        raise HTTPException(400, f'Area is {km_w:.1f} x {km_h:.1f} km. Maximum is {MAX_KM} x {MAX_KM} km.')
    if km_w < MIN_KM or km_h < MIN_KM:
        raise HTTPException(400, f'Area is too small. Minimum is {MIN_KM} x {MIN_KM} km.')

    # --- fair use: hourly limit per visitor ---
    visitor = (request.headers.get('x-forwarded-for') or request.client.host).split(',')[0].strip()
    now, q = time.time(), _history[visitor]
    while q and now - q[0] > 3600:
        q.popleft()
    if len(q) >= MAX_REQUESTS_PER_HOUR:
        raise HTTPException(429, 'Hourly limit reached. Please try again later.')
    q.append(now)

    # --- one at a time ---
    if not _busy.acquire(timeout=120):
        raise HTTPException(503, 'The AI server is busy with another analysis. Please try again in a minute.')
    try:
        return analyze(box.west, box.south, box.east, box.north)
    except HTTPException:
        raise
    except ee.EEException as e:
        raise HTTPException(502, f'Earth Engine error: {str(e)[:300]}')
    finally:
        _busy.release()
