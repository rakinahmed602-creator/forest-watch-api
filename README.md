# Forest Watch API

The live AI server behind **Forest Watch**: send it any area up to 5 km × 5 km and it returns the forest that was cleared between 2019 and 2024, with hectares and an estimate of the CO₂ released.

## How it works

1. **Satellite images:** Google Earth Engine builds yearly, cloud-masked Sentinel-2 composites (2019 and 2024) for the requested area.
2. **AI model:** an ensemble of 3 U-Nets (PyTorch) predicts forest / tree-cover loss. The models were trained on Sarawak (Malaysia) and tested on unseen land in West Kalimantan (Indonesia): IoU 0.48, precision 0.66.
3. **Polygons:** cleared pixels become map shapes with their area in hectares.
4. **CO₂:** NASA GEDI above-ground biomass of nearby untouched forest × 0.47 (carbon fraction) × 3.67 (carbon → CO₂).
5. **Quality check:** each result is compared with the Hansen Global Forest Change map for the same area.

## API

`GET /` health check (also wakes the server up)

`POST /analyze`

```json
{"west": 112.70, "south": 2.86, "east": 112.74, "north": 2.90}
```

Returns `stats` (cleared areas, hectares, CO₂ with range, cloud gaps, agreement with Hansen, run time) and `geojson` (the cleared-area polygons).

## Run it yourself

Set the environment variable `EE_KEY` to the text of an Earth Engine service-account key (never commit the key), put the 3 model files in `models/`, then:

```bash
docker build -t forest-watch-api .
docker run -p 10000:10000 -e EE_KEY="$(cat your-key.json)" forest-watch-api
```

## Limits

- Accuracy is best on Borneo-like tropical forest; it may be weaker elsewhere.
- Cloudy places can leave gaps in the yearly images.
- CO₂ counts above-ground trees only (no peat soil), so it is a lower estimate.
- Noncommercial portfolio demo (Earth Engine noncommercial use).

## Data sources

Sentinel-2 (Copernicus / ESA) · Hansen Global Forest Change v1.13 (University of Maryland) · NASA GEDI L4B biomass · Google Earth Engine
