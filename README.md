---
title: Forest Watch API
emoji: 🌳
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Live forest-loss detection and CO2 estimates from Sentinel-2
---

# Forest Watch API

Live deforestation analysis for any box up to 10 km x 10 km.

**POST** `/analyze` with JSON `{"west": .., "south": .., "east": .., "north": ..}` (degrees)

Returns cleared-area polygons (GeoJSON) and stats: hectares, estimated CO2, cloud gaps and agreement with the Hansen Global Forest Change map.

- Imagery: Sentinel-2 surface reflectance, yearly cloud-masked composites for 2019 and 2024
- Model: ensemble of 3 U-Nets trained on Borneo (Sarawak), tested on unseen land in West Kalimantan
- CO2: NASA GEDI L4B above-ground biomass x 0.47 carbon x 3.67 (above-ground trees only, a lower estimate)
- Labels for comparison: Hansen Global Forest Change (University of Maryland)

Accuracy is best on Borneo-like tropical forest. Noncommercial portfolio demo.
