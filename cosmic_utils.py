#@title Imports y utilidades

'''
librerias astronomicas, cientificas, procesamiento de imagenes, skleanr para el machine learning, visualizador de mapas
'''
import os, math, csv, warnings
from pathlib import Path
from typing import List, Dict

import numpy as np
import matplotlib.pyplot as plt

from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy import units as u
from astroquery.mast import Observations

from skimage.measure import label, regionprops
from skimage.filters import threshold_local
from skimage.util import view_as_windows
from sklearn.ensemble import IsolationForest

from PIL import Image
import folium

warnings.filterwarnings("ignore")

# direccion de los datos
DATA_DIR = Path("./cosmic_zoom_data")
DATA_DIR.mkdir(exist_ok=True, parents=True)

# funcion para mejorar el contraste de una imagen astronomica 
# resaltar detalles sin saturar las zonas brillantes
# ignorar los valores extremos 0.5% mas brillante y oscuro
# softening controla que tan suave es la transicion de brillo
def asinh_normalize(img, clip_percent=99.5, softening=0.02):
    """Escala y normaliza una imagen con Asinh + percentil para resaltar detalles."""
    finite = np.isfinite(img)
    v = img[finite]
    if v.size == 0:
        vmin, vmax = 0, 1
    else:
        lo, hi = np.percentile(v, [100-clip_percent, clip_percent])
        vmin, vmax = float(lo), float(hi) if hi > lo else (float(lo), float(lo)+1e-6)
    scaled = (img - vmin) / (vmax - vmin + 1e-12)
    stretched = np.arcsinh(scaled / softening) / np.arcsinh(1.0 / softening)
    stretched = np.clip(stretched, 0, 1)
    return (stretched * 255).astype(np.uint8)

# funcion para convertir archivos de FITS a PNG 
# busca extensiones con datos de imagenes por lo general SCI, PRIMARY 
# rellena los valores con NaN llama a asingh_noramlize para ajustar el contraste 
# guarda el resultado como PNG y la devuelve como Numpy (para los datos cientificos de una imagen visible)
def fits_to_png(fits_path: Path, out_png: Path, hduname_candidates=("SCI", "PRIMARY")) -> np.ndarray:
    """Lee un FITS (preferentemente extensión SCI), normaliza y guarda PNG 8-bit."""
    with fits.open(fits_path) as hdul:
        data = None
        # Buscar extensión adecuada
        for h in hdul:
            name = (getattr(h, "name", "") or "").upper()
            if isinstance(h.data, np.ndarray) and h.data.ndim >= 2 and (name in [c.upper() for c in hduname_candidates] or getattr(h, "is_image", False)):
                data = h.data.astype(np.float32)
                break
        if data is None:
            for h in hdul:
                if isinstance(h.data, np.ndarray) and h.data.ndim >= 2:
                    data = h.data.astype(np.float32); break
        if data is None:
            raise RuntimeError("No se encontró plano de imagen en el FITS.")

    if data.ndim > 2:
        data = data[0]

    med = np.nanmedian(data)
    data = np.nan_to_num(data, nan=med, posinf=med, neginf=med)

    png = asinh_normalize(data, clip_percent=99.5, softening=0.02)
    Image.fromarray(png).save(out_png)
    return png

# Guarda resultados en un archivo csv 
# lavel: numero o ID de la region detectada 
# area: tamanio en pixeles 
# score: confianza o puntaje del algoritmo 
# centroid_x, Centroid_y: coordenadas del centro 
# bbox_* limites del rectangulo que encierra la region
def export_detections_csv(detections: List[Dict], out_csv: Path):
    fields = ["label", "area", "score", "centroid_x", "centroid_y", "bbox_min_row", "bbox_min_col", "bbox_max_row", "bbox_max_col"]
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for d in detections:
            (y0, x0, y1, x1) = d["bbox"]
            cy, cx = d["centroid"]
            w.writerow([d.get("label",-1), d.get("area",0), d.get("score",0.0), int(cx), int(cy), y0, x0, y1, x1])
    return out_csv

# Mapa interactivo HTML 
# imagen astronomica como fondo 
# Rectangulos y puntos que indican las detecciones 
# Popups con informacion de cada region (area, score, centro, etc)
def image_to_folium_map(png_path: Path, detections: List[Dict], html_out: Path, title="Cosmic Zoom Map"):
    """Crea un mapa Leaflet (CRS=Simple) con la imagen en píxeles + overlay de detecciones."""
    img = Image.open(png_path)
    w, h = img.size

    # CRS Simple => coordenadas en píxeles
    m = folium.Map(location=[h/2, w/2], zoom_start=0, tiles=None, crs="Simple", control_scale=True)

    # Imagen como overlay
    folium.raster_layers.ImageOverlay(
        name="Imagen",
        image=str(png_path),
        bounds=[[0,0], [h, w]],
        opacity=1.0,
        interactive=False,
        cross_origin=False,
        zindex=1,
    ).add_to(m)

    # Detecciones
    for d in detections:
        y0, x0, y1, x1 = d["bbox"]  # (min_row, min_col, max_row, max_col)
        cy, cx = d["centroid"]
        score = d.get("score", 0.0)
        area = d.get("area", 0)
        label_id = d.get("label", -1)

        popup_html = f'''
        <b>Región #{label_id}</b><br/>
        Área: {area} px<br/>
        Puntuación: {score:.3f}<br/>
        Centro: ({int(cx)}, {int(cy)})<br/>
        '''

        # Rectángulo del bbox
        folium.Rectangle(
            bounds=[[y0, x0], [y1, x1]],
            color=None,
            weight=1,
            fill=True,
            fill_opacity=0.25,
            tooltip=f"Región #{label_id} (área {area})",
            popup=folium.Popup(popup_html, max_width=300),
        ).add_to(m)

        # Marcador en el centro
        folium.CircleMarker(
            location=[cy, cx],
            radius=2,
            tooltip=f"Centro región #{label_id}",
            popup=folium.Popup(popup_html, max_width=300),
            fill=True,
        ).add_to(m)

    folium.LayerControl().add_to(m)
    m.save(str(html_out))
    return html_out

