# 🌌 Cosmic Zoom Analysis

Este proyecto implementa un flujo completo para la **detección y visualización de objetos astronómicos** en imágenes FITS, utilizando métodos estadísticos y de aprendizaje automático no supervisado. Incluye la conversión de archivos FITS a imágenes PNG, la detección de regiones brillantes, la identificación de anomalías y la creación de mapas interactivos.

```bash
cosmic_zoom/
├── cosmic_utils.py             ← Funciones de utilidad (conversión, visualización base)
├── cosmic_detection.py         ← Detección simple (umbral sigma)
├── cosmic_unsupervised.py      ← Detección no supervisada (Isolation Forest)
├── cosmic_map.py               ← Generación de mapa interactivo HTML
├── cosmic_zoom_data/           ← Resultados, imágenes y CSVs
└── README.md
```

---

## 🧰 1. `cosmic_utils.py` — Utilidades principales

Este módulo contiene las **funciones base** utilizadas por todo el proyecto:

- **`asinh_normalize()`**: normaliza una imagen usando una escala _asinh_ (arcoseno hiperbólico), ideal para resaltar detalles en datos astronómicos de alto rango dinámico.
- **`fits_to_png()`**: convierte archivos **FITS** (Flexible Image Transport System) a imágenes **PNG** normalizadas en 8 bits.
- **`export_detections_csv()`**: exporta las detecciones obtenidas a un archivo CSV estructurado.
- **`image_to_folium_map()`**: genera un **mapa interactivo** con _Folium_ mostrando la imagen base y las regiones detectadas como rectángulos y marcadores.

**Entrada:** archivos FITS u observaciones descargadas.  
**Salida:** imágenes PNG y CSV con resultados de detección.

---

## 🔎 2. `cosmic_detection.py` — Detección simple (umbral sigma)

Este script aplica una técnica de **detección de regiones brillantes** basada en estadística de umbral:

- Calcula la media (`μ`) y desviación estándar (`σ`) de los valores de píxel.
- Genera una máscara binaria donde los píxeles cumplen `valor > μ + σ * threshold`.
- Usa **componentes conectadas** para identificar regiones contiguas.
- Calcula métricas como área, centroide, intensidad media y puntuación (`mean_intensity * log(1+area)`).
- Exporta los resultados a un CSV y muestra una vista previa visual con _matplotlib_.

**Entrada:** imagen PNG previamente generada.  
**Algoritmo:** detección por umbral global y refinamiento local (_threshold_local_).  
**Salida:** archivo CSV con las regiones detectadas.

---

## 🧠 3. `cosmic_unsupervised.py` — Detección no supervisada

Implementa una detección de anomalías con el modelo **Isolation Forest**:

- Divide la imagen en **parches** (ventanas pequeñas).
- Calcula características estadísticas simples de cada parche (media, desviación estándar, contraste, rango percentil, proporción de píxeles brillantes).
- Entrena un **Isolation Forest** para puntuar rareza/anomalía de cada parche.
- Selecciona los parches más inusuales (top-K) y los convierte en _bounding boxes_.

**Entrada:** imagen PNG.  
**Algoritmo:** _Isolation Forest_ (no supervisado, basado en aislamiento aleatorio).  
**Salida:** archivo CSV con regiones anómalas.

---

## 🗺️ 4. `cosmic_map.py` — Mapa interactivo del cosmos

Crea un **mapa HTML interactivo** a partir de la imagen PNG y el archivo CSV de detecciones:

- Usa _Folium_ (basado en Leaflet.js) con coordenadas de píxeles.
- Superpone la imagen como fondo.
- Dibuja rectángulos (bounding boxes) y marcadores de las detecciones.
- Cada región incluye un _popup_ con detalles: ID, área, puntuación y centro.

**Entrada:** imagen PNG + archivo CSV (detección sigma o Isolation Forest).  
**Salida:** archivo HTML con el mapa interactivo.

---

## 🚀 5. `main.py` — Flujo de trabajo completo

Este archivo integra todas las etapas anteriores en un flujo automático:

1. Convierte una imagen FITS a PNG usando `fits_to_png()`.
2. Aplica la detección simple o no supervisada (según preferencia).
3. Exporta las detecciones a CSV.
4. Genera el mapa interactivo en HTML.

```python
from cosmic_utils import fits_to_png, export_detections_csv, image_to_folium_map
from cosmic_detection import run_sigma_detection
from cosmic_unsupervised import run_unsupervised_detection
from pathlib import Path

def main():
    fits_file = Path("./cosmic_zoom_data/sample.fits")
    png_out = Path("./cosmic_zoom_data/sample.png")
    csv_out = Path("./cosmic_zoom_data/sample_detections.csv")
    html_out = Path("./cosmic_zoom_data/sample_cosmic_map.html")

    # 1️⃣ Convertir FITS a PNG
    fits_to_png(fits_file, png_out)

    # 2️⃣ Detección (elige método)
    detections = run_sigma_detection(png_out)  # o run_unsupervised_detection(png_out)

    # 3️⃣ Exportar resultados
    export_detections_csv(detections, csv_out)

    # 4️⃣ Crear mapa HTML
    image_to_folium_map(png_out, detections, html_out)
    print(f"Mapa generado: {html_out}")

if __name__ == "__main__":
    main()
```

---

## 📊 Resultados esperados

- Imágenes PNG procesadas visualmente mejoradas.
- Archivos CSV con regiones detectadas (coordenadas, área, puntuación).
- Mapa HTML interactivo con _zoom_ y _tooltips_ informativos.

---

## 🧪 Tecnologías y librerías utilizadas

- **Astropy** → lectura y manipulación de archivos FITS.
- **scikit-image** → segmentación y etiquetado de regiones.
- **scikit-learn** → modelo _Isolation Forest_ para detección de anomalías.
- **Folium** → generación de mapas HTML interactivos.
- **Matplotlib** → visualización de resultados intermedios.

---

## 📁 Estructura del proyecto

```
cosmic_zoom/
├── cosmic_utils.py
├── cosmic_detection.py
├── cosmic_unsupervised.py
├── cosmic_map.py
├── main.py
├── cosmic_zoom_data/
│   ├── sample.fits
│   ├── sample.png
│   ├── sample_detections.csv
│   └── sample_cosmic_map.html
└── README.md
```
