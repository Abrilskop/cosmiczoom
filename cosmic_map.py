#@title 🗺️ Construir el “Mapa del Cosmos” interactivo (HTML con zoom)
#@markdown Usa detecciones de la celda de **umbral** o la de **Isolation Forest** (elige el CSV).

# permite especificar manualmente
# png_input: la imagen base (PNG) del Cosmos 
# detections_csv: el archivo CSV con las detecciones ya del umbral sigma o del isolation forest
png_input = ""  #@param {type:"string"}
detections_csv = ""  #@param {type:"string"}

# Usar últimos por defecto
# si no se especifica una imagen png_input busca lo mas reciente en DATA_DIR 
# si no se da un csv detecions_csv intetan encontrar el mas reciente 
#   primero busca isolation forest
#   si no hay busca de umbral sigma
if not png_input:
    pngs = sorted(DATA_DIR.glob("*.png"), key=os.path.getmtime)
    if not pngs: raise RuntimeError("No hay PNG; ejecuta la celda de descarga.")
    png_input = str(pngs[-1])

if not detections_csv:
    cand = sorted(DATA_DIR.glob("*_iso_detections.csv"), key=os.path.getmtime) \
           or sorted(DATA_DIR.glob("*_detections.csv"), key=os.path.getmtime)
    if not cand: raise RuntimeError("No hay CSV de detecciones; ejecuta alguna celda de detección.")
    detections_csv = str(cand[-1])

# Cargar detecciones
# transforma cada fila en un diccionario python con 
# label: identificador del objeto
# score puntualizion de brillo o rareza
# cntroid coordenadas del centroide 
# bbox: limites del cuadro que encierra la region
det = []
with open(detections_csv, "r") as f:
    r = csv.DictReader(f)
    for row in r:
        det.append({
            "label": int(row["label"]),
            "area": int(row["area"]),
            "score": float(row["score"]),
            "centroid": (float(row["centroid_y"]), float(row["centroid_x"])),
            "bbox": (int(row["bbox_min_row"]), int(row["bbox_min_col"]), int(row["bbox_max_row"]), int(row["bbox_max_col"])),
        })

# generar el mapa interactivo 
# cargar la imagen base 
# superpone las detecciones
# generar un mapa interactivo con zoom y visualizacion de regiones detectadas
html_out = DATA_DIR / (Path(png_input).stem + "_cosmic_map.html")
image_to_folium_map(Path(png_input), det, html_out, title="Cosmic Zoom Map")
print(f"Mapa HTML generado: {html_out}")

# Mostrar en Colab (iframe)
from IPython.display import IFrame, display
display(IFrame(src=str(html_out), width="100%", height=600))

