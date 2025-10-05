#@title Detección simple (umbral sigma + componentes conectadas)
#@markdown Asegúrarse de haber generado primero el PNG (celda anterior).
png_input = ""  #@param {type:"string"} # ruta del archivo de imagen png_inputtG
#@markdown Si lo dejas vacío, usa el último PNG en `./cosmic_zoom_data/`.
sigma_thresh = 3.5  #@param {type:"number"}
min_area = 20       #@param {type:"integer"}

# Buscar el último PNG si no se especifica
# busca cosmic_zoom_data todos los archivos .png 
# ordena por fecha modificacion
# si no hay ninguno, lanza error 
if not png_input:
    pngs = sorted(DATA_DIR.glob("*.png"), key=os.path.getmtime)
    if not pngs:
        raise RuntimeError("No hay PNG disponibles. Ejecuta primero la celda de descarga.")
    png_input = str(pngs[-1])

#abre el archivo PNG con PIL y lo convierte en un array NumPy
# obtiene sus dimensiones h y w para aplicacion operaciones 
img = np.array(Image.open(png_input)).astype(np.float32)
h, w = img.shape[:2]
print(f"Usando imagen: {png_input}  ({w}x{h})")

# Umbral global por sigma + refinamiento local
m, s = np.mean(img), np.std(img)
mask = img > (m + sigma_thresh * s)

# coriige variaciones de brillo en diferentes zonas de la imagen 
# combina ambas mascaras 
# si las imagenes son muy peque;as se ignora
try:
    local_thr = threshold_local(img, block_size=51, offset=-s*0.5)
    mask_local = img > local_thr
    mask = mask & mask_local
except Exception:
    pass

# asigna un numero distinto a cada grupo de pixeles 
# calcula propiedades geometricas y de intensidad para cada region detectada
lab = label(mask, connectivity=2)
regions = regionprops(lab, intensity_image=img)

detections = []
for i, r in enumerate(regions, start=1):
    if r.area < min_area:
        continue
    y0, x0, y1, x1 = r.bbox
    score = float(r.mean_intensity * math.log(1+r.area))
    detections.append({
        "label": i,
        "area": int(r.area),
        "score": score,
        "centroid": (float(r.centroid[0]), float(r.centroid[1])),
        "bbox": (int(y0), int(x0), int(y1), int(x1)),
    })


# Recorre todas las regiones detectadas 
# ignora las mas peques area < min_area 
# calcual un score combinando el brillo medio y el tamanio
# label: numero identificador
# tamanio de la regionscore puntuacion de brillo 
# centroid: coordenadas
# bbox: limites del rectangulo que la contiene
detections.sort(key=lambda d: d["score"], reverse=True)
print(f"🔎 Detecciones: {len(detections)} (min_area={min_area}, sigma={sigma_thresh})")

# Vista rápida
# muestar la imagen en escala de grises 
# superpone el color los contornos de las regiones detectadas 
# sirve para inspeccionar visualmente si el algoritmo esta funcionando correctamente
plt.figure(figsize=(6,6))
plt.title("Máscaras de brillo")
plt.imshow(img, cmap="gray")
plt.contour(mask, levels=[0.5], linewidths=0.5)
plt.axis("off")
plt.show()

# Guardar CSV
csv_out = DATA_DIR / (Path(png_input).stem + "_detections.csv")
export_detections_csv(detections, csv_out)
print(f"CSV exportado: {csv_out}")

