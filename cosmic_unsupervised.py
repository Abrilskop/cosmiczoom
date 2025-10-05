#@title 🧠 Detección no supervisada (Isolation Forest por parches)
#@markdown Puntúa rareza de parches y propone regiones inusuales.

# Parametros para ajustables del algoritmo
# png_input: ruta del archivo
# patch_size: tama;o en pixeles de cada parche cuadrado
# step: deplazamiento entre parches superposicion
# max_patches: maximo numero de parches a procesar para limitar el tiempo
# contaminacion: propocion esprada de anomalias 
png_input = ""  #@param {type:"string"}
patch_size = 16  #@param {type:"integer"}
step = 8         #@param {type:"integer"}
max_patches = 20000  #@param {type:"integer"}
contamination = 0.02  #@param {type:"number"}

# Reusar último PNG si vacío
# si no hay, lanza un error para recordar ejecutar la generacion anterior
if not png_input:
    pngs = sorted(DATA_DIR.glob("*.png"), key=os.path.getmtime)
    if not pngs:
        raise RuntimeError("No hay PNG disponibles. Ejecuta primero la celda de descarga.")
    png_input = str(pngs[-1])

# carga de imagen 
img = np.array(Image.open(png_input)).astype(np.float32)
h, w = img.shape[:2]
print(f"Usando imagen: {png_input}  ({w}x{h})")

# Extraer parches [y, x] en pasos 'step'
win = view_as_windows(img, (patch_size, patch_size), step=step)
H, W, _, _ = win.shape
patches = win.reshape(-1, patch_size, patch_size)

# Características simples por parche
# meida, desviacion estandar, rango, fraccion de pixeles muy brillante
def patch_feats(p):
    v = p.ravel()
    return np.array([
        np.mean(v),
        np.std(v),
        np.max(v) - np.min(v),
        np.percentile(v, 95) - np.percentile(v, 5),
        float((v > (np.mean(v)+2*np.std(v))).mean())  # fracción de “muy brillantes”
    ], dtype=np.float32)

idx_all = np.arange(len(patches))
if len(idx_all) > max_patches:
    idx_all = np.random.choice(idx_all, size=max_patches, replace=False)
feats = np.stack([patch_feats(patches[i]) for i in idx_all], axis=0)

# deteccoin no supervisada (Isolation Forest)
# aprende que regiones parecen "normales"
# produce una puntuacion de rareze mayor = mas inusuales
iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42, n_jobs=-1)
iso.fit(feats)
scores = -iso.score_samples(feats)  # mayor = más anómalo

# Seleccionar los parches mas anomalos
K = max(50, int(0.01*len(idx_all)))
topk_idx = np.argsort(scores)[-K:]
iso_detections = []
for rank, j in enumerate(topk_idx, start=1):
    linear = idx_all[j]

