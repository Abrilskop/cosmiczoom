"""
Detection module: Patch-based unsupervised anomaly detection using Isolation Forest.

Este script divide una imagen en parches locales, extrae características estadísticas simples
de cada parche y usa IsolationForest para puntuar la 'rareza' de cada parche. Luego selecciona
los K parches más anómalos y los guarda como detecciones (bounding boxes) en un CSV.

Salida: <imagen_name>_iso_detections.csv con campos:
  - rank: ranking de 1 (más anómalo) en adelante
  - score: puntuación de anomalía (mayor = más anómalo)
  - bbox_min_row, bbox_min_col, bbox_max_row, bbox_max_col: coordenadas del parche (píxeles)

Advertencia de uso:
- Para imágenes muy grandes aumentar 'step' o disminuir 'max_patches' para evitar consumo excesivo.
- view_as_windows retorna una vista; sin embargo reshape/stack sobre muchos parches puede aumentar uso de memoria.
"""

from pathlib import Path
from typing import List, Tuple, Dict
import csv
import numpy as np
from PIL import Image
from sklearn.ensemble import IsolationForest
from skimage.util import view_as_windows
import matplotlib.pyplot as plt


# ---------------------------
# Configuración / Parámetros
# ---------------------------
DATA_DIR = Path("cosmic_zoom_data")  # directorio donde están las imágenes y donde se guardará el CSV

# Parámetros configurables (ajusta según tu imagen y recursos)
png_input: str = ""          # ruta a la imagen. Si cadena vacía, buscamos la última en DATA_DIR
patch_size: int = 16         # tamaño del parche (px). Debe ser <= dimensiones de la imagen
step: int = 8                # salto entre parches (superposición si step < patch_size)
max_patches: int = 20000     # número máximo de parches a muestrear para entrenamiento (control de memoria)
contamination: float = 0.02  # fracción esperada de anomalías para IsolationForest (0.0 - 0.5)
n_estimators: int = 200      # número de árboles del IsolationForest
random_state: int = 42       # semilla para reproducibilidad


# ---------------------------
# Funciones auxiliares
# ---------------------------

def find_latest_image(data_dir: Path, exts: List[str] = None) -> Path:
    """
    Busca en `data_dir` el archivo de imagen más reciente con cualquiera de las extensiones en `exts`.

    Args:
        data_dir: Path al directorio de datos.
        exts: lista de extensiones (ej. [".png", ".jpg", ".tif"]). Si None, se usan comunes.

    Returns:
        Path al archivo más reciente.

    Lanza RuntimeError si no encuentra ningún archivo.
    """
    if exts is None:
        exts = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]

    files = [f for f in data_dir.glob("*") if f.suffix.lower() in exts]
    files_sorted = sorted(files, key=lambda p: p.stat().st_mtime)
    if not files_sorted:
        raise RuntimeError(f"No se encontraron imágenes en {data_dir} con extensiones {exts}")
    return files_sorted[-1]


def load_image_gray(path: Path) -> np.ndarray:
    """
    Carga una imagen y devuelve un array 2D (grayscale, float32).

    - Si la imagen es RGB/RGBA se convierte a escala de grises.
    - Si la imagen ya está en modo 'L' o entero/floating mantiene la información.
    - Devuelve np.ndarray dtype float32.

    Args:
        path: Path al archivo de imagen.

    Returns:
        img: array 2D float32 con rango de valores según la imagen original.
    """
    img_raw = Image.open(path)

    # Algunos TIFFs pueden tener modos raros; convertir a 'L' asegura 2D de intensidad.
    if img_raw.mode not in ("L", "I", "F"):
        img_raw = img_raw.convert("L")

    img = np.array(img_raw, dtype=np.float32)

    # Si por alguna razón quedase 3D (ej. un multi-layer), combinar canales por promedio
    if img.ndim == 3:
        img = img.mean(axis=2).astype(np.float32)

    return img


def extract_patches(img: np.ndarray, patch_size: int, step: int) -> Tuple[np.ndarray, int, int]:
    """
    Extrae parches usando view_as_windows.

    Args:
        img: array 2D (h, w)
        patch_size: tamaño del parche (cuadrado)
        step: salto entre parches

    Returns:
        patches: array de forma (N_patches, patch_size, patch_size)
        H: número de parches a lo alto
        W: número de parches a lo ancho

    Nota de memoria:
      view_as_windows devuelve una vista de forma (H, W, patch_size, patch_size).
      Reshape a (-1, patch_size, patch_size) puede implicar gran cantidad de elementos si la imagen es grande.
    """
    if img.ndim != 2:
        raise ValueError("img debe ser 2D (grayscale)")

    win = view_as_windows(img, (patch_size, patch_size), step=step)

    # win.shape = (H, W, patch_size, patch_size)
    H, W, _, _ = win.shape
    patches = win.reshape(-1, patch_size, patch_size)
    return patches, H, W


def patch_features(p: np.ndarray) -> np.ndarray:
    """
    Calcula un vector de características simples para un parche.

    Características escogidas (rápidas y efectivas para describir intensidad/variabilidad):
      - media
      - desviación estándar
      - rango (max - min)
      - rango percentil 95-5
      - fracción de píxeles muy brillantes (brillos > mean + 2*std)

    Args:
      p: parche (patch_size x patch_size) array

    Returns:
      feats: vector 1D dtype float32 con 5 elementos
    """
    v = p.ravel()
    mean = np.mean(v)
    std = np.std(v)
    rng = np.max(v) - np.min(v)
    p95_p5 = np.percentile(v, 95) - np.percentile(v, 5)
    bright_frac = float((v > (mean + 2 * std)).mean())  # proporción de píxeles muy brillantes
    return np.array([mean, std, rng, p95_p5, bright_frac], dtype=np.float32)


def compute_feature_matrix(patches: np.ndarray, idx_all: np.ndarray) -> np.ndarray:
    """
    Construye la matriz de características (n_samples x n_features) aplicando patch_features
    solo a los índices indicados en idx_all (permite muestreo si hay demasiados parches).

    Args:
      patches: array (N_total_patches, patch_size, patch_size)
      idx_all: indices de parches a usar (array 1D)

    Returns:
      feats: array (len(idx_all), n_features)
    """
    feats = np.stack([patch_features(patches[i]) for i in idx_all], axis=0)
    return feats


def run_isolation_forest(feats: np.ndarray, contamination: float, n_estimators: int, random_state: int) -> Tuple[np.ndarray, IsolationForest]:
    """
    Entrena un IsolationForest y devuelve las puntuaciones invertidas (mayor = más anómalo).

    Importante:
      - scikit-learn's IsolationForest.score_samples devuelve puntuaciones donde
        valores mayores indican *más normales*; por eso invertimos el signo (-score_samples)
        para que una puntuación más alta signifique más anómalo.

    Args:
      feats: matriz (n_samples, n_features)
      contamination: fracción esperada de outliers
      n_estimators: número de árboles
      random_state: semilla

    Returns:
      scores: array 1D, mayor = más anómalo
      iso: modelo entrenado (objeto IsolationForest)
    """
    iso = IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=random_state, n_jobs=-1)
    iso.fit(feats)
    raw_scores = iso.score_samples(feats)   # mayor = más normal
    scores = -raw_scores                    # invertimos: mayor = más anómalo
    return scores, iso


def topk_detections(scores: np.ndarray, idx_all: np.ndarray, H: int, W: int, step: int, patch_size: int, K: int = None) -> List[Dict]:
    """
    Selecciona los K parches con mayor puntuación de anomalía y convierte cada índice lineal
    a coordenadas de bounding box en píxeles sobre la imagen original.

    Args:
      scores: array 1D de longitud len(idx_all)
      idx_all: array con los índices del conjunto original de parches (permite mapear de vuelta)
      H, W: número de parches vertical y horizontal de la rejilla (no de píxeles)
      step: salto entre parches (px)
      patch_size: tamaño del parche (px)
      K: número de parches a seleccionar (si None, se usa max(50, 1%))

    Returns:
      detections: lista de dicts con campos: rank, score, bbox_min_row, bbox_min_col, bbox_max_row, bbox_max_col

    Explicación del mapeo:
      - Si linear es el índice en la lista de parches ordenada por filas, entonces:
          row_patch = linear // W
          col_patch = linear % W
        y_coordenada_pix = row_patch * step
        x_coordenada_pix = col_patch * step
    """
    n = len(idx_all)
    if K is None:
        K = max(50, int(0.01 * n))

    # argsort de scores (ascendente), tomamos los últimos K (más altos)
    topk_local = np.argsort(scores)[-K:]
    detections = []
    for rank, local_idx in enumerate(reversed(topk_local), start=1):  # reversed para rank=1 sea el más anómalo
        # local_idx es índice en scores (y corresponde a idx_all[local_idx] en la rejilla completa)
        global_linear = int(idx_all[local_idx])  # índice lineal sobre todas las ventanas
        row_patch = global_linear // W
        col_patch = global_linear % W
        y = int(row_patch * step)
        x = int(col_patch * step)
        detections.append({
            "rank": rank,
            "score": float(scores[local_idx]),
            "bbox_min_row": y,
            "bbox_min_col": x,
            "bbox_max_row": y + patch_size,
            "bbox_max_col": x + patch_size
        })
    return detections


def save_detections_csv(detections: List[Dict], out_path: Path) -> None:
    """
    Guarda la lista de detecciones en CSV. Asume que detections no está vacía.

    Args:
      detections: lista de diccionarios homogéneos (mismas keys)
      out_path: Path de salida
    """
    if not detections:
        raise RuntimeError("No hay detecciones para guardar.")
    fieldnames = list(detections[0].keys())
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(detections)


def plot_detections(img: np.ndarray, detections: List[Dict], figsize: Tuple[int, int] = (8, 8), show: bool = True) -> None:
    """
    Dibuja la imagen y superpone los bounding boxes de detección.
    Args:
      img: array 2D de la imagen original
      detections: lista de dicts con bbox_*
      figsize: tamaño de la figura matplotlib
      show: si True hace plt.show()
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(img, cmap="gray", origin="upper")
    ax.set_title("Mapa de regiones anómalas (top detecciones)")
    for d in detections:
        y1 = d["bbox_min_row"]
        x1 = d["bbox_min_col"]
        y2 = d["bbox_max_row"]
        x2 = d["bbox_max_col"]
        rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, edgecolor="lime", facecolor="none", linewidth=0.8)
        ax.add_patch(rect)
        # opcional: mostrar score cerca del rectángulo
        ax.text(x1, y1-3, f"{d['rank']} ({d['score']:.2f})", color="yellow", fontsize=6, va="bottom")
    ax.axis("off")
    if show:
        plt.show()


# ---------------------------
# Flujo principal
# ---------------------------

def main(
    png_input_param: str = png_input,
    patch_size_param: int = patch_size,
    step_param: int = step,
    max_patches_param: int = max_patches,
    contamination_param: float = contamination,
    n_estimators_param: int = n_estimators,
    random_state_param: int = random_state
):
    """
    Ejecuta el pipeline completo:
      - localiza o usa png_input_param
      - carga la imagen en escala de grises 2D
      - extrae parches con view_as_windows
      - calcula features, entrena IsolationForest y puntúa rareza
      - selecciona top-K y guarda CSV
      - muestra una vista con matplotlib
    """
    # 1) localizar imagen
    if png_input_param == "":
        image_path = find_latest_image(DATA_DIR)
    else:
        image_path = Path(png_input_param)
        if not image_path.exists():
            raise FileNotFoundError(f"Imagen especificada no encontrada: {image_path}")

    # 2) cargar imagen grayscale 2D
    img = load_image_gray(image_path)
    h, w = img.shape[:2]
    print(f"🖼️ Usando imagen: {image_path}  ({w}x{h})")

    # validaciones de parámetros
    if patch_size_param <= 0 or step_param <= 0:
        raise ValueError("patch_size y step deben ser enteros positivos.")
    if patch_size_param > h or patch_size_param > w:
        raise ValueError(f"patch_size={patch_size_param} es mayor que el tamaño de la imagen ({h}x{w}).")

    # 3) extraer parches (vista)
    patches, H, W = extract_patches(img, patch_size_param, step_param)
    total_patches = patches.shape[0]
    print(f"Se generaron {total_patches} parches (rejilla {H}x{W}).")

    # 4) muestreo de índices para control de memoria/tiempo
    idx_all = np.arange(total_patches)
    if total_patches > max_patches_param:
        # Seleccionamos aleatoriamente max_patches_param índices para entrenar
        rng = np.random.default_rng(random_state_param)
        idx_all = rng.choice(idx_all, size=max_patches_param, replace=False)
        print(f"Reduciendo a {len(idx_all)} parches aleatorios para entrenamiento (max_patches={max_patches_param}).")

    # 5) construir matriz de características
    feats = compute_feature_matrix(patches, idx_all)
    print(f"Matriz de características: {feats.shape} (n_samples x n_features)")

    # 6) entrenar IsolationForest y obtener puntuaciones
    scores, iso_model = run_isolation_forest(feats, contamination_param, n_estimators_param, random_state_param)
    print("IsolationForest entrenado. Calculando scores de anomalía...")

    # 7) seleccionar top-K detecciones y convertir a coordenadas en píxeles
    detections = topk_detections(scores, idx_all, H, W, step_param, patch_size_param)
    print(f"Seleccionados {len(detections)} parches anómalos (top-K).")

    # 8) guardar CSV (si no hay detecciones, no guardar)
    if len(detections) == 0:
        print("No se detectaron parches anómalos.")
    else:
        out_csv = DATA_DIR / (image_path.stem + "_iso_detections.csv")
        save_detections_csv(detections, out_csv)
        print(f"📁 CSV guardado en: {out_csv}")

    # 9) vista rápida
    plot_detections(img, detections, figsize=(9, 9), show=True)


# Permitir ejecución directa
if __name__ == "__main__":
    main()

