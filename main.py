# main.py
# 🌌 Cosmic Zoom Analysis - Flujo principal

from pathlib import Path
from cosmic_utils import fits_to_png, export_detections_csv, image_to_folium_map
from cosmic_detection import run_sigma_detection
from cosmic_unsupervised import run_unsupervised_detection


def main():
    """
    Ejecuta el flujo completo de análisis astronómico:
    1. Convierte un archivo FITS a PNG.
    2. Aplica detección de regiones (simple o no supervisada).
    3. Exporta los resultados a CSV.
    4. Genera un mapa HTML interactivo.
    """
    data_dir = Path("./cosmic_zoom_data")
    data_dir.mkdir(exist_ok=True, parents=True)

    fits_file = data_dir / "sample.fits"
    png_out = data_dir / "sample.png"
    csv_out = data_dir / "sample_detections.csv"
    html_out = data_dir / "sample_cosmic_map.html"

    # 1️⃣ Convertir FITS → PNG
    print("🔭 Convirtiendo FITS a PNG...")
    fits_to_png(fits_file, png_out)

    # 2️⃣ Detección (elige método)
    print("✨ Aplicando detección de regiones...")
    # Puedes usar uno de los dos métodos:
    # detections = run_sigma_detection(png_out)        # método clásico por umbral sigma
    detections = run_unsupervised_detection(png_out)  # método no supervisado con Isolation Forest

    # 3️⃣ Exportar resultados
    print("💾 Exportando detecciones a CSV...")
    export_detections_csv(detections, csv_out)

    # 4️⃣ Crear mapa HTML
    print("🗺️ Generando mapa interactivo...")
    image_to_folium_map(png_out, detections, html_out)

    print(f"\n✅ Análisis completado con éxito.")
    print(f"📁 Resultados guardados en: {data_dir}")


if __name__ == "__main__":
    main()

