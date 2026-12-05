"""Paso 2b - Mide el TFLite float32 sin optimizar (referencia de velocidad).

01_base.py genero base_float32.tflite para usarlo como referencia de TAMANO,
pero no midio su latencia. Sin ese numero no se puede separar cuanto gana la
cuantificacion de cuanto gana el cambio de runtime (Keras -> TFLite).

Comparaciones que habilita, y que son las que pide la pregunta 7.a del enunciado:
  Keras nucleo  -> TFLite float32   = efecto del runtime
  TFLite float32 -> TFLite dynamic  = efecto REAL de la cuantificacion

Agrega los resultados a resultados/base.json.

    python optimizacion\\02b_referencia_tflite.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

comun.un_hilo()

import numpy as np


def main():
    base = comun.leer("base")
    x_test = np.load(comun.ARTEFACTOS / "x_test.npy")
    y_test = np.load(comun.ARTEFACTOS / "y_test.npy")
    ruta = comun.ARTEFACTOS / "base_float32.tflite"

    print("== TFLite float32 sin optimizar ==")
    predecir, _ = comun.interprete_tflite(ruta)
    acc, _ = comun.accuracy_tflite(predecir, x_test, y_test)
    lat = comun.medir_latencia(predecir, x_test[:1])

    base["tflite_f32_accuracy"] = acc
    base["tflite_f32_latencia_media_ms"] = lat[0]
    base["tflite_f32_latencia_p95_ms"] = lat[1]
    comun.guardar("base", base)

    print(f"  accuracy {acc:.4f} | tamano {comun.tamano_kb(ruta):.1f} KB")
    print(f"  latencia media {lat[0]:.3f} ms | p95 {lat[1]:.3f} ms")

    print("\n== De donde viene cada mejora ==")
    k = base["latencia_nucleo_media_ms"]
    print(f"  Keras nucleo (float32)      : {k:.3f} ms")
    print(f"  TFLite float32              : {lat[0]:.3f} ms"
          f"   -> cambio de runtime: {k / lat[0]:.1f}x")
    try:
        dr = comun.leer("cuantificacion")["TFLite dynamic range"]["latencia_media_ms"]
        print(f"  TFLite dynamic range (int8) : {dr:.3f} ms"
              f"   -> cuantificacion: {lat[0] / dr:.2f}x")
        print(f"\n  El tamano baja a {comun.leer('cuantificacion')['TFLite dynamic range']['porcentaje_vs_referencia']}% "
              f"de la referencia, pero la velocidad solo mejora {lat[0] / dr:.2f}x.")
        print("  Esa asimetria es la respuesta a la pregunta 7.a: el Embedding es el")
        print("  92,5 % de los pesos y no participa en ninguna multiplicacion.")
    except (FileNotFoundError, KeyError):
        print("  (ejecuta antes 02_cuantizar.py para comparar con la cuantificada)")


if __name__ == "__main__":
    main()
