"""Paso 3b - Mide los modelos podados con el interprete de TFLite.

03_podar.py midio la latencia de los modelos podados en Keras, mientras que el
resto de las variantes se midio con el interprete de TFLite. Comparar 1,2 ms
(Keras) contra 0,12 ms (TFLite) en la misma tabla mezcla dos cosas distintas y
hace que los podados parezcan lentos por estar podados.

Este script vuelve a medir podado_50.tflite y podado_80.tflite con el mismo
procedimiento que las demas variantes y actualiza resultados/poda.json,
conservando las latencias de Keras en campos aparte.

    python optimizacion\\03b_latencia_podados.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

comun.un_hilo()

import numpy as np


def main():
    x_test = np.load(comun.ARTEFACTOS / "x_test.npy")
    y_test = np.load(comun.ARTEFACTOS / "y_test.npy")
    poda = comun.leer("poda")
    base = comun.leer("base")

    for etiqueta, datos in poda.items():
        nivel = int(datos["sparsity_objetivo"] * 100)
        ruta = comun.ARTEFACTOS / f"podado_{nivel}.tflite"
        if not ruta.is_file():
            print(f"[aviso] falta {ruta.name}")
            continue

        print(f"== {etiqueta} ==")
        predecir, _ = comun.interprete_tflite(ruta)
        acc, _ = comun.accuracy_tflite(predecir, x_test, y_test)
        lat = comun.medir_latencia(predecir, x_test[:1])

        datos["latencia_keras_media_ms"] = datos["latencia_media_ms"]
        datos["latencia_keras_p95_ms"] = datos["latencia_p95_ms"]
        datos["accuracy_keras"] = datos["accuracy"]
        datos["latencia_media_ms"] = lat[0]
        datos["latencia_p95_ms"] = lat[1]
        datos["accuracy_tflite"] = acc

        print(f"  accuracy con el interprete TFLite: {acc:.4f} "
              f"(en Keras era {datos['accuracy_keras']:.4f})")
        print(f"  latencia TFLite: media {lat[0]:.3f} ms | p95 {lat[1]:.3f} ms")
        print(f"  latencia Keras : media {datos['latencia_keras_media_ms']:.3f} ms | "
              f"p95 {datos['latencia_keras_p95_ms']:.3f} ms")

    comun.guardar("poda", poda)

    print("\n== Lo que la poda aporto sobre la cuantificacion sola ==")
    try:
        dr = comun.leer("cuantificacion")["TFLite dynamic range"]
        print(f"  TFLite dynamic range sin podar: {dr['tamano_kb']:.1f} KB | "
              f"gzip {dr['tamano_gzip_kb']:.1f} KB")
        for etiqueta, d in poda.items():
            print(f"  {etiqueta:14s}              : {d['tamano_kb']:.1f} KB | "
                  f"gzip {d['tamano_gzip_kb']:.1f} KB")
        print("\n  Mismo tamano en disco, menos tamano comprimido: la poda quito")
        print("  informacion, no bytes. Solo serviria con un formato disperso.")
    except (FileNotFoundError, KeyError):
        pass


if __name__ == "__main__":
    main()
