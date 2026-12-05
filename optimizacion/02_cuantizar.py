"""Paso 2a - Cuantificacion post-entrenamiento a TFLite (requerimiento 2.a).

Genera dos variantes y las evalua sobre X_test con el interprete de TFLite:
  - dynamic range (pesos a int8, activaciones en float en tiempo de ejecucion)
  - float16 (opcional)

La LSTM con batch dinamico no se convierte (TensorListReserve), por eso se
clona el nucleo con batch_size = 1.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

comun.un_hilo()

import numpy as np
import tensorflow as tf


def main():
    base = comun.leer("base")
    x_test = np.load(comun.ARTEFACTOS / "x_test.npy")
    y_test = np.load(comun.ARTEFACTOS / "y_test.npy")
    nucleo = tf.keras.models.load_model(comun.ARTEFACTOS / "nucleo.keras", compile=False)
    clon = comun.clonar_batch_fijo(nucleo)

    variantes = {}
    for nombre, kwargs in [
        ("TFLite dynamic range", {"optimizaciones": [tf.lite.Optimize.DEFAULT]}),
        ("TFLite float16", {"optimizaciones": [tf.lite.Optimize.DEFAULT], "float16": True}),
    ]:
        archivo = "dr" if "dynamic" in nombre else "f16"
        ruta = comun.ARTEFACTOS / f"modelo_{archivo}.tflite"
        print(f"\n== {nombre} ==")
        flex = comun.convertir_tflite(clon, ruta, **kwargs)

        predecir, _ = comun.interprete_tflite(ruta)
        acc, pred = comun.accuracy_tflite(predecir, x_test, y_test)
        lat = comun.medir_latencia(predecir, x_test[:1])

        variantes[nombre] = {
            "variante": nombre,
            "archivo": ruta.name,
            "necesita_select_tf_ops": flex,
            "accuracy": acc,
            "delta_accuracy_pp": round((acc - base["accuracy"]) * 100, 2),
            "parametros": base["parametros"],
            "tamano_kb": comun.tamano_kb(ruta),
            "tamano_gzip_kb": comun.tamano_gzip_kb(ruta),
            "porcentaje_vs_referencia": round(
                100 * comun.tamano_kb(ruta) / base["tamano_referencia_tflite_f32_kb"], 1
            ),
            "latencia_media_ms": lat[0],
            "latencia_p95_ms": lat[1],
        }
        v = variantes[nombre]
        print(f"  accuracy {acc:.4f} ({v['delta_accuracy_pp']:+.2f} pp)")
        print(f"  tamano   {v['tamano_kb']:.1f} KB "
              f"({v['porcentaje_vs_referencia']}% de la referencia)")
        print(f"  latencia media {lat[0]:.2f} ms | p95 {lat[1]:.2f} ms")
        if flex:
            print("  [ojo] necesita SELECT_TF_OPS -> el servidor requeriria "
                  "TensorFlow: argumento a favor de ONNX")

    comun.guardar("cuantificacion", variantes)


if __name__ == "__main__":
    main()
