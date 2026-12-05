"""Paso 6b - Provoca una regresion a proposito (requerimiento funcional 6).

El enunciado pide evidencia de una ejecucion fallida que demuestre que el
pipeline detecta una regresion. Este script genera un modelo degradado:
poda por magnitud al 95 % SIN fine-tuning, exportado a ONNX con el mismo
nombre que usa el servicio.

Uso:
    python optimizacion/08_provocar_regresion.py --degradar   # rompe el modelo
    python optimizacion/08_provocar_regresion.py --restaurar  # lo deja bien

Flujo para la evidencia:
    1. push con el modelo bueno       -> pipeline verde   (captura 1)
    2. --degradar, commit y push      -> pipeline rojo    (captura 2)
    3. --restaurar, commit y push     -> pipeline verde   (captura 3)

Lo que debe fallar es test_accuracy_minima: el servicio responde con el
formato correcto y rapido, pero clasifica mal. Es exactamente el tipo de
regresion que no se ve "probando a mano" que el servicio responde.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

comun.un_hilo()

import numpy as np
import tensorflow as tf

SERVICIO = comun.RAIZ / "servicio"
DESTINO = SERVICIO / "modelo.onnx"
RESPALDO = SERVICIO / "modelo.onnx.bueno"
SPARSITY = 0.95


def degradar():
    import tf2onnx

    if not RESPALDO.exists():
        shutil.copy2(DESTINO, RESPALDO)
        print(f"Respaldo del modelo bueno en {RESPALDO.name}")

    nucleo = tf.keras.models.load_model(
        comun.ARTEFACTOS / "nucleo_recortado.keras"
        if (comun.ARTEFACTOS / "nucleo_recortado.keras").exists()
        else comun.ARTEFACTOS / "nucleo.keras",
        compile=False,
    )
    pesos = []
    for w in nucleo.get_weights():
        if w.ndim >= 2:
            w = w * (np.abs(w) > np.quantile(np.abs(w), SPARSITY)).astype("float32")
        pesos.append(w)
    nucleo.set_weights(pesos)

    x_test = np.load(comun.ARTEFACTOS / "x_test.npy")
    y_test = np.load(comun.ARTEFACTOS / "y_test.npy")
    acc = comun.accuracy(nucleo.predict(x_test, verbose=0).argmax(1), y_test)
    print(f"Modelo podado al {SPARSITY:.0%} sin fine-tuning: accuracy {acc:.4f} "
          f"(el azar seria {1 / len(comun.CLASES):.4f})")

    largo = nucleo.input_shape[1]

    @tf.function(input_signature=[tf.TensorSpec((None, largo), tf.int32, name="entrada")])
    def f(x):
        return nucleo(x, training=False)

    tf2onnx.convert.from_function(
        f, input_signature=f.input_signature, opset=17, output_path=str(DESTINO)
    )
    print(f"\n{DESTINO.name} reemplazado por la version degradada.")
    print("Haz commit y push: el pipeline debe fallar en test_accuracy_minima.")


def restaurar():
    if not RESPALDO.exists():
        sys.exit(f"No hay respaldo en {RESPALDO}. Vuelve a ejecutar 04_onnx.py "
                 f"o 05_recorte_embedding.py y copia el .onnx a servicio/.")
    shutil.copy2(RESPALDO, DESTINO)
    print(f"{DESTINO.name} restaurado desde el respaldo. Haz commit y push: "
          f"el pipeline debe volver a verde.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--degradar", action="store_true")
    g.add_argument("--restaurar", action="store_true")
    a = p.parse_args()
    degradar() if a.degradar else restaurar()
