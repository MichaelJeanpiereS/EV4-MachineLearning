"""Paso 2b - Poda por magnitud (requerimiento 2.b).

Dos niveles de sparsity (50 % y 80 %), reportando:
  - accuracy SIN fine-tuning y CON fine-tuning
  - sparsity real obtenida
  - tamano en disco y tamano comprimido con gzip

La poda pone pesos en cero pero no elimina estructuras: el archivo sigue
guardando los ceros, por eso se informa tambien el tamano gzip (los ceros se
comprimen muy bien) y por eso el tiempo de respuesta no baja.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

comun.un_hilo()

import numpy as np
import tensorflow as tf

NIVELES = [0.50, 0.80]
EPOCAS_FINETUNING = 3


def podar(modelo, sparsity):
    """Pone a cero el 'sparsity' de los pesos de menor magnitud.

    Solo matrices (ndim >= 2): los sesgos y los estados no se podan.
    Devuelve las mascaras para volver a aplicarlas despues de cada epoca.
    """
    nuevos, mascaras = [], []
    for w in modelo.get_weights():
        if w.ndim >= 2:
            umbral = np.quantile(np.abs(w), sparsity)
            mascara = (np.abs(w) > umbral).astype("float32")
        else:
            mascara = np.ones_like(w)
        nuevos.append(w * mascara)
        mascaras.append(mascara)
    modelo.set_weights(nuevos)
    return mascaras


def main():
    base = comun.leer("base")
    x_train = np.load(comun.ARTEFACTOS / "x_train.npy")
    y_train = np.load(comun.ARTEFACTOS / "y_train.npy")
    x_test = np.load(comun.ARTEFACTOS / "x_test.npy")
    y_test = np.load(comun.ARTEFACTOS / "y_test.npy")

    variantes = {}
    for nivel in NIVELES:
        etiqueta = f"Podado {int(nivel * 100)} %"
        print(f"\n== {etiqueta} ==")
        tf.keras.utils.set_random_seed(comun.SEMILLA)

        nucleo = tf.keras.models.load_model(
            comun.ARTEFACTOS / "nucleo.keras", compile=False
        )
        podado = tf.keras.models.clone_model(nucleo)
        podado.set_weights(nucleo.get_weights())
        podado.compile(
            optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
        )

        mascaras = podar(podado, nivel)
        acc_sin = float(podado.evaluate(x_test, y_test, verbose=0)[1])
        print(f"  sparsity real: {comun.sparsity_real(podado.get_weights()):.4f}")
        print(f"  accuracy SIN fine-tuning: {acc_sin:.4f}")

        for epoca in range(EPOCAS_FINETUNING):
            podado.fit(x_train, y_train, epochs=1, batch_size=32, verbose=0)
            # volver a aplicar las mascaras: el optimizador "despierta" los ceros
            podado.set_weights([w * m for w, m in zip(podado.get_weights(), mascaras)])
            acc_e = float(podado.evaluate(x_test, y_test, verbose=0)[1])
            print(f"  epoca {epoca + 1}: accuracy {acc_e:.4f}")

        acc_con = float(podado.evaluate(x_test, y_test, verbose=0)[1])
        sparsity = comun.sparsity_real(podado.get_weights())
        ruta = comun.ARTEFACTOS / f"podado_{int(nivel * 100)}.keras"
        podado.save(ruta)

        # tamano del artefacto de inferencia: TFLite float32 del modelo podado
        clon = comun.clonar_batch_fijo(podado)
        ruta_tfl = comun.ARTEFACTOS / f"podado_{int(nivel * 100)}.tflite"
        flex = comun.convertir_tflite(clon, ruta_tfl, optimizaciones=[tf.lite.Optimize.DEFAULT])

        @tf.function(input_signature=[tf.TensorSpec((1, comun.LARGO), tf.int32)])
        def predecir(x):
            return podado(x, training=False)

        lat = comun.medir_latencia(predecir, tf.constant(x_test[:1]))

        variantes[etiqueta] = {
            "variante": f"{etiqueta} + fine-tuning",
            "sparsity_objetivo": nivel,
            "sparsity_real": sparsity,
            "accuracy_sin_finetuning": acc_sin,
            "accuracy": acc_con,
            "delta_accuracy_pp": round((acc_con - base["accuracy"]) * 100, 2),
            "parametros": int(podado.count_params()),
            "parametros_no_cero": int(
                sum((w != 0).sum() for w in podado.get_weights())
            ),
            "tamano_keras_kb": comun.tamano_kb(ruta),
            "tamano_keras_gzip_kb": comun.tamano_gzip_kb(ruta),
            "tamano_kb": comun.tamano_kb(ruta_tfl),
            "tamano_gzip_kb": comun.tamano_gzip_kb(ruta_tfl),
            "necesita_select_tf_ops": flex,
            "porcentaje_vs_referencia": round(
                100 * comun.tamano_kb(ruta_tfl) / base["tamano_referencia_tflite_f32_kb"], 1
            ),
            "latencia_media_ms": lat[0],
            "latencia_p95_ms": lat[1],
            "epocas_finetuning": EPOCAS_FINETUNING,
        }
        v = variantes[etiqueta]
        print(f"  accuracy CON fine-tuning: {acc_con:.4f} "
              f"({v['delta_accuracy_pp']:+.2f} pp)")
        print(f"  tamano .keras {v['tamano_keras_kb']:.1f} KB | "
              f"gzip {v['tamano_keras_gzip_kb']:.1f} KB")
        print(f"  tamano .tflite {v['tamano_kb']:.1f} KB | "
              f"gzip {v['tamano_gzip_kb']:.1f} KB")
        print(f"  latencia media {lat[0]:.2f} ms | p95 {lat[1]:.2f} ms")

    comun.guardar("poda", variantes)
    print("\nNota para el informe: comparen 'tamano_kb' con 'tamano_gzip_kb'. "
          "La diferencia muestra que la poda no reduce el archivo en disco, "
          "solo lo hace mas comprimible.")


if __name__ == "__main__":
    main()
