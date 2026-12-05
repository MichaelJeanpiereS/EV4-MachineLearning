"""Paso 2c - Conversion a ONNX y ejecucion con ONNX Runtime (requerimiento 2.c).

Verifica que el modelo ONNX predice LA MISMA CLASE que el modelo Keras en
todo X_test, y mide accuracy, tamano y latencia con 1 hilo.

tf2onnx.convert.from_keras falla con Keras 3 (KeyError): se usa from_function.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

comun.un_hilo()

import numpy as np
import onnxruntime as ort
import tensorflow as tf
import tf2onnx


def exportar(nucleo, ruta, largo=comun.LARGO):
    @tf.function(input_signature=[tf.TensorSpec((None, largo), tf.int32, name="entrada")])
    def f(x):
        return nucleo(x, training=False)

    tf2onnx.convert.from_function(
        f, input_signature=f.input_signature, opset=17, output_path=str(ruta)
    )
    return ruta


def sesion_un_hilo(ruta):
    opciones = ort.SessionOptions()
    opciones.intra_op_num_threads = 1
    opciones.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(ruta), opciones, providers=["CPUExecutionProvider"]
    )


def main():
    base = comun.leer("base")
    x_test = np.load(comun.ARTEFACTOS / "x_test.npy")
    y_test = np.load(comun.ARTEFACTOS / "y_test.npy")
    nucleo = tf.keras.models.load_model(comun.ARTEFACTOS / "nucleo.keras", compile=False)

    ruta = comun.ARTEFACTOS / "modelo.onnx"
    print("== Exportando a ONNX ==")
    exportar(nucleo, ruta)
    print(f"  {ruta.name}: {comun.tamano_kb(ruta):.1f} KB")

    sesion = sesion_un_hilo(ruta)
    nombre_entrada = sesion.get_inputs()[0].name
    print(f"  nombre de la entrada: '{nombre_entrada}'")

    # --- equivalencia con Keras en TODO X_test --------------------------- #
    probs_onnx = sesion.run(None, {nombre_entrada: x_test})[0]
    probs_keras = nucleo.predict(x_test, verbose=0)
    misma_clase = bool((probs_onnx.argmax(1) == probs_keras.argmax(1)).all())
    dif_max = float(np.abs(probs_onnx - probs_keras).max())
    print(f"  misma clase que Keras en los {len(x_test)} casos: {misma_clase}")
    print(f"  diferencia maxima de probabilidad: {dif_max:.2e}")

    acc = comun.accuracy(probs_onnx.argmax(1), y_test)

    # --- latencia: un comentario por invocacion -------------------------- #
    uno = x_test[:1]
    lat = comun.medir_latencia(lambda x: sesion.run(None, {nombre_entrada: x}), uno)

    # --- latencia extremo a extremo: vectorizar + inferir ---------------- #
    sys.path.insert(0, str(comun.RAIZ / "servicio"))
    import vectorizador as vec

    indice = vec.construir_indice(vec.cargar_vocabulario(comun.ARTEFACTOS / "vocabulario.json"))
    textos_test = np.load(comun.ARTEFACTOS / "textos_test.npy", allow_pickle=True)
    texto = str(textos_test[0])

    def extremo_a_extremo(_):
        ids = vec.vectorizar(texto, indice, comun.LARGO)
        return sesion.run(None, {nombre_entrada: ids})

    lat_e2e = comun.medir_latencia(extremo_a_extremo, None)

    datos = {
        "ONNX Runtime": {
            "variante": "ONNX Runtime (float32)",
            "archivo": ruta.name,
            "nombre_entrada": nombre_entrada,
            "accuracy": acc,
            "delta_accuracy_pp": round((acc - base["accuracy"]) * 100, 2),
            "parametros": base["parametros"],
            "misma_clase_que_keras": misma_clase,
            "diferencia_maxima_probabilidad": dif_max,
            "tamano_kb": comun.tamano_kb(ruta),
            "tamano_gzip_kb": comun.tamano_gzip_kb(ruta),
            "porcentaje_vs_referencia": round(
                100 * comun.tamano_kb(ruta) / base["tamano_referencia_tflite_f32_kb"], 1
            ),
            "latencia_media_ms": lat[0],
            "latencia_p95_ms": lat[1],
            "latencia_e2e_media_ms": lat_e2e[0],
            "latencia_e2e_p95_ms": lat_e2e[1],
            "necesita_tensorflow_en_produccion": False,
        }
    }
    print(f"  accuracy {acc:.4f} | latencia media {lat[0]:.2f} ms | p95 {lat[1]:.2f} ms")
    print(f"  latencia vectorizar+inferir: media {lat_e2e[0]:.2f} ms | "
          f"p95 {lat_e2e[1]:.2f} ms")
    comun.guardar("onnx", datos)


if __name__ == "__main__":
    main()
