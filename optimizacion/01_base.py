"""Paso 1 - Linea base (requerimiento funcional 1).

Mide sobre X_test: accuracy, cantidad de parametros, tamano en disco y
latencia por comentario (media y p95). Declara el equipo usado.

Como el .keras incluye el estado del optimizador, la referencia justa de
tamano de inferencia es el modelo convertido a TFLite float32 SIN optimizar:
este script tambien lo genera.

Salidas:
  artefactos/vocabulario.json       vocabulario del TextVectorization
  artefactos/x_test.npy, y_test.npy X_test vectorizado (int32) y etiquetas
  artefactos/x_train.npy, y_train.npy  para el fine-tuning de la poda
  artefactos/base_float32.tflite    referencia de tamano
  artefactos/nucleo.keras           nucleo numerico (entrada int32)
  resultados/base.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

comun.un_hilo()  # 1 hilo: debe ir antes de cualquier operacion de TF

import numpy as np
import tensorflow as tf


def main():
    comun.ARTEFACTOS.mkdir(exist_ok=True)
    print("== Linea base ==")
    print("Equipo:", json.dumps(comun.equipo(), ensure_ascii=False))

    # --- datos y modelo de la EV3 ---------------------------------------- #
    textos_train, y_train, textos_test, y_test = comun.cargar_split()
    print(f"\nSplit EV3: train={len(textos_train)}  test={len(textos_test)}")

    modelo = comun.cargar_modelo_ev3()
    tv = modelo.get_layer("text_vectorization")
    vocabulario = list(tv.get_vocabulary())
    (comun.ARTEFACTOS / "vocabulario.json").write_text(
        json.dumps(vocabulario, ensure_ascii=False, indent=0), encoding="utf-8"
    )
    print(f"Vocabulario: {len(vocabulario)} entradas "
          f"(max_tokens era 6500 -> {6500 - len(vocabulario)} filas del "
          f"Embedding nunca se usan)")

    # --- X_test / X_train vectorizados (int32) --------------------------- #
    x_test = comun.vectorizar_con_tf(modelo, textos_test)
    x_train = comun.vectorizar_con_tf(modelo, textos_train)
    np.save(comun.ARTEFACTOS / "x_test.npy", x_test)
    np.save(comun.ARTEFACTOS / "y_test.npy", y_test)
    np.save(comun.ARTEFACTOS / "x_train.npy", x_train)
    np.save(comun.ARTEFACTOS / "y_train.npy", y_train)
    np.save(comun.ARTEFACTOS / "textos_test.npy", textos_test)

    # --- nucleo numerico: mismas capas, entrada int32 -------------------- #
    nucleo = comun.nucleo_numerico(modelo)
    nucleo.save(comun.ARTEFACTOS / "nucleo.keras")
    parametros = int(nucleo.count_params())

    # --- accuracy: modelo completo y nucleo deben coincidir -------------- #
    probs_completo = modelo.predict(tf.constant(textos_test[:, None]), verbose=0)
    probs_nucleo = nucleo.predict(x_test, verbose=0)
    acc_completo = comun.accuracy(probs_completo.argmax(1), y_test)
    acc_nucleo = comun.accuracy(probs_nucleo.argmax(1), y_test)
    iguales = bool((probs_completo.argmax(1) == probs_nucleo.argmax(1)).all())
    print(f"\nAccuracy modelo completo (texto): {acc_completo:.4f}")
    print(f"Accuracy nucleo numerico (int32): {acc_nucleo:.4f}")
    print(f"Nucleo predice la misma clase que el modelo completo: {iguales}")
    assert iguales, "El nucleo no reproduce el modelo completo: revisar la mascara"

    # --- latencia: un comentario por invocacion, 1 hilo ------------------ #
    @tf.function(input_signature=[tf.TensorSpec((1, 1), tf.string)])
    def predecir_texto(x):
        return modelo(x, training=False)

    @tf.function(input_signature=[tf.TensorSpec((1, comun.LARGO), tf.int32)])
    def predecir_ids(x):
        return nucleo(x, training=False)

    uno_texto = tf.constant([[textos_test[0]]])
    uno_ids = x_test[:1]
    lat_texto = comun.medir_latencia(predecir_texto, uno_texto)
    lat_ids = comun.medir_latencia(predecir_ids, tf.constant(uno_ids))
    print(f"\nLatencia .keras completo (texto -> clase): "
          f"media {lat_texto[0]:.2f} ms | p95 {lat_texto[1]:.2f} ms")
    print(f"Latencia nucleo (ids -> clase)          : "
          f"media {lat_ids[0]:.2f} ms | p95 {lat_ids[1]:.2f} ms")

    # --- referencia de tamano: TFLite float32 SIN optimizar -------------- #
    clon = comun.clonar_batch_fijo(nucleo)
    conv = tf.lite.TFLiteConverter.from_keras_model(clon)
    conv.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,  # la LSTM con mascara necesita ops de TF
    ]
    ruta_f32 = comun.ARTEFACTOS / "base_float32.tflite"
    ruta_f32.write_bytes(conv.convert())
    print(f"\nTFLite float32 (referencia): {comun.tamano_kb(ruta_f32):.1f} KB")

    datos = {
        "equipo": comun.equipo(),
        "variante": "Base (.keras EV3)",
        "accuracy": acc_completo,
        "accuracy_nucleo": acc_nucleo,
        "parametros": parametros,
        "vocabulario": len(vocabulario),
        "embedding_filas_sin_uso": 6500 - len(vocabulario),
        "tamano_keras_kb": comun.tamano_kb(comun.MODELO_EV3),
        "tamano_referencia_tflite_f32_kb": comun.tamano_kb(ruta_f32),
        "tamano_referencia_tflite_f32_gzip_kb": comun.tamano_gzip_kb(ruta_f32),
        "latencia_media_ms": lat_texto[0],
        "latencia_p95_ms": lat_texto[1],
        "latencia_nucleo_media_ms": lat_ids[0],
        "latencia_nucleo_p95_ms": lat_ids[1],
        "criterios": {
            "accuracy_minima": round(acc_completo - 0.02, 4),
            "p95_maxima_ms": 20.0,
            "tamano_maximo_kb": round(comun.tamano_kb(ruta_f32) * 0.5, 1),
        },
    }
    comun.guardar("base", datos)
    print("\nCriterios de aceptacion derivados de esta base:")
    for k, v in datos["criterios"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
