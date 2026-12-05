"""Paso 2d (extra) - Recorte del Embedding: optimizacion SIN perdida.

Hallazgo de la EV3: TextVectorization se configuro con max_tokens=6500, pero el
vocabulario aprendido tiene solo 1.258 entradas. El Embedding guarda 6.500 x 32
pesos y 5.242 de esas filas NUNCA se usan, porque el vectorizador no puede
emitir un indice mayor a 1.257 (todo lo desconocido va al indice 1 = [UNK]).

El Embedding es 208.000 de los 224.803 parametros del modelo (92,5 %). Recortarlo
a las filas realmente usadas es exacto, no aproximado: la prediccion no cambia
en ningun caso. Esta variante se mide igual que las demas y se combina con
cuantificacion y ONNX.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

comun.un_hilo()

import numpy as np
import onnxruntime as ort
import tensorflow as tf

def construir_recortado(nucleo, n_vocab):
    """Mismo modelo con Embedding de n_vocab filas en vez de 6.500.

    Las capas se reconstruyen desde la configuracion original (from_config),
    asi no se cambia nada mas que el input_dim del Embedding.
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    emb = nucleo.get_layer("embedding")
    pesos_emb = emb.get_weights()[0]
    assert pesos_emb.shape[0] >= n_vocab

    cfg_emb = dict(emb.get_config())
    cfg_emb["input_dim"] = n_vocab
    nuevo_emb = layers.Embedding.from_config(cfg_emb)

    entrada = keras.Input(shape=(comun.LARGO,), dtype="int32", name="entrada")
    x = nuevo_emb(entrada)
    capas = []
    for nombre in ("lstm", "dense", "dense_1"):
        original = nucleo.get_layer(nombre)
        copia = type(original).from_config(original.get_config())
        x = copia(x)
        capas.append((copia, original))
    recortado = keras.Model(entrada, x, name="nucleo_recortado")

    nuevo_emb.set_weights([pesos_emb[:n_vocab]])
    for copia, original in capas:
        copia.set_weights(original.get_weights())
    return recortado


def main():
    base = comun.leer("base")
    x_test = np.load(comun.ARTEFACTOS / "x_test.npy")
    y_test = np.load(comun.ARTEFACTOS / "y_test.npy")
    n_vocab = base["vocabulario"]

    nucleo = tf.keras.models.load_model(comun.ARTEFACTOS / "nucleo.keras", compile=False)
    print(f"== Recorte del Embedding: 6500 -> {n_vocab} filas ==")
    assert int(x_test.max()) < n_vocab, "Hay indices fuera del vocabulario"

    recortado = construir_recortado(nucleo, n_vocab)
    recortado.save(comun.ARTEFACTOS / "nucleo_recortado.keras")

    probs_rec = recortado.predict(x_test, verbose=0)
    probs_ori = nucleo.predict(x_test, verbose=0)
    identico = bool(np.allclose(probs_rec, probs_ori, atol=1e-6))
    misma_clase = bool((probs_rec.argmax(1) == probs_ori.argmax(1)).all())
    acc = comun.accuracy(probs_rec.argmax(1), y_test)
    print(f"  parametros: {base['parametros']:,} -> {recortado.count_params():,}")
    print(f"  salidas identicas al nucleo original: {identico} | "
          f"misma clase: {misma_clase}")
    print(f"  accuracy: {acc:.4f}")

    variantes = {}

    # --- ONNX del recortado ---------------------------------------------- #
    import tf2onnx

    ruta_onnx = comun.ARTEFACTOS / "modelo_recortado.onnx"

    @tf.function(input_signature=[tf.TensorSpec((None, comun.LARGO), tf.int32, name="entrada")])
    def f(x):
        return recortado(x, training=False)

    tf2onnx.convert.from_function(
        f, input_signature=f.input_signature, opset=17, output_path=str(ruta_onnx)
    )
    opciones = ort.SessionOptions()
    opciones.intra_op_num_threads = 1
    opciones.inter_op_num_threads = 1
    sesion = ort.InferenceSession(str(ruta_onnx), opciones, providers=["CPUExecutionProvider"])
    nombre = sesion.get_inputs()[0].name
    probs_onnx = sesion.run(None, {nombre: x_test})[0]
    lat = comun.medir_latencia(lambda x: sesion.run(None, {nombre: x}), x_test[:1])
    acc_onnx = comun.accuracy(probs_onnx.argmax(1), y_test)

    variantes["ONNX recortado"] = {
        "variante": f"ONNX + Embedding recortado ({n_vocab} filas)",
        "archivo": ruta_onnx.name,
        "nombre_entrada": nombre,
        "accuracy": acc_onnx,
        "delta_accuracy_pp": round((acc_onnx - base["accuracy"]) * 100, 2),
        "parametros": int(recortado.count_params()),
        "misma_clase_que_keras": bool((probs_onnx.argmax(1) == probs_ori.argmax(1)).all()),
        "tamano_kb": comun.tamano_kb(ruta_onnx),
        "tamano_gzip_kb": comun.tamano_gzip_kb(ruta_onnx),
        "porcentaje_vs_referencia": round(
            100 * comun.tamano_kb(ruta_onnx) / base["tamano_referencia_tflite_f32_kb"], 1
        ),
        "latencia_media_ms": lat[0],
        "latencia_p95_ms": lat[1],
        "sin_perdida": identico,
        "necesita_tensorflow_en_produccion": False,
    }
    print(f"  ONNX recortado: {variantes['ONNX recortado']['tamano_kb']:.1f} KB "
          f"({variantes['ONNX recortado']['porcentaje_vs_referencia']}% de la referencia) | "
          f"p95 {lat[1]:.2f} ms")

    # --- TFLite dynamic range del recortado ------------------------------ #
    clon = comun.clonar_batch_fijo(recortado)
    ruta_tfl = comun.ARTEFACTOS / "modelo_recortado_dr.tflite"
    flex = comun.convertir_tflite(clon, ruta_tfl, optimizaciones=[tf.lite.Optimize.DEFAULT])
    predecir, _ = comun.interprete_tflite(ruta_tfl)
    acc_tfl, _ = comun.accuracy_tflite(predecir, x_test, y_test)
    lat_tfl = comun.medir_latencia(predecir, x_test[:1])

    variantes["TFLite recortado dr"] = {
        "variante": f"TFLite dynamic range + Embedding recortado",
        "archivo": ruta_tfl.name,
        "necesita_select_tf_ops": flex,
        "accuracy": acc_tfl,
        "delta_accuracy_pp": round((acc_tfl - base["accuracy"]) * 100, 2),
        "parametros": int(recortado.count_params()),
        "tamano_kb": comun.tamano_kb(ruta_tfl),
        "tamano_gzip_kb": comun.tamano_gzip_kb(ruta_tfl),
        "porcentaje_vs_referencia": round(
            100 * comun.tamano_kb(ruta_tfl) / base["tamano_referencia_tflite_f32_kb"], 1
        ),
        "latencia_media_ms": lat_tfl[0],
        "latencia_p95_ms": lat_tfl[1],
    }
    print(f"  TFLite recortado dr: {variantes['TFLite recortado dr']['tamano_kb']:.1f} KB | "
          f"accuracy {acc_tfl:.4f} | p95 {lat_tfl[1]:.2f} ms")

    comun.guardar("recorte_embedding", variantes)


if __name__ == "__main__":
    main()
