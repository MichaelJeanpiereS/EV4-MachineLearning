"""Prueba decisiva: la LSTM del modelo cargado, ¿aplica o no la mascara?

Alimenta las mismas capas por dos caminos explicitos y compara ambos contra lo
que devuelve modelo.predict():

  CON mascara : lstm(embeddings, mask=ids != 0)  -> ignora el relleno
  SIN mascara : lstm(embeddings)                 -> procesa las 45 posiciones

El camino que coincida con modelo.predict() es el que el modelo esta usando
de verdad. Y el accuracy de cada uno dice cual corresponde a la EV3.

    python optimizacion\\test_mascara.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

comun.un_hilo()

import numpy as np
import tensorflow as tf


def main():
    import keras

    print(f"tensorflow {tf.__version__} | keras {keras.__version__}\n")

    x_test = np.load(comun.ARTEFACTOS / "x_test.npy")
    y_test = np.load(comun.ARTEFACTOS / "y_test.npy")
    textos_test = np.load(comun.ARTEFACTOS / "textos_test.npy", allow_pickle=True)
    textos_test = np.array([str(t) for t in textos_test])

    modelo = comun.cargar_modelo_ev3()
    emb = modelo.get_layer("embedding")
    lstm = modelo.get_layer("lstm")
    densa = modelo.get_layer("dense")
    salida = modelo.get_layer("dense_1")

    print(f"lstm.supports_masking = {lstm.supports_masking}")
    print(f"embedding.mask_zero   = {emb.mask_zero}\n")

    def recorrer(con_mascara, lote=300):
        partes = []
        for i in range(0, len(x_test), lote):
            ids = tf.constant(x_test[i:i + lote])
            # tf.gather evita que Keras adjunte la mascara implicita:
            # asi el camino "sin mascara" es realmente sin mascara.
            vectores = tf.gather(emb.embeddings, ids)
            if con_mascara:
                h = lstm(vectores, mask=tf.not_equal(ids, 0))
            else:
                h = lstm(vectores)
            partes.append(salida(densa(h)).numpy())
        return np.concatenate(partes)

    probs_modelo = modelo.predict(tf.constant(textos_test[:, None]), verbose=0)
    probs_con = recorrer(True)
    probs_sin = recorrer(False)

    def acc(p):
        return float((p.argmax(1) == y_test).mean())

    print("== Accuracy sobre X_test ==")
    print(f"  modelo.predict()           : {acc(probs_modelo):.4f}")
    print(f"  CON mascara (ignora relleno): {acc(probs_con):.4f}")
    print(f"  SIN mascara (45 posiciones) : {acc(probs_sin):.4f}")
    print(f"  informado en la EV3         : 0.9956")

    def parecido(a, b):
        return (
            float((a.argmax(1) == b.argmax(1)).mean()),
            float(np.abs(a - b).max()),
        )

    print("\n== ¿A cual de los dos caminos equivale modelo.predict()? ==")
    for nombre, p in (("CON mascara", probs_con), ("SIN mascara", probs_sin)):
        clase, dif = parecido(probs_modelo, p)
        print(f"  {nombre}: misma clase en {clase:.1%} de los casos | "
              f"diferencia maxima {dif:.2e}")

    print("\n== Veredicto ==")
    if acc(probs_con) > acc(probs_sin) + 0.005:
        print("  La mascara SI importa, y el modelo cargado no la esta aplicando.")
        print("  Hay que forzarla al reconstruir el nucleo: ese es el modelo de la EV3.")
    else:
        print("  La mascara no explica la diferencia: hay que buscar en otra parte.")


if __name__ == "__main__":
    main()
