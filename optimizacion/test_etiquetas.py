"""Prueba decisiva 2: ¿las etiquetas del CSV son las que vio el modelo al entrenar?

Un modelo que entreno hasta converger acierta casi todo SU PROPIO conjunto de
entrenamiento. Si falla un porcentaje parecido en train y en test, y con el
mismo sesgo, entonces no es que generalice mal: es que las etiquetas actuales
no son las que aprendio.

    python optimizacion\\test_etiquetas.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

comun.un_hilo()

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix


def main():
    textos_train, y_train, textos_test, y_test = comun.cargar_split()
    modelo = comun.cargar_modelo_ev3()

    resultados = {}
    for nombre, textos, y in (("TRAIN (3.060)", textos_train, y_train),
                              ("TEST  (900)", textos_test, y_test)):
        probs = modelo.predict(tf.constant(textos[:, None]), verbose=0, batch_size=256)
        pred = probs.argmax(1)
        acc = float((pred == y).mean())
        resultados[nombre] = (pred, y, textos, probs, acc)
        print(f"{nombre}: accuracy {acc:.4f}  ({int((pred == y).sum())}/{len(y)})")

    print("\nUn modelo convergido deberia estar sobre 0.99 en TRAIN.")
    print("Si TRAIN y TEST fallan parecido, el problema son las etiquetas.\n")

    pred, y, textos, probs, _ = resultados["TRAIN (3.060)"]
    print("== Matriz de confusion en TRAIN (filas = etiqueta del CSV, col = modelo) ==")
    mc = confusion_matrix(y, pred)
    print("            " + "".join(f"{c:>9s}" for c in comun.CLASES))
    for i, c in enumerate(comun.CLASES):
        print(f"  {c:9s} " + "".join(f"{v:9d}" for v in mc[i]))

    # --- en que plantillas se concentran los desacuerdos de TRAIN -------- #
    df = pd.read_csv(comun.CSV, encoding="utf-8-sig").fillna("")
    meta = {t: (tipo, tono) for t, tipo, tono
            in zip(df["comentario"], df["tipo"], df["tono"])}
    total_por_tipo = df["tipo"].value_counts().to_dict()

    fallos = np.where(pred != y)[0]
    print(f"\n== {len(fallos)} desacuerdos en TRAIN ==\n")
    conteo = {}
    for i in fallos:
        tipo, _ = meta.get(str(textos[i]), ("?", "?"))
        clave = (tipo, comun.CLASES[y[i]], comun.CLASES[pred[i]])
        conteo[clave] = conteo.get(clave, 0) + 1

    print("  plantilla                 CSV dice -> modelo dice    casos")
    for (tipo, real, pre), n in sorted(conteo.items(), key=lambda x: -x[1])[:20]:
        print(f"  {tipo:24s}  {real:7s} -> {pre:7s}  {n:5d}"
              f"   (de {total_por_tipo.get(tipo, 0)} con esa plantilla)")

    print("\n  Ejemplos (confianza del modelo en SU etiqueta):")
    for i in fallos[:10]:
        tipo, _ = meta.get(str(textos[i]), ("?", "?"))
        print(f"    CSV={comun.CLASES[y[i]]:7s} modelo={comun.CLASES[pred[i]]:7s} "
              f"conf={probs[i].max():.3f}  [{tipo}]")
        print(f"      {str(textos[i])[:95]}")

    acc_tr = resultados["TRAIN (3.060)"][4]
    acc_te = resultados["TEST  (900)"][4]
    print("\n== Veredicto ==")
    if acc_tr < 0.99 and abs(acc_tr - acc_te) < 0.03:
        print("  El modelo falla en TRAIN casi tanto como en TEST: no es un problema")
        print("  de generalizacion. Las etiquetas del CSV actual NO son las que vio")
        print("  al entrenar. El CSV se regenero despues del entrenamiento.")
    elif acc_tr > 0.99:
        print("  El modelo domina TRAIN: las etiquetas son las correctas y la caida")
        print("  en TEST es real. Hay que buscar la explicacion en otra parte.")
    else:
        print("  Resultado intermedio: revisar los desacuerdos uno por uno.")


if __name__ == "__main__":
    main()
