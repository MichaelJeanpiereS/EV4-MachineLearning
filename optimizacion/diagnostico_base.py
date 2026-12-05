"""Diagnostico: por que el modelo da 96,56 % y no el 99,56 % informado en la EV3.

Imprime la matriz de confusion actual para compararla con matriz_confusion_v2.png
y lista los comentarios mal clasificados con su tipo y tono, para ver si los
errores son sistematicos (una familia de plantillas) o dispersos (numericos).

    python optimizacion\\diagnostico_base.py

Y una segunda vez con oneDNN desactivado, para descartar diferencias de
redondeo en las operaciones vectorizadas:

    $env:TF_ENABLE_ONEDNN_OPTS=0 ; python optimizacion\\diagnostico_base.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

comun.un_hilo()

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix


def main():
    import keras

    print("== Versiones ==")
    print(f"  tensorflow {tf.__version__} | keras {keras.__version__} "
          f"| numpy {np.__version__}")
    print(f"  TF_ENABLE_ONEDNN_OPTS = {os.environ.get('TF_ENABLE_ONEDNN_OPTS', '(sin fijar)')}")

    textos_train, y_train, textos_test, y_test = comun.cargar_split()
    modelo = comun.cargar_modelo_ev3()

    probs = modelo.predict(tf.constant(textos_test[:, None]), verbose=0)
    pred = probs.argmax(1)
    acc = (pred == y_test).mean()

    print(f"\n== Resultado ==")
    print(f"  aciertos: {int((pred == y_test).sum())}/900   accuracy: {acc:.4f}")
    print(f"  informado en la EV3: 896/900 = 0.9956")

    print("\n== Matriz de confusion (filas = real, columnas = predicho) ==")
    mc = confusion_matrix(y_test, pred)
    print("            " + "".join(f"{c:>9s}" for c in comun.CLASES))
    for i, c in enumerate(comun.CLASES):
        print(f"  {c:9s} " + "".join(f"{v:9d}" for v in mc[i]))
    print("\n  EV3 (segun matriz_confusion_v2.png):")
    print("            " + "".join(f"{c:>9s}" for c in comun.CLASES))
    for fila, c in zip([[298, 1, 1], [0, 298, 2], [0, 0, 300]], comun.CLASES):
        print(f"  {c:9s} " + "".join(f"{v:9d}" for v in fila))

    print("\n" + classification_report(y_test, pred, target_names=comun.CLASES, digits=3))

    # --- de donde vienen los errores ------------------------------------- #
    df = pd.read_csv(comun.CSV, encoding="utf-8-sig").fillna("")
    por_texto = {t: (tipo, tono) for t, tipo, tono
                 in zip(df["comentario"], df["tipo"], df["tono"])}

    fallos = np.where(pred != y_test)[0]
    print(f"== {len(fallos)} comentarios mal clasificados ==\n")
    tipos, tonos = {}, {}
    for i in fallos:
        texto = str(textos_test[i])
        tipo, tono = por_texto.get(texto, ("?", "?"))
        tipos[tipo] = tipos.get(tipo, 0) + 1
        tonos[tono] = tonos.get(tono, 0) + 1

    print("  Por tipo de plantilla:")
    for k, v in sorted(tipos.items(), key=lambda x: -x[1]):
        print(f"    {v:3d}  {k}")
    print("\n  Por tono:")
    for k, v in sorted(tonos.items(), key=lambda x: -x[1]):
        print(f"    {v:3d}  {k}")

    print("\n  Los primeros 15, con la confianza del modelo:")
    for i in fallos[:15]:
        texto = str(textos_test[i])
        tipo, _ = por_texto.get(texto, ("?", "?"))
        print(f"    real={comun.CLASES[y_test[i]]:7s} pred={comun.CLASES[pred[i]]:7s} "
              f"conf={probs[i].max():.3f}  [{tipo}]")
        print(f"      {texto[:95]}")

    confianzas = probs.max(1)
    print(f"\n  Confianza media: aciertos {confianzas[pred == y_test].mean():.4f} | "
          f"errores {confianzas[fallos].mean():.4f}")
    print("\n  Si los errores se concentran en pocas plantillas y con confianza alta,")
    print("  es una diferencia real de comportamiento, no ruido numerico.")


if __name__ == "__main__":
    main()
