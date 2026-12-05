"""Verificacion del vectorizado (requerimiento funcional 5).

Comprueba que vectorizador.py (sin TensorFlow) produce EXACTAMENTE los mismos
indices que el TextVectorization guardado dentro del modelo de la EV3:

  1. sobre los 900 comentarios de X_test
  2. sobre casos construidos a mano con tildes, mayusculas, signos de
     puntuacion ASCII, signos de apertura del espanol (¿ ¡) y comentarios
     mas largos que las 45 posiciones

Requiere TensorFlow (solo se ejecuta en el equipo de desarrollo, no en el
servidor). Ejecutar desde la raiz del proyecto:
    python verificacion/verificar_vectorizado.py
"""
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "optimizacion"))
sys.path.insert(0, str(RAIZ / "servicio"))

import comun

comun.un_hilo()

import numpy as np
import tensorflow as tf

from vectorizador import LARGO, cargar_vocabulario, construir_indice, normalizar, vectorizar_lote

CASOS_BORDE = [
    "Excelente calidad, sí claro, se rompió al primer uso",
    "¿Qué maravilla de equipo? ¡funciona impecable!",
    "LLEGÓ RÁPIDO Y ES EXCELENTE",
    "cumple lo básico... nada especial",
    "El envío llegó roto; nadie responde (horrible)",
    "ñandú ÑANDÚ Ñandú",
    "producto-con-guiones y_guion_bajo",
    "comentario con    varios     espacios\ty un tabulador",
    " ".join(["palabra"] * 60),  # mas largo que las 45 posiciones
    "123 456 el 7mo producto",
    "la wea fea",
    "",  # el servicio lo rechaza, pero el vectorizador debe ser consistente
]


def main():
    modelo = comun.cargar_modelo_ev3()
    tv = modelo.get_layer("text_vectorization")
    vocabulario = cargar_vocabulario(comun.ARTEFACTOS / "vocabulario.json")
    indice = construir_indice(vocabulario)
    assert list(tv.get_vocabulary()) == vocabulario, (
        "El vocabulario del archivo no coincide con el del modelo"
    )
    print(f"Vocabulario: {len(vocabulario)} entradas (coincide con el modelo)")

    fallos = 0

    # --- 1. X_test completo ---------------------------------------------- #
    textos_test = np.load(comun.ARTEFACTOS / "textos_test.npy", allow_pickle=True)
    textos_test = np.array([str(t) for t in textos_test])
    esperado = tv(tf.constant(textos_test[:, None])).numpy().astype(np.int32)
    obtenido = vectorizar_lote(textos_test, indice, LARGO)
    iguales = int((esperado == obtenido).all(axis=1).sum())
    print(f"\nX_test: {iguales}/{len(textos_test)} comentarios con indices identicos")
    if iguales != len(textos_test):
        fallos += 1
        malos = np.where(~(esperado == obtenido).all(axis=1))[0][:5]
        for i in malos:
            print(f"  DIFERENCIA en {i}: {textos_test[i]!r}")
            print(f"    TextVectorization: {esperado[i][:15]}")
            print(f"    vectorizador.py  : {obtenido[i][:15]}")

    # --- 2. casos borde --------------------------------------------------- #
    print("\nCasos con tildes, puntuacion y textos largos:")
    for texto in CASOS_BORDE:
        esp = tv(tf.constant([[texto]])).numpy().astype(np.int32)[0]
        obt = vectorizar_lote(np.array([texto]), indice, LARGO)[0]
        ok = bool((esp == obt).all())
        marca = "ok  " if ok else "FALLA"
        if not ok:
            fallos += 1
        resumen = texto if len(texto) <= 48 else texto[:45] + "..."
        print(f"  [{marca}] {resumen!r}")
        if not ok:
            print(f"      TextVectorization: {esp[:15]}")
            print(f"      vectorizador.py  : {obt[:15]}")
        elif texto:
            print(f"           tokens: {normalizar(texto)[:8]}")

    # --- 3. accuracy extremo a extremo con el vectorizado propio ---------- #
    print("\nAccuracy con el vectorizado del servicio (debe ser igual a la base):")
    y_test = np.load(comun.ARTEFACTOS / "y_test.npy")
    nucleo = tf.keras.models.load_model(comun.ARTEFACTOS / "nucleo.keras", compile=False)
    acc_propio = comun.accuracy(nucleo.predict(obtenido, verbose=0).argmax(1), y_test)
    acc_tf = comun.accuracy(nucleo.predict(esperado, verbose=0).argmax(1), y_test)
    print(f"  TextVectorization: {acc_tf:.4f}")
    print(f"  vectorizador.py  : {acc_propio:.4f}")
    if abs(acc_propio - acc_tf) > 1e-9:
        fallos += 1

    salida = {
        "comentarios_identicos": iguales,
        "total_comentarios": len(textos_test),
        "accuracy_textvectorization": acc_tf,
        "accuracy_vectorizador_propio": acc_propio,
        "casos_borde": len(CASOS_BORDE),
        "fallos": fallos,
    }
    comun.guardar("verificacion_vectorizado", salida)
    print("\nRESULTADO:", "vectorizado equivalente" if fallos == 0 else f"{fallos} fallo(s)")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
