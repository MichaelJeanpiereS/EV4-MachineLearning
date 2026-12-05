"""Paso 6a - Prepara los datos fijos que usara la integracion continua.

Genera:
  pruebas/casos_fijos.json         subconjunto fijo y estratificado de X_test
  pruebas/comentarios_propios.json los comentarios externos de la EV3
  pruebas/umbrales.json            umbrales del pipeline, derivados de las
                                   mediciones reales de la variante elegida

El subconjunto es FIJO (semilla 42) para que el accuracy del pipeline sea
comparable entre ejecuciones: si cambia el subconjunto, cambia el numero y ya
no se puede detectar una regresion.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

import numpy as np

N_POR_CLASE = 50  # 150 comentarios en total
PRUEBAS = comun.RAIZ / "pruebas"


def main():
    y_test = np.load(comun.ARTEFACTOS / "y_test.npy")
    textos_test = np.load(comun.ARTEFACTOS / "textos_test.npy", allow_pickle=True)
    PRUEBAS.mkdir(exist_ok=True)

    rng = np.random.default_rng(comun.SEMILLA)
    elegidos = []
    for clase in range(len(comun.CLASES)):
        idx = np.where(y_test == clase)[0]
        elegidos.extend(rng.choice(idx, size=N_POR_CLASE, replace=False).tolist())
    elegidos.sort()

    casos = [
        {"texto": str(textos_test[i]), "esperado": comun.CLASES[int(y_test[i])]}
        for i in elegidos
    ]
    (PRUEBAS / "casos_fijos.json").write_text(
        json.dumps(casos, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"casos_fijos.json: {len(casos)} comentarios "
          f"({N_POR_CLASE} por clase, semilla {comun.SEMILLA})")

    # --- comentarios propios de la EV3 ----------------------------------- #
    externos = comun.RAIZ / "entrenamiento" / "pruebas_externas.csv"
    if externos.is_file():
        import csv

        with externos.open(encoding="utf-8-sig", newline="") as fh:
            propios = [
                {"texto": r["comentario"], "esperado": r["esperado"],
                 "observacion": r.get("observacion", "")}
                for r in csv.DictReader(fh)
            ]
        (PRUEBAS / "comentarios_propios.json").write_text(
            json.dumps(propios, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(f"comentarios_propios.json: {len(propios)} comentarios de la EV3")

    # --- umbrales derivados de las mediciones ---------------------------- #
    base = comun.leer("base")
    umbrales = {
        "_comentario": (
            "Umbrales del pipeline. Justifiquenlos en el informe: el de accuracy "
            "sale del criterio de calidad (2 pp bajo la base, con holgura por el "
            "tamano del subconjunto), el de p95 del criterio de velocidad y el de "
            "tamano del criterio de recursos (50 % de la referencia TFLite float32)."
        ),
        "accuracy_minima": round(max(0.0, base["accuracy"] - 0.02) - 0.03, 2),
        "latencia_p95_maxima_ms": 20.0,
        "tamano_maximo_kb": round(base["tamano_referencia_tflite_f32_kb"] * 0.5, 1),
        "referencia_tflite_f32_kb": base["tamano_referencia_tflite_f32_kb"],
        "accuracy_base": base["accuracy"],
    }
    (PRUEBAS / "umbrales.json").write_text(
        json.dumps(umbrales, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("umbrales.json:")
    for k, v in umbrales.items():
        if not k.startswith("_"):
            print(f"  {k}: {v}")
    print("\nRevisen el umbral de accuracy: con 150 casos, un solo error vale "
          "0,67 pp. El margen extra evita que el pipeline falle por ruido.")


if __name__ == "__main__":
    main()
