"""Paso 0 - Verifica el entorno antes de medir nada.

Comprueba que esten las librerias con las versiones adecuadas, que los
archivos de la Evaluacion 3 esten en su lugar y que el modelo se pueda abrir.
Si algo falla aqui, falla ahora y no a mitad de una medicion de 15 minutos.

    python optimizacion/00_verificar_entorno.py
"""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

ESPERADO = {
    "tensorflow": "2.21",
    "keras": "3.",
    "tf2onnx": "1.17",
    "onnxruntime": "1.29",
    "numpy": None,
    "pandas": None,
    "sklearn": None,
    "fastapi": None,
    "pydantic": "2.",
    "pytest": None,
    "httpx": None,
}

ARCHIVOS = [
    (comun.MODELO_EV3, "modelo .keras de la EV3"),
    (comun.CSV, "dataset comentarios_productos_v2.csv"),
    (comun.RAIZ / "entrenamiento" / "pruebas_externas.csv", "comentarios externos de la EV3"),
    (comun.RAIZ / "servicio" / "vocabulario.json", "vocabulario del servicio"),
]


def main():
    print("Python:", sys.version.split()[0], "|", sys.platform)
    print(f"Carpeta del proyecto: {comun.RAIZ}\n")

    problemas = []

    print("== Librerias ==")
    for modulo, prefijo in ESPERADO.items():
        try:
            m = importlib.import_module(modulo)
            version = getattr(m, "__version__", "?")
            marca = "ok "
            if prefijo and not str(version).startswith(prefijo):
                marca = "AVISO"
                problemas.append(
                    f"{modulo} {version}: el enunciado se probo con {prefijo}x"
                )
            print(f"  [{marca:5s}] {modulo:12s} {version}")
        except ImportError:
            print(f"  [FALTA] {modulo}")
            problemas.append(f"Falta {modulo}: pip install -r requirements.txt")

    print("\n== Archivos ==")
    for ruta, descripcion in ARCHIVOS:
        if ruta.is_file():
            print(f"  [ok   ] {descripcion}: {comun.tamano_kb(ruta):.1f} KB")
        else:
            print(f"  [FALTA] {descripcion}: se esperaba en {ruta}")
            problemas.append(f"Falta {ruta}")

    if any("Falta" in p for p in problemas):
        print("\nNo se puede continuar hasta resolver lo anterior.")
        return 1

    print("\n== El modelo abre y predice ==")
    comun.un_hilo()
    import tensorflow as tf

    modelo = comun.cargar_modelo_ev3()
    tv = modelo.get_layer("text_vectorization")
    vocabulario = tv.get_vocabulary()
    print(f"  capas: {[c.name for c in modelo.layers]}")
    print(f"  parametros: {modelo.count_params():,}")
    print(f"  vocabulario: {len(vocabulario)} entradas "
          f"(indice 0 = relleno, 1 = {vocabulario[1]})")

    prueba = "llego rapido y es excelente"
    p = modelo.predict(tf.constant([[prueba]]), verbose=0)[0]
    clase = comun.CLASES[int(p.argmax())]
    print(f"  prueba: {prueba!r} -> {clase} ({p.max():.1%})")

    print("\n== Dataset y split ==")
    tr_x, tr_y, te_x, te_y = comun.cargar_split()
    print(f"  train: {len(tr_x)} | test: {len(te_x)}")
    print(f"  test por clase: "
          + ", ".join(f"{c}={int((te_y == i).sum())}"
                      for i, c in enumerate(comun.CLASES)))
    if len(te_x) != 900:
        problemas.append(f"X_test tiene {len(te_x)} casos y deberia tener 900")

    print("\n== Equipo ==")
    for k, v in comun.equipo().items():
        print(f"  {k}: {v}")

    if problemas:
        print("\n== Avisos ==")
        for p_ in problemas:
            print(f"  - {p_}")
        print("\nSon avisos, no bloqueos: pueden continuar, pero anotenlos.")
    else:
        print("\nTodo en orden. Siguiente paso: python optimizacion/01_base.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
