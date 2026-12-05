"""Utilidades compartidas por los scripts de medicion y optimizacion.

Reconstruye exactamente el escenario de la Evaluacion 3:
  - mismo CSV (4.500 comentarios)
  - mismo split estratificado con semilla 42 (20 % test, luego 15 % val)
  - mismo vectorizador (TextVectorization guardado dentro del .keras)

Importante: 1 hilo de CPU. La configuracion de hilos de TensorFlow debe
hacerse ANTES de ejecutar cualquier operacion, por eso se llama en 'un_hilo()'
al inicio de cada script.
"""
from __future__ import annotations

import gzip
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

# En Windows la consola puede no aceptar caracteres como "Δ" o "ñ" cuando la
# salida se redirige a un archivo. Esto evita UnicodeEncodeError.
for _flujo in (sys.stdout, sys.stderr):
    try:
        _flujo.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

RAIZ = Path(__file__).resolve().parent.parent
MODELO_EV3 = RAIZ / "entrenamiento" / "modelo-comentarios.keras"
CSV = RAIZ / "entrenamiento" / "comentarios_productos_v2.csv"
SALIDA = RAIZ / "resultados"
ARTEFACTOS = RAIZ / "artefactos"
CLASES = ["bueno", "malo", "neutro"]
LARGO = 45  # output_sequence_length de la EV3
SEMILLA = 42


def un_hilo() -> None:
    """Fija 1 hilo de CPU. Llamar antes de cualquier operacion de TF."""
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)


# --------------------------------------------------------------------------- #
# Datos y split (identicos a la EV3)
# --------------------------------------------------------------------------- #
def cargar_split():
    """Devuelve (textos_train, y_train, textos_test, y_test) como en la EV3."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(CSV, encoding="utf-8-sig").fillna("")
    assert len(df) == 4500, f"El CSV deberia tener 4500 filas, tiene {len(df)}"
    textos = df["comentario"].to_numpy(dtype=str)
    etiquetas = df["sentimiento"].map({c: i for i, c in enumerate(CLASES)}).to_numpy()

    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx, test_size=0.20, stratify=etiquetas, random_state=SEMILLA
    )
    train_idx, _ = train_test_split(
        train_idx, test_size=0.15, stratify=etiquetas[train_idx], random_state=SEMILLA
    )
    return (
        textos[train_idx],
        etiquetas[train_idx],
        textos[test_idx],
        etiquetas[test_idx],
    )


def cargar_modelo_ev3():
    """Carga el modelo completo de la EV3 (entrada de texto)."""
    import tensorflow as tf

    return tf.keras.models.load_model(MODELO_EV3, compile=False)


def nucleo_numerico(modelo):
    """Separa el modelo en: vectorizador (TextVectorization) + nucleo numerico.

    El nucleo recibe int32 de forma (None, 45) y reutiliza las MISMAS capas
    (y por lo tanto los mismos pesos) del modelo de la EV3. Se mantiene
    mask_zero=True en el Embedding: sin la mascara, la LSTM procesaria los
    ceros de relleno y la prediccion cambiaria.
    """
    from tensorflow import keras

    entrada = keras.Input(shape=(LARGO,), dtype="int32", name="entrada")
    x = modelo.get_layer("embedding")(entrada)
    x = modelo.get_layer("lstm")(x)
    x = modelo.get_layer("dense")(x)
    salida = modelo.get_layer("dense_1")(x)
    return keras.Model(entrada, salida, name="nucleo")


def clonar_batch_fijo(nucleo, vocab_size=None):
    """Clona el nucleo con batch_size=1, requisito para convertir a TFLite.

    Sin batch fijo el conversor falla con TensorListReserve (la LSTM con
    batch dinamico no se convierte).
    """
    from tensorflow import keras
    from tensorflow.keras import layers, models

    capas_origen = [c for c in nucleo.layers if not isinstance(c, layers.InputLayer)]
    nuevas = [type(c).from_config(c.get_config()) for c in capas_origen]
    clon = models.Sequential(
        [layers.Input(shape=(LARGO,), batch_size=1, dtype="int32"), *nuevas]
    )
    clon.set_weights(nucleo.get_weights())
    return clon


def vectorizar_con_tf(modelo, textos) -> np.ndarray:
    """Usa el TextVectorization guardado en el modelo (referencia de verdad)."""
    import tensorflow as tf

    tv = modelo.get_layer("text_vectorization")
    return tv(tf.constant(textos[:, None])).numpy().astype(np.int32)


# --------------------------------------------------------------------------- #
# Medicion
# --------------------------------------------------------------------------- #
def medir_latencia(fn, x, n: int = 200, warmup: int = 20):
    """Latencia por comentario en ms: (media, p95). Un comentario por llamada."""
    for _ in range(warmup):
        fn(x)
    tiempos = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(x)
        tiempos.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(tiempos)), float(np.percentile(tiempos, 95))


def accuracy(predicciones: np.ndarray, y: np.ndarray) -> float:
    return float((predicciones == y).mean())


def tamano_kb(ruta) -> float:
    return Path(ruta).stat().st_size / 1024


def tamano_gzip_kb(ruta) -> float:
    datos = Path(ruta).read_bytes()
    return len(gzip.compress(datos, 9)) / 1024


def sparsity_real(pesos: list[np.ndarray]) -> float:
    """Fraccion de pesos en cero, contando solo matrices (ndim >= 2)."""
    ceros = total = 0
    for w in pesos:
        if w.ndim >= 2:
            ceros += int((w == 0).sum())
            total += w.size
    return ceros / total if total else 0.0


def equipo() -> dict:
    """Datos del equipo donde se midio, para declararlos en el informe."""
    import os

    info = {
        "sistema": f"{platform.system()} {platform.release()}",
        "procesador": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "nucleos_logicos": os.cpu_count(),
        "hilos_usados": 1,
    }
    try:  # opcional: pip install psutil
        import psutil

        info["memoria_gb"] = round(psutil.virtual_memory().total / 1024**3, 1)
    except ImportError:
        info["memoria_gb"] = "completar a mano"
    return info


# --------------------------------------------------------------------------- #
# Resultados
# --------------------------------------------------------------------------- #
def guardar(nombre: str, datos: dict) -> None:
    SALIDA.mkdir(exist_ok=True)
    ruta = SALIDA / f"{nombre}.json"
    ruta.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[guardado] {ruta.relative_to(RAIZ)}")


def leer(nombre: str) -> dict:
    return json.loads((SALIDA / f"{nombre}.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# TFLite
# --------------------------------------------------------------------------- #
def convertir_tflite(clon, ruta, optimizaciones=None, float16=False):
    """Convierte a TFLite probando primero solo ops nativas.

    Si la LSTM con mascara no se puede expresar con ops nativas, reintenta
    habilitando SELECT_TF_OPS (ops de TensorFlow). Devuelve que conjunto de
    ops fue necesario: importa para el informe, porque un .tflite que necesita
    SELECT_TF_OPS obliga a instalar TensorFlow en el servidor.
    """
    import tensorflow as tf
    from pathlib import Path

    def intentar(ops):
        conv = tf.lite.TFLiteConverter.from_keras_model(clon)
        conv.target_spec.supported_ops = ops
        if optimizaciones:
            conv.optimizations = optimizaciones
        if float16:
            conv.target_spec.supported_types = [tf.float16]
        return conv.convert()

    try:
        datos = intentar([tf.lite.OpsSet.TFLITE_BUILTINS])
        necesita_flex = False
    except Exception as e:
        print(f"  [aviso] solo ops nativas fallo ({type(e).__name__}); "
              f"se reintenta con SELECT_TF_OPS")
        datos = intentar([tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS])
        necesita_flex = True

    Path(ruta).write_bytes(datos)
    return necesita_flex


def interprete_tflite(ruta):
    """Devuelve (fn_predecir, interprete) con 1 hilo."""
    import tensorflow as tf

    interprete = tf.lite.Interpreter(model_path=str(ruta), num_threads=1)
    interprete.allocate_tensors()
    i_in = interprete.get_input_details()[0]["index"]
    i_out = interprete.get_output_details()[0]["index"]

    def predecir(x):  # x: int32 (1, LARGO)
        interprete.set_tensor(i_in, x)
        interprete.invoke()
        return interprete.get_tensor(i_out)

    return predecir, interprete


def accuracy_tflite(predecir, x_test, y_test):
    """Evalua el .tflite comentario por comentario (batch fijo = 1)."""
    pred = np.empty(len(x_test), dtype=int)
    for i in range(len(x_test)):
        pred[i] = int(predecir(x_test[i : i + 1]).argmax())
    return accuracy(pred, y_test), pred
