"""Replica de TextVectorization sin TensorFlow.

El modelo de la Evaluacion 3 usa:
    TextVectorization(max_tokens=6500, output_mode='int', output_sequence_length=45)
con los valores por defecto standardize='lower_and_strip_punctuation' y
split='whitespace'. Esta funcion reproduce exactamente ese comportamiento
leyendo el vocabulario desde un archivo JSON, para que el servicio no dependa
de TensorFlow.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

LARGO = 45  # output_sequence_length del modelo de la EV3
ID_RELLENO = 0  # '' en el vocabulario
ID_DESCONOCIDO = 1  # '[UNK]' en el vocabulario

# Mismo conjunto de caracteres que elimina 'lower_and_strip_punctuation'
# (string.punctuation de Python, que es lo que usa Keras internamente).
PUNTUACION = re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]")


def cargar_vocabulario(ruta: str | Path = None) -> list[str]:
    ruta = Path(ruta) if ruta else Path(__file__).with_name("vocabulario.json")
    vocabulario = json.loads(ruta.read_text(encoding="utf-8"))
    if vocabulario[0] != "" or vocabulario[1] != "[UNK]":
        raise ValueError("El vocabulario debe empezar con '' y '[UNK]'")
    return vocabulario


def construir_indice(vocabulario: list[str]) -> dict[str, int]:
    return {palabra: i for i, palabra in enumerate(vocabulario)}


def normalizar(texto: str) -> list[str]:
    """lower_and_strip_punctuation + split por espacios en blanco."""
    return PUNTUACION.sub("", texto.lower()).split()


def vectorizar(texto: str, indice: dict[str, int], largo: int = LARGO) -> np.ndarray:
    """Devuelve un arreglo int32 de forma (1, largo), con relleno al final."""
    palabras = normalizar(texto)
    ids = [indice.get(p, ID_DESCONOCIDO) for p in palabras][:largo]
    ids += [ID_RELLENO] * (largo - len(ids))
    return np.array([ids], dtype=np.int32)


def vectorizar_lote(textos, indice: dict[str, int], largo: int = LARGO) -> np.ndarray:
    return np.concatenate([vectorizar(t, indice, largo) for t in textos], axis=0)
