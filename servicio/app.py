"""Servicio de clasificacion de comentarios (requerimiento funcional 5).

Endpoints:
    GET  /salud       estado del servicio y datos del modelo cargado
    POST /clasificar  {"texto": "..."} -> clase y probabilidades

No depende de TensorFlow: usa ONNX Runtime para inferir y replica el
vectorizado de TextVectorization leyendo el vocabulario desde
vocabulario.json (ver vectorizador.py).

Ejecutar:
    uvicorn app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from vectorizador import LARGO, cargar_vocabulario, construir_indice, vectorizar

AQUI = Path(__file__).resolve().parent
RUTA_MODELO = Path(os.environ.get("RUTA_MODELO", AQUI / "modelo.onnx"))
RUTA_VOCAB = Path(os.environ.get("RUTA_VOCAB", AQUI / "vocabulario.json"))
CLASES = ["bueno", "malo", "neutro"]  # mismo orden que en el entrenamiento de la EV3

# --- carga unica al arrancar ---------------------------------------------- #
VOCABULARIO = cargar_vocabulario(RUTA_VOCAB)
INDICE = construir_indice(VOCABULARIO)

_opciones = ort.SessionOptions()
_opciones.intra_op_num_threads = 1  # el servidor tiene 1 vCPU
_opciones.inter_op_num_threads = 1
SESION = ort.InferenceSession(
    str(RUTA_MODELO), _opciones, providers=["CPUExecutionProvider"]
)
NOMBRE_ENTRADA = SESION.get_inputs()[0].name

app = FastAPI(
    title="Clasificador de comentarios",
    description="Clasifica comentarios de productos en bueno, malo o neutro.",
    version="1.0.0",
)


class Comentario(BaseModel):
    texto: str = Field(min_length=1, max_length=1000, description="Comentario a clasificar")

    @field_validator("texto")
    @classmethod
    def no_solo_espacios(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("El texto no puede estar vacio ni contener solo espacios")
        return v


@app.get("/salud")
def salud():
    return {
        "estado": "ok",
        "modelo": RUTA_MODELO.name,
        "tamano_modelo_kb": round(RUTA_MODELO.stat().st_size / 1024, 1),
        "vocabulario": len(VOCABULARIO),
        "largo_secuencia": LARGO,
        "clases": CLASES,
        "hilos": 1,
    }


@app.post("/clasificar")
def clasificar(c: Comentario):
    t0 = time.perf_counter()
    ids = vectorizar(c.texto, INDICE, LARGO)
    probabilidades = SESION.run(None, {NOMBRE_ENTRADA: ids})[0][0]
    indice = int(probabilidades.argmax())
    return {
        "clase": CLASES[indice],
        "probabilidades": {
            clase: round(float(p), 4) for clase, p in zip(CLASES, probabilidades)
        },
        "tokens_reconocidos": int((ids != 0).sum()),
        "latencia_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
