"""Pruebas automaticas del servicio (requerimiento funcional 6).

Verifican, en cada push:
  1. formato de la respuesta de /clasificar y de /salud
  2. rechazo de entradas invalidas (texto vacio o solo espacios)
  3. accuracy sobre un subconjunto FIJO de X_test
  4. latencia p95 por comentario
  5. tamano del artefacto del modelo

Los umbrales viven en pruebas/umbrales.json y estan justificados en el informe.

Ejecutar:  pytest -q
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "servicio"))

from app import RUTA_MODELO, app  # noqa: E402

cliente = TestClient(app)

UMBRALES = json.loads((Path(__file__).parent / "umbrales.json").read_text(encoding="utf-8"))
ACC_MIN = UMBRALES["accuracy_minima"]
LAT_P95_MAX_MS = UMBRALES["latencia_p95_maxima_ms"]
TAM_MAX_KB = UMBRALES["tamano_maximo_kb"]

CASOS = json.loads((Path(__file__).parent / "casos_fijos.json").read_text(encoding="utf-8"))
CLASES = {"bueno", "malo", "neutro"}
N_LATENCIA = int(os.environ.get("N_LATENCIA", 200))


def pedir(texto: str):
    respuesta = cliente.post("/clasificar", json={"texto": texto})
    assert respuesta.status_code == 200, respuesta.text
    return respuesta.json()


# --- 1. formato ------------------------------------------------------------ #
def test_salud_responde():
    r = cliente.get("/salud")
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["estado"] == "ok"
    assert cuerpo["clases"] == ["bueno", "malo", "neutro"]
    assert cuerpo["largo_secuencia"] == 45


def test_formato_de_la_respuesta():
    r = pedir("excelente producto, llego rapido")
    assert r["clase"] in CLASES
    assert set(r["probabilidades"]) == CLASES
    assert all(0.0 <= p <= 1.0 for p in r["probabilidades"].values())
    assert abs(sum(r["probabilidades"].values()) - 1) < 1e-2
    assert r["clase"] == max(r["probabilidades"], key=r["probabilidades"].get)


# --- 2. entradas invalidas ------------------------------------------------- #
@pytest.mark.parametrize("texto", ["", "   ", "\t\n"])
def test_entradas_invalidas_son_rechazadas(texto):
    assert cliente.post("/clasificar", json={"texto": texto}).status_code == 422


def test_falta_el_campo_texto():
    assert cliente.post("/clasificar", json={}).status_code == 422


def test_texto_demasiado_largo():
    assert cliente.post("/clasificar", json={"texto": "a " * 900}).status_code == 422


# --- 3. accuracy sobre subconjunto fijo de X_test -------------------------- #
def test_accuracy_minima():
    aciertos = sum(pedir(c["texto"])["clase"] == c["esperado"] for c in CASOS)
    accuracy = aciertos / len(CASOS)
    print(f"\naccuracy sobre {len(CASOS)} casos fijos: {accuracy:.4f} "
          f"(minimo {ACC_MIN})")
    assert accuracy >= ACC_MIN, (
        f"Regresion de calidad: {accuracy:.4f} < {ACC_MIN}"
    )


# --- 4. latencia ----------------------------------------------------------- #
def test_latencia_p95():
    texto = CASOS[0]["texto"]
    pedir(texto)  # calentamiento
    tiempos = []
    for _ in range(N_LATENCIA):
        t0 = time.perf_counter()
        pedir(texto)
        tiempos.append((time.perf_counter() - t0) * 1000)
    p95 = float(np.percentile(tiempos, 95))
    print(f"\nlatencia media {np.mean(tiempos):.2f} ms | p95 {p95:.2f} ms "
          f"(maximo {LAT_P95_MAX_MS} ms)")
    assert p95 <= LAT_P95_MAX_MS, f"Regresion de velocidad: p95 {p95:.2f} ms"


# --- 5. tamano del modelo -------------------------------------------------- #
def test_tamano_del_modelo():
    kb = RUTA_MODELO.stat().st_size / 1024
    print(f"\ntamano de {RUTA_MODELO.name}: {kb:.1f} KB (maximo {TAM_MAX_KB} KB)")
    assert kb <= TAM_MAX_KB, f"Regresion de recursos: {kb:.1f} KB > {TAM_MAX_KB} KB"
