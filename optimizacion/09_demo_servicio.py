"""Paso 5b - Evidencia de la ejecucion del servicio (requerimiento funcional 5).

Levanta el servicio en proceso y lo consulta con los comentarios propios de la
Evaluacion 3 (al menos 5) mas los casos de entrada invalida. Guarda la salida
en resultados/evidencia_servicio.md para pegar en el informe.

No necesita TensorFlow. Ejecutar con el servicio ya armado en servicio/:
    python optimizacion/09_demo_servicio.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

sys.path.insert(0, str(comun.RAIZ / "servicio"))

from fastapi.testclient import TestClient

from app import app  # noqa: E402

cliente = TestClient(app)


def main():
    propios = comun.RAIZ / "pruebas" / "comentarios_propios.json"
    casos = json.loads(propios.read_text(encoding="utf-8")) if propios.is_file() else []
    if not casos:
        sys.exit("Falta pruebas/comentarios_propios.json: ejecuta 07_preparar_ci.py")

    salud = cliente.get("/salud").json()
    lineas = ["# Evidencia de ejecucion del servicio", "", "## GET /salud", "",
              "```json", json.dumps(salud, indent=2, ensure_ascii=False), "```", "",
              "## POST /clasificar - comentarios propios de la Evaluacion 3", "",
              "| # | Comentario | Esperado | Modelo | Acierta | p(bueno) | p(malo) | p(neutro) | ms |",
              "|---|---|---|---|---|---|---|---|---|"]

    aciertos = 0
    for i, c in enumerate(casos, 1):
        r = cliente.post("/clasificar", json={"texto": c["texto"]}).json()
        ok = r["clase"] == c["esperado"]
        aciertos += ok
        p = r["probabilidades"]
        lineas.append(
            f"| {i} | {c['texto']} | {c['esperado']} | {r['clase']} | "
            f"{'si' if ok else 'no'} | {p['bueno']:.4f} | {p['malo']:.4f} | "
            f"{p['neutro']:.4f} | {r['latencia_ms']:.2f} |"
        )
        print(f"{i:2d}. {c['texto'][:60]:60s} -> {r['clase']:6s} "
              f"({'ok' if ok else 'ERROR, esperado ' + c['esperado']})")

    lineas += ["", f"Aciertos: {aciertos}/{len(casos)}", "",
               "## Entradas invalidas", "",
               "| Entrada | Codigo HTTP |", "|---|---|"]
    for etiqueta, cuerpo in [("texto vacio", {"texto": ""}),
                             ("solo espacios", {"texto": "   "}),
                             ("sin el campo texto", {}),
                             ("mas de 1000 caracteres", {"texto": "a " * 900})]:
        codigo = cliente.post("/clasificar", json=cuerpo).status_code
        lineas.append(f"| {etiqueta} | {codigo} |")
        print(f"  {etiqueta}: HTTP {codigo}")

    comun.SALIDA.mkdir(exist_ok=True)
    ruta = comun.SALIDA / "evidencia_servicio.md"
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"\n[guardado] resultados/evidencia_servicio.md")


if __name__ == "__main__":
    main()
