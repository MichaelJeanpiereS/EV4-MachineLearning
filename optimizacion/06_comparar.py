"""Paso 3 - Tabla comparativa unica y decision (requerimiento 3).

Junta todas las variantes medidas y evalua los tres criterios de aceptacion:
  Calidad : accuracy no mas de 2 pp por debajo de la base
  Velocidad: latencia p95 <= 20 ms con 1 hilo
  Recursos: tamano <= 50 % del TFLite float32 sin optimizar

Genera resultados/comparacion.csv y resultados/comparacion.md (para pegar en
el informe) y propone la variante ganadora.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comun

P95_MAX = 20.0
CAIDA_MAX_PP = 2.0
TAMANO_MAX_PCT = 50.0

COLUMNAS = [
    "Variante", "Accuracy X_test", "Δ vs base (pp)", "Tamaño (KB)",
    "Tamaño gzip (KB)", "% vs referencia", "Latencia media (ms)",
    "Latencia p95 (ms)", "¿Cumple los 3 criterios?",
]


def recolectar():
    base = comun.leer("base")
    filas = [{
        "variante": "Base (.keras EV3, incluye optimizador)",
        "accuracy": base["accuracy"],
        "delta_accuracy_pp": 0.0,
        "tamano_kb": base["tamano_keras_kb"],
        "tamano_gzip_kb": None,
        "porcentaje_vs_referencia": None,
        "latencia_media_ms": base["latencia_media_ms"],
        "latencia_p95_ms": base["latencia_p95_ms"],
        "referencia": True,
    }, {
        "variante": "Núcleo Keras (entrada int32, sin vectorizador)",
        "accuracy": base["accuracy_nucleo"],
        "delta_accuracy_pp": round((base["accuracy_nucleo"] - base["accuracy"]) * 100, 2),
        "tamano_kb": None,
        "tamano_gzip_kb": None,
        "porcentaje_vs_referencia": None,
        "latencia_media_ms": base["latencia_nucleo_media_ms"],
        "latencia_p95_ms": base["latencia_nucleo_p95_ms"],
        "referencia": True,
    }, {
        "variante": "TFLite float32 sin optimizar (referencia de tamaño)",
        "accuracy": base.get("tflite_f32_accuracy", base["accuracy_nucleo"]),
        "delta_accuracy_pp": round(
            (base.get("tflite_f32_accuracy", base["accuracy_nucleo"]) - base["accuracy"]) * 100, 2),
        "tamano_kb": base["tamano_referencia_tflite_f32_kb"],
        "tamano_gzip_kb": base["tamano_referencia_tflite_f32_gzip_kb"],
        "porcentaje_vs_referencia": 100.0,
        "latencia_media_ms": base.get("tflite_f32_latencia_media_ms"),
        "latencia_p95_ms": base.get("tflite_f32_latencia_p95_ms"),
        "referencia": True,
    }]

    for nombre in ("cuantificacion", "poda", "onnx", "recorte_embedding"):
        try:
            datos = comun.leer(nombre)
        except FileNotFoundError:
            print(f"[aviso] falta resultados/{nombre}.json — ejecuta ese paso")
            continue
        for v in datos.values():
            v = dict(v)
            v.setdefault("referencia", False)
            filas.append(v)
    return base, filas


def cumple(fila, base):
    if fila.get("referencia"):
        return None
    razones = []
    if fila.get("delta_accuracy_pp") is None or fila["delta_accuracy_pp"] < -CAIDA_MAX_PP:
        razones.append("calidad")
    if fila.get("latencia_p95_ms") is None or fila["latencia_p95_ms"] > P95_MAX:
        razones.append("velocidad")
    pct = fila.get("porcentaje_vs_referencia")
    if pct is None or pct > TAMANO_MAX_PCT:
        razones.append("recursos")
    return razones


def fmt(x, d=2):
    return "—" if x is None else f"{x:.{d}f}"


def main():
    base, filas = recolectar()
    print(f"Base: accuracy {base['accuracy']:.4f} | "
          f"referencia de tamaño {base['tamano_referencia_tflite_f32_kb']:.1f} KB "
          f"(máximo permitido {base['tamano_referencia_tflite_f32_kb'] * 0.5:.1f} KB)")

    candidatas = []
    tabla = []
    for f in filas:
        razones = cumple(f, base)
        if razones is None:
            veredicto = "(referencia)"
        elif not razones:
            veredicto = "Sí"
            candidatas.append(f)
        else:
            veredicto = "No: " + ", ".join(razones)
        tabla.append([
            f["variante"],
            f"{f['accuracy']:.4f}" if f.get("accuracy") is not None else "—",
            fmt(f.get("delta_accuracy_pp")),
            fmt(f.get("tamano_kb"), 1),
            fmt(f.get("tamano_gzip_kb"), 1),
            fmt(f.get("porcentaje_vs_referencia"), 1),
            fmt(f.get("latencia_media_ms")),
            fmt(f.get("latencia_p95_ms")),
            veredicto,
        ])

    comun.SALIDA.mkdir(exist_ok=True)
    with (comun.SALIDA / "comparacion.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNAS)
        w.writerows(tabla)

    anchos = [max(len(str(r[i])) for r in [COLUMNAS] + tabla) for i in range(len(COLUMNAS))]
    lineas = [
        "| " + " | ".join(c.ljust(anchos[i]) for i, c in enumerate(COLUMNAS)) + " |",
        "|" + "|".join("-" * (a + 2) for a in anchos) + "|",
    ] + ["| " + " | ".join(str(c).ljust(anchos[i]) for i, c in enumerate(r)) + " |" for r in tabla]
    md = "\n".join(lineas)
    (comun.SALIDA / "comparacion.md").write_text(md + "\n", encoding="utf-8")
    print("\n" + md)

    print("\n== Variantes que cumplen los tres criterios ==")
    if not candidatas:
        print("Ninguna. Indiquen en el informe cuál criterio no se cumple y por qué "
              "igualmente eligen esa variante.")
    else:
        # Entre las que cumplen: menor tamaño, y a igualdad de tamaño menor p95.
        orden = sorted(candidatas, key=lambda f: (f["tamano_kb"], f["latencia_p95_ms"]))
        for f in orden:
            extra = ""
            if f.get("necesita_select_tf_ops"):
                extra = "  [necesita TensorFlow en el servidor]"
            print(f"  {f['variante']}: {f['tamano_kb']:.1f} KB | "
                  f"p95 {f['latencia_p95_ms']:.2f} ms | "
                  f"accuracy {f['accuracy']:.4f}{extra}")
        sugerida = next(
            (f for f in orden if not f.get("necesita_select_tf_ops")), orden[0]
        )
        print(f"\nSugerencia (menor tamaño que no obliga a instalar TensorFlow): "
              f"{sugerida['variante']}")
        print("La decisión final y su justificación son de la dupla.")

    print(f"\n[guardado] resultados/comparacion.csv y comparacion.md")


if __name__ == "__main__":
    main()
