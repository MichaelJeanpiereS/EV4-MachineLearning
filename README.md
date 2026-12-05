# EV4 - Clasificador de comentarios en modo produccion

Lleva el modelo LSTM de la Evaluacion 3 (`modelo-comentarios.keras`) a produccion:
mide una linea base, aplica cuantificacion, poda y ONNX, compara las variantes,
expone la elegida como servicio HTTP y protege su calidad con integracion continua.

Dupla: Sebastian Obreque y Michael Leon - Machine Learning TIEL26

## Datos del modelo heredado de la EV3

| Dato | Valor |
|---|---|
| Arquitectura | TextVectorization -> Embedding(mask_zero) -> LSTM(48) -> Dense(24, relu) -> Dense(3, softmax) |
| Largo de secuencia | 45 |
| `max_tokens` configurado | 6.500 |
| Vocabulario realmente aprendido | **1.258** entradas |
| Parametros | 224.803, de los cuales 208.000 (92,5 %) son del Embedding |
| Accuracy informada en la EV3 | 99,56 % sobre 900 comentarios |

> Dos cosas condicionan toda la EV4:
> 1. El vectorizador va **dentro** del modelo, asi que primero hay que separarlo
>    en vectorizador + nucleo numerico (`01_base.py` lo hace).
> 2. El Embedding reserva 6.500 filas pero solo 1.258 se pueden usar: 5.242 filas
>    de pesos aleatorios que nunca se consultan. Recortarlas es exacto, no
>    aproximado (`05_recorte_embedding.py`).

## Estructura

```
optimizacion/   scripts de medicion, optimizacion y comparacion (requieren TensorFlow)
servicio/       app.py + vectorizador.py + vocabulario.json + modelo.onnx  (sin TensorFlow)
pruebas/        pytest: formato, entradas invalidas, accuracy, latencia, tamano
verificacion/   equivalencia del vectorizado contra TextVectorization
resultados/     JSON y tablas generadas por los scripts
artefactos/     modelos intermedios y X_test vectorizado (no se versionan)
.github/workflows/ci.yml   pipeline de integracion continua
```

## Preparacion

```bash
# El modelo y el CSV de la EV3 deben quedar en entrenamiento/
mkdir -p entrenamiento
cp .../modelo-comentarios.keras entrenamiento/
cp .../comentarios_productos_v2.csv entrenamiento/
cp .../pruebas_externas.csv entrenamiento/

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Orden de ejecucion

```bash
python optimizacion/01_base.py              # linea base + referencia TFLite float32
python optimizacion/02_cuantizar.py         # TFLite dynamic range y float16
python optimizacion/03_podar.py             # poda 50 % y 80 % con fine-tuning
python optimizacion/04_onnx.py              # ONNX + verificacion contra Keras
python optimizacion/05_recorte_embedding.py # recorte del Embedding (sin perdida)
python optimizacion/06_comparar.py          # tabla unica + criterios de aceptacion
python verificacion/verificar_vectorizado.py  # equivalencia del vectorizado
python optimizacion/07_preparar_ci.py       # casos fijos y umbrales del pipeline
```

Despues de `06_comparar.py`, copiar la variante elegida al servicio:

```bash
cp artefactos/modelo_recortado.onnx servicio/modelo.onnx   # o la que elijan
cp artefactos/vocabulario.json servicio/vocabulario.json
```

## Levantar el servicio

```bash
cd servicio
uvicorn app:app --host 0.0.0.0 --port 8000
```

```bash
curl http://localhost:8000/salud

curl -X POST http://localhost:8000/clasificar \
  -H "Content-Type: application/json" \
  -d '{"texto":"llego rapido y es excelente"}'
```

Respuesta:

```json
{
  "clase": "bueno",
  "probabilidades": {"bueno": 0.9xxx, "malo": 0.0xxx, "neutro": 0.0xxx},
  "tokens_reconocidos": 5,
  "latencia_ms": 1.2
}
```

Documentacion interactiva en <http://localhost:8000/docs>.

## Pruebas e integracion continua

```bash
python optimizacion/09_demo_servicio.py   # evidencia con los comentarios de la EV3
pytest -q                                  # las mismas pruebas que corre el pipeline
```

Para la evidencia del pipeline fallido que pide el enunciado:

```bash
python optimizacion/08_provocar_regresion.py --degradar   # push -> pipeline rojo
python optimizacion/08_provocar_regresion.py --restaurar  # push -> pipeline verde
```

## Criterios de aceptacion

| Criterio | Umbral |
|---|---|
| Calidad | accuracy sobre X_test no mas de 2 pp bajo la base |
| Velocidad | latencia p95 por comentario <= 20 ms con 1 hilo |
| Recursos | tamano del artefacto <= 50 % del TFLite float32 sin optimizar |

Todas las cifras del informe salen de `resultados/*.json`, medidas en el equipo
declarado por `01_base.py`.
