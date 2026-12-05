# Evidencia de ejecucion del servicio

## GET /salud

```json
{
  "estado": "ok",
  "modelo": "modelo.onnx",
  "tamano_modelo_kb": 242.8,
  "vocabulario": 1258,
  "largo_secuencia": 45,
  "clases": [
    "bueno",
    "malo",
    "neutro"
  ],
  "hilos": 1
}
```

## POST /clasificar - comentarios propios de la Evaluacion 3

| # | Comentario | Esperado | Modelo | Acierta | p(bueno) | p(malo) | p(neutro) | ms |
|---|---|---|---|---|---|---|---|---|
| 1 | La wea fea | malo | malo | si | 0.1008 | 0.8944 | 0.0049 | 2.71 |
| 2 | Nefasto el producto | malo | malo | si | 0.2950 | 0.5417 | 0.1633 | 1.39 |
| 3 | Muy de mala calidad el producto | malo | malo | si | 0.0208 | 0.9791 | 0.0000 | 1.45 |
| 4 | Me da asco con solo verlo | malo | malo | si | 0.0001 | 0.9999 | 0.0000 | 2.23 |
| 5 | El producto debería de contar con más algodón para tener más calidad, pero dentro de lo que cabe esta decente. | neutro | malo | no | 0.0000 | 1.0000 | 0.0000 | 2.19 |
| 6 | Esta wea es buenísima, la compraría otra vez | bueno | malo | no | 0.0005 | 0.9995 | 0.0000 | 4.14 |
| 7 | Excelente calidad, sí claro, se rompió al primer uso | malo | bueno | no | 0.8391 | 0.1583 | 0.0026 | 1.51 |
| 8 | Cumple lo prometido, pero la tela podría ser más suave | neutro | neutro | si | 0.0000 | 0.0000 | 1.0000 | 1.28 |
| 9 | Qué maravilla de equipo, funciona impecable | bueno | bueno | si | 1.0000 | 0.0000 | 0.0000 | 1.23 |
| 10 | El pedido llegó, no lo he probado todavía | neutro | neutro | si | 0.0020 | 0.0010 | 0.9970 | 2.73 |

Aciertos: 7/10

## Entradas invalidas

| Entrada | Codigo HTTP |
|---|---|
| texto vacio | 422 |
| solo espacios | 422 |
| sin el campo texto | 422 |
| mas de 1000 caracteres | 422 |
