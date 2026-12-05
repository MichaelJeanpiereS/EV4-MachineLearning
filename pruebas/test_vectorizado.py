"""Pruebas del vectorizado que NO necesitan TensorFlow.

La equivalencia completa con TextVectorization se comprueba en
verificacion/verificar_vectorizado.py (requiere TensorFlow y se ejecuta en el
equipo de desarrollo). Aqui se fijan las propiedades que deben seguir
cumpliendose en cada push, para detectar si alguien cambia el vectorizado del
servicio sin darse cuenta.
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "servicio"))

from vectorizador import (  # noqa: E402
    ID_DESCONOCIDO,
    ID_RELLENO,
    LARGO,
    cargar_vocabulario,
    construir_indice,
    normalizar,
    vectorizar,
)

VOCAB = cargar_vocabulario(RAIZ / "servicio" / "vocabulario.json")
INDICE = construir_indice(VOCAB)


def test_vocabulario_intacto():
    assert len(VOCAB) == 1258, "El vocabulario cambio de tamano"
    assert VOCAB[ID_RELLENO] == ""
    assert VOCAB[ID_DESCONOCIDO] == "[UNK]"


def test_forma_y_relleno():
    a = vectorizar("llego rapido", INDICE)
    assert a.shape == (1, LARGO)
    assert a.dtype.name == "int32"
    assert a[0][-1] == ID_RELLENO


def test_minusculas_y_puntuacion():
    assert normalizar("LLEGÓ, rápido!") == ["llegó", "rápido"]
    assert normalizar("producto-roto") == ["productoroto"]


def test_signos_de_apertura_no_se_eliminan():
    # TextVectorization con 'lower_and_strip_punctuation' solo quita la
    # puntuacion ASCII: '¿' y '¡' quedan pegados a la palabra. El servicio debe
    # comportarse igual, aunque parezca un error.
    assert normalizar("¿Qué tal?") == ["¿qué", "tal"]


def test_texto_largo_se_recorta():
    a = vectorizar(" ".join(["bueno"] * 100), INDICE)
    assert a.shape == (1, LARGO)
    assert (a[0] != ID_RELLENO).all()


def test_palabra_desconocida_va_a_unk():
    a = vectorizar("zzqqxx", INDICE)
    assert a[0][0] == ID_DESCONOCIDO
