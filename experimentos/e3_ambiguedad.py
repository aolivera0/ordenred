"""Escenario E3 · Ambigüedad estructural. Dueño del código: rol 1 (adaptado al contrato del runner, rol 7).

Pregunta: cuando la gramática da varios árboles para una orden, ¿la PCFG con probabilidades aprendidas del
treebank (MLE, AIMA 4.ª ed. global §24.3.2) pone la lectura correcta más arriba que una PCFG con
probabilidades uniformes? Protocolo completo en experimentos/PROTOCOLOS.md.

Por cada semilla:
1. Se toma una remuestra *bootstrap* de `train` (la semilla controla la remuestra) y con sus árboles de oro
   se reestiman las probabilidades de la gramática por conteo, con suavizado aditivo α (por omisión 0,5,
   para que una regla que la remuestra no vio no deje órdenes sin análisis).
2. La PCFG uniforme tiene las mismas reglas, con P(A → β) = 1 / |reglas de A|.
3. Cada orden de `test` marcada `ambigua` se analiza con el CYK (k mejores) bajo las dos gramáticas y se
   busca el árbol de oro entre los k devueltos.

Empates: con la PCFG uniforme muchos árboles tienen exactamente la misma probabilidad y el orden en que el
CYK los devuelve es arbitrario. Para no premiar ese orden, el rango se mide como el **rango esperado si los
empates se rompen al azar**: si g árboles tienen probabilidad estrictamente mayor que el de oro y e más la
tienen igual, el oro queda en una posición uniforme entre g + 1 y g + e + 1. De ahí:
    top1            = P(posición = 1)        = 1/(e + 1) si g = 0, si no 0
    rango_reciproco = E[1 / posición]        = media de 1/r para r = g + 1 … g + e + 1
    rango           = E[posición]            = g + 1 + e/2
    en_k            = el árbol de oro está entre los k devueltos
(si el oro no está entre los k: rango vacío, top1 = 0, rango_reciproco = 0).

Contrato del runner: `correr(semilla, opciones) -> list[dict]` con filas de la tabla "rango":
    pcfg ("aprendida" | "uniforme"), semilla, id, n_tokens, n_arboles, rango, top1, en_k, rango_reciproco
opciones: "fixtures" (mini gramática y mini corpus), "k" (10), "suavizado" (0,5).
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

from ordenred.arbol import a_corchetes, desde_corchetes  # noqa: E402
from ordenred.corpus import cargar_jsonl  # noqa: E402
from ordenred.cyk import ParserCYK  # noqa: E402
from ordenred.pcfg import PCFG  # noqa: E402
from ordenred.tokenizador import tokenizar  # noqa: E402

GRAMATICA = RAIZ / "src" / "ordenred" / "gramatica" / "reglas.pcfg"
DATOS = RAIZ / "datos"
FIXTURES = RAIZ / "tests" / "fixtures"
K = 10
SUAVIZADO = 0.5
_TOL = 1e-9


def _rutas(opciones: dict) -> tuple[Path, Path, Path]:
    if opciones.get("fixtures"):
        return FIXTURES / "mini.pcfg", FIXTURES / "mini_corpus.jsonl", FIXTURES / "mini_corpus.jsonl"
    rutas = (GRAMATICA, DATOS / "train.jsonl", DATOS / "test.jsonl")
    for r in rutas:
        if not r.is_file():
            raise FileNotFoundError(f"falta {r.relative_to(RAIZ)} (el corpus lo genera el rol 5)")
    return rutas


def arbol_de_oro(registro: dict):
    """El árbol de oro con sus tokens, para que las hojas tengan su terminal ("<IP>", …)."""
    return desde_corchetes(registro["arbol"], tokenizar(registro["orden"]))


def pcfg_uniforme(base: PCFG) -> PCFG:
    """Mismas reglas que `base`, con probabilidad uniforme entre las reglas de cada no terminal."""
    por_izq: dict[str, int] = {}
    for r in base.reglas:
        por_izq[r.izq] = por_izq.get(r.izq, 0) + 1
    g = PCFG(base.simbolo_inicial)
    for r in base.reglas:
        g.agregar_regla(r.izq, r.der, 1.0 / por_izq[r.izq])
    g.validar_consistencia()
    return g


def pcfg_aprendida(ruta_gramatica: Path, registros_train: list[dict], semilla: int, suavizado: float) -> PCFG:
    """Reestima la gramática por MLE sobre una remuestra bootstrap de train (mismo tamaño, con reemplazo)."""
    rng = random.Random(semilla)
    con_arbol = [r for r in registros_train if r.get("arbol")]
    if not con_arbol:
        raise RuntimeError("train no trae árboles de oro: no se puede estimar la PCFG")
    remuestra = [con_arbol[rng.randrange(len(con_arbol))] for _ in con_arbol]
    g = PCFG.desde_archivo(ruta_gramatica)
    g.estimar_desde_treebank([arbol_de_oro(r) for r in remuestra], suavizado=suavizado)
    return g


def medir_rango(arboles: list, oro: str) -> dict:
    """Rango del árbol de oro entre los k devueltos, con empates rotos al azar (ver docstring del módulo)."""
    serializados = [a_corchetes(a) for a in arboles]
    if oro not in serializados:
        return {"rango": None, "top1": 0.0, "en_k": False, "rango_reciproco": 0.0}
    lp = arboles[serializados.index(oro)].logprob
    mayores = sum(1 for a in arboles if a.logprob > lp + _TOL)
    iguales = sum(1 for a in arboles if abs(a.logprob - lp) <= _TOL) - 1
    posiciones = range(mayores + 1, mayores + iguales + 2)
    return {
        "rango": mayores + 1 + iguales / 2,
        "top1": 1.0 / (iguales + 1) if mayores == 0 else 0.0,
        "en_k": True,
        "rango_reciproco": math.fsum(1.0 / r for r in posiciones) / len(posiciones),
    }


def correr(semilla: int, opciones: dict | None = None) -> list[dict]:
    opciones = opciones or {}
    k = opciones.get("k", K)
    ruta_g, ruta_train, ruta_test = _rutas(opciones)
    train = cargar_jsonl(ruta_train)
    ambiguas = [r for r in cargar_jsonl(ruta_test) if r.get("ambigua") and r.get("arbol")]
    if not ambiguas:
        raise RuntimeError(f"{ruta_test.name} no tiene órdenes con ambigua = true y árbol de oro")

    aprendida = pcfg_aprendida(ruta_g, train, semilla, opciones.get("suavizado", SUAVIZADO))
    gramaticas = {"aprendida": aprendida, "uniforme": pcfg_uniforme(PCFG.desde_archivo(ruta_g))}

    filas = []
    for nombre, g in gramaticas.items():
        parser = ParserCYK(g)
        for r in ambiguas:
            tokens = tokenizar(r["orden"])
            arboles = parser.analizar([t.terminal for t in tokens], k=k, tokens=tokens)
            filas.append({"tabla": "rango", "pcfg": nombre, "semilla": semilla, "id": r["id"],
                          "n_tokens": len(tokens), "n_arboles": len(arboles), **medir_rango(arboles, r["arbol"])})
    return filas


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="E3 · Ambigüedad estructural (también: runner.py E3).")
    p.add_argument("--fixtures", action="store_true")
    p.add_argument("--semilla", type=int, default=0)
    a = p.parse_args()
    for f in correr(a.semilla, {"fixtures": a.fixtures}):
        print(f)
