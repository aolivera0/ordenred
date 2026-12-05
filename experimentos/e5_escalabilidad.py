"""Escenario E5 · Escalabilidad del CYK. Dueño del código: rol 1 (adaptado al contrato del runner, rol 7).

Pregunta: ¿el tiempo del CYK crece como O(n³·|G|) (AIMA 4.ª ed. global §24.2.1)? Protocolo completo en
experimentos/PROTOCOLOS.md.

- **Longitud n.** Las órdenes son válidas para la gramática: un verbo y su objeto («bloquea ssh») seguidos de
  complementos de 2 o 3 tokens («desde <CIDR>», «hacia host <IP>», «por puerto <NUM>», «y http»…), elegidos
  con la semilla hasta completar exactamente n tokens. Así la tabla del CYK se llena como con órdenes reales
  (una secuencia de palabras al azar deja casi todas las celdas vacías y subestima el costo).
- **Tamaño |G|.** La gramática real y versiones con 2, 4 y 8 veces sus reglas binarias. Las reglas de relleno
  son X_i -> B C con un par (B, C) tomado de una regla binaria real, así que se disparan en las mismas celdas
  que las reales y el CYK sí tiene que evaluarlas; X_i no aparece en ningún lado derecho, de modo que nunca
  llega a S y no cambia el resultado. `reglas` = número de reglas binarias.
- **Medición.** Una corrida de calentamiento y luego la mediana de 5 repeticiones con time.perf_counter
  (en ms), con k = 1 (el árbol más probable).

Contrato del runner: `correr(semilla, opciones) -> list[dict]` con filas de la tabla "tiempos":
    longitud, reglas, factor, semilla, tiempo_ms, n_arboles
opciones: "fixtures" (mini gramática, n ∈ {4, 8, 12}, factores {1, 2}), "longitudes", "factores",
"repeticiones", "k".
"""
from __future__ import annotations

import random
import statistics
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ / "src"))

from ordenred.cyk import ParserCYK  # noqa: E402
from ordenred.pcfg import PCFG  # noqa: E402

GRAMATICA = RAIZ / "src" / "ordenred" / "gramatica" / "reglas.pcfg"
MINI = RAIZ / "tests" / "fixtures" / "mini.pcfg"
LONGITUDES = (4, 8, 12, 16, 24, 32)
FACTORES = (1, 2, 4, 8)
REPETICIONES = 5

# Piezas en terminales (Token.terminal). Las de reglas.pcfg y las de mini.pcfg (subconjunto que la mini acepta)
_INICIOS = {"real": [["bloquea", "ssh"], ["permite", "http"], ["rechaza", "udp"], ["limita", "ssh"]],
            "mini": [["bloquea", "ssh"], ["permite", "http"]]}
_COMPLEMENTOS = {
    "real": {2: [["desde", "<CIDR>"], ["hacia", "<IP>"], ["y", "ssh"], ["en", "<IFAZ>"], ["desde", "cualquiera"]],
             3: [["hacia", "host", "<IP>"], ["desde", "red", "<CIDR>"], ["por", "puerto", "<NUM>"],
                 ["a", "el", "trafico"]]},
    "mini": {2: [["desde", "<CIDR>"], ["hacia", "<IP>"], ["a", "<IP>"]],
             3: [["desde", "el", "ssh"], ["hacia", "el", "trafico"], ["por", "el", "http"]]},
}


def orden_de_longitud(n: int, rng: random.Random, juego: str = "real") -> list[str]:
    """Terminales de una orden válida de exactamente n tokens (n ≥ 4)."""
    if n < 4:
        raise ValueError("n debe ser ≥ 4")
    tokens = list(rng.choice(_INICIOS[juego]))
    while len(tokens) < n:
        falta = n - len(tokens)
        tam = 2 if falta in (2, 4) else 3 if falta == 3 else rng.choice((2, 3))
        tokens += rng.choice(_COMPLEMENTOS[juego][tam])
    return tokens


def ampliar(base: PCFG, factor: int, rng: random.Random) -> PCFG:
    """Copia de `base` con (factor − 1) × |binarias| reglas de relleno X_i -> B C (ver docstring)."""
    g = PCFG(base.simbolo_inicial)
    for r in base.reglas:
        g.agregar_regla(r.izq, r.der, r.prob)
    pares = [r.der for r in base.reglas if r.es_binaria]
    for i in range((factor - 1) * len(pares)):
        g.agregar_regla(f"RELLENO{i}", rng.choice(pares), 1.0)
    g.validar_consistencia()
    return g


def medir_ms(parser: ParserCYK, terminales: list[str], k: int, repeticiones: int) -> tuple[float, int]:
    arboles = parser.analizar(terminales, k=k)  # calentamiento
    tiempos = []
    for _ in range(repeticiones):
        t0 = time.perf_counter()
        parser.analizar(terminales, k=k)
        tiempos.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(tiempos), len(arboles)


def correr(semilla: int, opciones: dict | None = None) -> list[dict]:
    opciones = opciones or {}
    fixtures = opciones.get("fixtures", False)
    if not fixtures and not GRAMATICA.is_file():
        raise FileNotFoundError(f"falta {GRAMATICA.relative_to(RAIZ)} (rol 1)")
    base = PCFG.desde_archivo(MINI if fixtures else GRAMATICA)
    juego = "mini" if fixtures else "real"
    longitudes = opciones.get("longitudes", (4, 8, 12) if fixtures else LONGITUDES)
    factores = opciones.get("factores", (1, 2) if fixtures else FACTORES)
    repeticiones = opciones.get("repeticiones", 3 if fixtures else REPETICIONES)
    k = opciones.get("k", 1)

    rng = random.Random(semilla)
    ordenes = {n: orden_de_longitud(n, rng, juego) for n in longitudes}
    filas = []
    for factor in factores:
        g = ampliar(base, factor, random.Random(semilla * 1000 + factor))
        parser = ParserCYK(g)
        binarias = sum(1 for r in g.reglas if r.es_binaria)
        for n, terminales in ordenes.items():
            ms, n_arboles = medir_ms(parser, terminales, k, repeticiones)
            if n_arboles == 0:
                raise RuntimeError(f"la orden de prueba de longitud {n} no tiene análisis: {' '.join(terminales)}")
            filas.append({"tabla": "tiempos", "longitud": n, "reglas": binarias, "factor": factor,
                          "semilla": semilla, "tiempo_ms": ms, "n_arboles": n_arboles})
    return filas


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="E5 · Escalabilidad del CYK (también: runner.py E5).")
    p.add_argument("--fixtures", action="store_true")
    p.add_argument("--semilla", type=int, default=0)
    a = p.parse_args()
    for f in correr(a.semilla, {"fixtures": a.fixtures}):
        print(f)
