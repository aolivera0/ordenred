"""Escenario E2 · Ruido tipográfico (0-20 %) y perplejidad de n-gramas.

Mide:
1. Tabla `exactitud`: exactitud de intención y de regla exacta (iptables y ACL) sobre `datos/test.jsonl`
   inyectando ruido tipográfico controlado (`datos/ruido.py`) al 0, 5, 10, 15 y 20 % de los caracteres,
   comparando el pipeline con y sin el corrector de canal ruidoso (M2b).
2. Tabla `perplejidad`: perplejidad de trigramas de palabras (`n = 3`) sobre `datos/test.jsonl` con los
   tres suavizados de `ModeloNGramas` (Laplace, backoff e interpolación lineal con λ ajustados en `dev`).

Contrato del runner (`experimentos/PROTOCOLOS.md`): `correr(semilla, opciones) -> list[dict]`.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
for _ruta in (RAIZ, RAIZ / "src", RAIZ / "experimentos"):
    if str(_ruta) not in sys.path:
        sys.path.insert(0, str(_ruta))

from datos.ruido import agregar_ruido  # noqa: E402
import metricas  # noqa: E402
from ordenred.arbol import desde_corchetes  # noqa: E402
from ordenred.clasificadores import NaiveBayes  # noqa: E402
from ordenred.corpus import cargar_jsonl  # noqa: E402
from ordenred.cyk import ParserCYK  # noqa: E402
from ordenred.entrenamiento import SUAVIZADO_PCFG, construir_corrector, tokens_de_registro  # noqa: E402
from ordenred.generador_reglas import a_acl_cisco, a_iptables  # noqa: E402
from ordenred.hmm import HMM  # noqa: E402
from ordenred.ngramas import ModeloNGramas  # noqa: E402
from ordenred.objetos import TablaObjetos  # noqa: E402
from ordenred.pcfg import PCFG  # noqa: E402
from ordenred.pipeline import Pipeline  # noqa: E402
from ordenred.semantica import Interprete  # noqa: E402
from ordenred.tokenizador import tokenizar  # noqa: E402

GRAMATICA = RAIZ / "src" / "ordenred" / "gramatica" / "reglas.pcfg"
OBJETOS = RAIZ / "src" / "ordenred" / "gramatica" / "objetos.json"
DATOS = RAIZ / "datos"
FIXTURES = RAIZ / "tests" / "fixtures"

TASAS_RUIDO = (0.0, 0.05, 0.10, 0.15, 0.20)
SUAVIZADOS = ("laplace", "backoff", "interpolacion")
ORDEN_NGRAMAS = 3

_CACHE_BASE: dict[tuple[Path, Path, Path, Path, Path], dict] = {}


def _rutas(opciones: dict) -> tuple[Path, Path, Path, Path, Path]:
    if opciones.get("fixtures"):
        return (
            FIXTURES / "mini.pcfg",
            FIXTURES / "mini_objetos.json",
            FIXTURES / "mini_corpus.jsonl",
            FIXTURES / "mini_corpus.jsonl",
            FIXTURES / "mini_corpus.jsonl",
        )
    rutas = (
        GRAMATICA,
        OBJETOS,
        DATOS / "train.jsonl",
        DATOS / "dev.jsonl",
        DATOS / "test.jsonl",
    )
    faltan = [r for r in rutas if not r.is_file()]
    if faltan:
        nombres = ", ".join(str(r.relative_to(RAIZ)) if r.is_relative_to(RAIZ) else str(r) for r in faltan)
        raise FileNotFoundError(f"faltan archivos para E2: {nombres}")
    return rutas


def _preparar_base(rutas: tuple[Path, Path, Path, Path, Path]) -> dict:
    """Entrena los modelos base y calcula perplejidades deterministas una sola vez por conjunto de rutas."""
    if rutas in _CACHE_BASE:
        return _CACHE_BASE[rutas]

    ruta_g, ruta_o, ruta_train, ruta_dev, ruta_test = rutas
    train = cargar_jsonl(ruta_train)
    dev = cargar_jsonl(ruta_dev)
    test = cargar_jsonl(ruta_test)

    tokens_train = [tokens_de_registro(r, tokenizar) for r in train]
    terminales_train = [[t.terminal for t in ts] for ts in tokens_train]
    intenciones_train = [r["intencion"] for r in train]

    nb = NaiveBayes()
    nb.entrenar(terminales_train, intenciones_train)

    oraciones_hmm = [
        list(zip(ts, r["etiquetas"])) for ts, r in zip(terminales_train, train) if r.get("etiquetas") is not None
    ]
    hmm = HMM()
    hmm.entrenar(oraciones_hmm)

    pcfg = PCFG.desde_archivo(ruta_g)
    arboles_train = [desde_corchetes(r["arbol"], ts) for r, ts in zip(train, tokens_train) if r.get("arbol")]
    pcfg.estimar_desde_treebank(arboles_train, suavizado=SUAVIZADO_PCFG)

    parser = ParserCYK(pcfg)
    interprete = Interprete(TablaObjetos.desde_archivo(str(ruta_o)))
    corrector = construir_corrector(
        ruta_train=ruta_train,
        ruta_dev=ruta_dev,
        pcfg=pcfg,
        tokenizar=tokenizar,
        suavizado="interpolacion",
        n=ORDEN_NGRAMAS,
    )

    ordenes_train = terminales_train
    ordenes_dev = [[t.terminal for t in tokens_de_registro(r, tokenizar)] for r in dev]
    ordenes_test = [[t.terminal for t in tokens_de_registro(r, tokenizar)] for r in test]

    perplejidades: dict[str, float] = {}
    for suav in SUAVIZADOS:
        lm = ModeloNGramas(ORDEN_NGRAMAS, suavizado=suav, unidad="palabra")
        lm.entrenar(ordenes_train)
        if suav == "interpolacion":
            lm.ajustar_lambdas(ordenes_dev)
        perplejidades[suav] = lm.perplejidad(ordenes_test)

    base = {
        "test": test,
        "ruta_g": ruta_g,
        "ruta_o": ruta_o,
        "componentes": {
            "tokenizar": tokenizar,
            "corrector": corrector,
            "clasificador": nb,
            "hmm": hmm,
            "pcfg": pcfg,
            "parser": parser,
            "interprete": interprete,
            "a_iptables": a_iptables,
            "a_acl_cisco": a_acl_cisco,
        },
        "perplejidades": perplejidades,
    }
    _CACHE_BASE[rutas] = base
    return base


def correr(semilla: int, opciones: dict | None = None) -> list[dict]:
    """Corre E2 para `semilla` y devuelve filas planas de las tablas `exactitud` y `perplejidad`."""
    opciones = opciones or {}
    rutas = _rutas(opciones)
    base = _preparar_base(rutas)
    test = base["test"]
    tasas = tuple(opciones.get("tasas", TASAS_RUIDO))

    filas: list[dict] = []
    for tasa in tasas:
        rng = random.Random(semilla * 1009 + round(tasa * 100))
        ordenes_ruidosas = [agregar_ruido(r["orden"], tasa, rng) for r in test]

        for usar_corrector in (True, False):
            pipe = Pipeline(
                {
                    "ruta_gramatica": str(base["ruta_g"]),
                    "ruta_objetos": str(base["ruta_o"]),
                    "usar_corrector": usar_corrector,
                    "clasificador": "nb",
                    "usar_hmm": True,
                    "k": 3,
                    "estricto": True,
                },
                componentes=base["componentes"],
            )
            aciertos_int = 0
            aciertos_regla = 0
            for registro, texto in zip(test, ordenes_ruidosas):
                try:
                    res = pipe.traducir(texto)
                except NotImplementedError:
                    raise
                except Exception:
                    continue
                comp = metricas.comparar(res, registro)
                if comp["intencion_ok"]:
                    aciertos_int += 1
                if comp["iptables_ok"] and comp["acl_ok"]:
                    aciertos_regla += 1

            total = len(test)
            filas.append(
                {
                    "tabla": "exactitud",
                    "tasa_ruido": tasa,
                    "corrector": "si" if usar_corrector else "no",
                    "semilla": semilla,
                    "n": total,
                    "exactitud_intencion": aciertos_int / total,
                    "exactitud_regla": aciertos_regla / total,
                }
            )

    for suav, pp in base["perplejidades"].items():
        filas.append(
            {
                "tabla": "perplejidad",
                "suavizado": suav,
                "conjunto": "test",
                "semilla": semilla,
                "perplejidad": pp,
            }
        )

    return filas


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="E2 · Ruido tipográfico y perplejidad (también: runner.py E2).")
    p.add_argument("--fixtures", action="store_true")
    p.add_argument("--semilla", type=int, default=0)
    a = p.parse_args()
    for fila in correr(a.semilla, {"fixtures": a.fixtures}):
        print(fila)
