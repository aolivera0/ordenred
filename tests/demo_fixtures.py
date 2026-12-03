"""Demo del rol 6: CLI y GUI con los módulos reales que ya existen y dobles para los roles 2 y 5.

    PYTHONPATH=src python3 -m tests.demo_fixtures traducir "bloquea el ssh desde 10.0.0.0/8" --arbol
    PYTHONPATH=src python3 -m tests.demo_fixtures gui "permite el trafico hacia 192.168.1.10 por el puerto 80"

Real: PCFG y CYK (rol 1, con tests/fixtures/mini.pcfg), Naive Bayes, regresión logística y HMM (rol 4,
entrenados aquí con las 5 órdenes de tests/fixtures/mini_corpus.jsonl).
Dobles (tests/dobles.py): tokenizador por espacios (rol 5) y oráculos de oro para la semántica y las
reglas (rol 2). El corrector (rol 3) queda desactivado. Ninguna cifra de esta demo es un resultado del proyecto.
"""
from __future__ import annotations

import sys

from tests.dobles import componentes_dobles, config_fixtures, modelos_fixtures, tokenizar_doble


def fabrica(dir_modelos):
    from ordenred.pipeline import Pipeline

    def crear(config: dict) -> Pipeline:
        base = config_fixtures(dir_modelos)
        base.update({k: v for k, v in config.items() if k not in ("dir_modelos",)})
        base["usar_corrector"] = False
        return Pipeline(base, componentes=componentes_dobles())

    return crear


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    dir_modelos = modelos_fixtures()
    if argv[:1] == ["gui"]:
        from ordenred import gui

        gui.main(fabrica_pipeline=fabrica(dir_modelos), orden_inicial=" ".join(argv[1:]) or None)
        return 0
    from ordenred import cli

    return cli.main(argv, fabrica_pipeline=fabrica(dir_modelos), tokenizar=tokenizar_doble)


if __name__ == "__main__":
    sys.exit(main())
