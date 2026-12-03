"""Entrenamiento y construcción de los modelos que usa el pipeline. Dueño: rol 6.

Solo orquesta: cada modelo lo implementa su dueño (contrato C6). Lo usan `cli entrenar` y la carga
perezosa de `Pipeline`.

Archivos que escribe `entrenar_modelos` en `dir_modelos` (no se versionan, ver .gitignore):
    nb.json    Naive Bayes (rol 4)            rl.json   regresión logística (rol 4)
    hmm.json   HMM para las palabras <UNK> (rol 4)
    pcfg.pcfg  PCFG reestimada por conteo sobre el treebank de train (M6, rol 1, AIMA §24.3.2)

El corrector (rol 3) no se guarda: el contrato C6 no le da persistencia a `ModeloNGramas`, así que
`construir_corrector` lo entrena desde `train.jsonl` cada vez que el pipeline lo necesita.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from .corpus import cargar_jsonl

# Hiperparámetros de la regresión logística: los mismos que fijó el rol 4 en E4 (tasa 0,5 y 1000 épocas,
# ver experimentos/e4_clasificacion_etiquetado.py, «Notas de protocolo»: con 0,1 no converge).
TASA_RL = 0.5
EPOCAS_RL = 1000
SUAVIZADO_PCFG = 1.0  # α aditivo de M6 por omisión: conserva las reglas no vistas (a confirmar con el rol 1, E3)


def cargar_corpus(ruta: str | Path) -> list[dict]:
    ruta = Path(ruta)
    if not ruta.is_file():
        raise FileNotFoundError(f"no existe {ruta}: el corpus (datos/*.jsonl) lo genera el rol 5")
    return cargar_jsonl(ruta)


def tokens_de_registro(r: dict, tokenizar: Callable) -> list:
    """Tokens de un registro C5 con el tokenizador real; las formas deben coincidir con r["tokens"]."""
    tokens = tokenizar(r["orden"])
    formas = [t.forma for t in tokens]
    if formas != r["tokens"]:
        raise ValueError(f"registro {r.get('id')!r}: tokenizar da {formas} y el corpus trae {r['tokens']}")
    return tokens


def entrenar_modelos(
    ruta_train: str | Path,
    dir_modelos: str | Path,
    ruta_gramatica: str | Path,
    tokenizar: Callable | None = None,
    suavizado_pcfg: float = SUAVIZADO_PCFG,
    epocas_rl: int = EPOCAS_RL,
    informar: Callable[[str], None] = lambda _m: None,
) -> dict:
    """Entrena NB, RL, HMM y la PCFG con `ruta_train` y los guarda en `dir_modelos`.

    Cada modelo se entrena por separado: si uno falla (código pendiente de otro rol, archivo que falta),
    los demás siguen. Devuelve {"guardados": {modelo: ruta}, "errores": {modelo: mensaje}, "n": registros}.
    Si falla el tokenizador no se puede entrenar nada y se relanza la excepción.
    """
    from .arbol import desde_corchetes
    from .clasificadores import NaiveBayes, RegresionLogistica
    from .hmm import HMM
    from .pcfg import PCFG

    if tokenizar is None:
        from .tokenizador import tokenizar
    registros = cargar_corpus(ruta_train)
    if not registros:
        raise ValueError(f"{ruta_train} no tiene registros")
    informar(f"Corpus: {len(registros)} órdenes de {ruta_train}")
    tokens = [tokens_de_registro(r, tokenizar) for r in registros]
    terminales = [[t.terminal for t in ts] for ts in tokens]
    intenciones = [r["intencion"] for r in registros]

    dir_modelos = Path(dir_modelos)
    dir_modelos.mkdir(parents=True, exist_ok=True)
    guardados: dict[str, str] = {}
    errores: dict[str, str] = {}

    def paso(nombre: str, funcion: Callable[[], str]) -> None:
        try:
            guardados[nombre] = funcion()
            informar(f"  {nombre}: guardado en {guardados[nombre]}")
        except Exception as e:  # un modelo que falla no impide entrenar los demás
            errores[nombre] = f"{type(e).__name__}: {e}"
            informar(f"  {nombre}: ERROR {errores[nombre]}")

    def nb() -> str:
        m = NaiveBayes()
        m.entrenar(terminales, intenciones)
        m.guardar(dir_modelos / "nb.json")
        return str(dir_modelos / "nb.json")

    def rl() -> str:
        m = RegresionLogistica(tasa=TASA_RL, epocas=epocas_rl)
        m.entrenar(terminales, intenciones)
        m.guardar(dir_modelos / "rl.json")
        return str(dir_modelos / "rl.json")

    def hmm() -> str:
        oraciones = [
            list(zip(ts, r["etiquetas"])) for ts, r in zip(terminales, registros) if r.get("etiquetas") is not None
        ]
        if not oraciones:
            raise ValueError("ningún registro trae etiquetas")
        m = HMM()
        m.entrenar(oraciones)
        m.guardar(dir_modelos / "hmm.json")
        return str(dir_modelos / "hmm.json")

    def pcfg() -> str:
        g = PCFG.desde_archivo(ruta_gramatica)
        arboles = [desde_corchetes(r["arbol"], ts) for r, ts in zip(registros, tokens) if r.get("arbol")]
        if not arboles:
            raise ValueError("ningún registro trae árbol")
        g.estimar_desde_treebank(arboles, suavizado=suavizado_pcfg)
        g.guardar(dir_modelos / "pcfg.pcfg")
        return str(dir_modelos / "pcfg.pcfg")

    for nombre, funcion in (("nb", nb), ("rl", rl), ("hmm", hmm), ("pcfg", pcfg)):
        paso(nombre, funcion)
    return {"guardados": guardados, "errores": errores, "n": len(registros)}


def construir_corrector(
    ruta_train: str | Path,
    ruta_dev: str | Path | None,
    pcfg,
    tokenizar: Callable,
    suavizado: str = "interpolacion",
    n: int = 3,
):
    """Corrector de canal ruidoso (rol 3) listo para el pipeline.

    - vocabulario: formas de PALABRA de `train` más las palabras del léxico de la PCFG;
    - lm_palabras: n-gramas sobre los terminales de cada orden de `train` ("<IP>", "<NUM>"… como palabras);
    - lm_caracteres: n-gramas de caracteres sobre cada palabra de `train` (una secuencia por palabra);
    - con interpolación, los λ se ajustan en `dev` si existe.
    Supuesto de integración (a confirmar con el rol 3): qué secuencias recibe el modelo de caracteres.
    """
    from .corrector import Corrector
    from .ngramas import ModeloNGramas

    def secuencias(ruta) -> tuple[list[list[str]], list[list[str]]]:
        """(terminales de cada orden, caracteres de cada palabra) de un archivo del corpus."""
        ordenes, palabras = [], []
        for r in cargar_corpus(ruta):
            tokens = tokens_de_registro(r, tokenizar)
            ordenes.append([t.terminal for t in tokens])
            palabras += [list(t.forma) for t in tokens if t.tipo == "PALABRA"]
        return ordenes, palabras

    ordenes, palabras = secuencias(ruta_train)
    vocabulario = {"".join(p) for p in palabras}
    if pcfg is not None:
        vocabulario |= {w for w in pcfg.indice_lexico if not (w.startswith("<") and w.endswith(">"))}

    lm_palabras = ModeloNGramas(n, suavizado=suavizado, unidad="palabra")
    lm_palabras.entrenar(ordenes)
    lm_caracteres = ModeloNGramas(n, suavizado=suavizado, unidad="caracter")
    lm_caracteres.entrenar(palabras)
    if suavizado == "interpolacion" and ruta_dev is not None and Path(ruta_dev).is_file():
        ordenes_dev, palabras_dev = secuencias(ruta_dev)
        lm_palabras.ajustar_lambdas(ordenes_dev)
        lm_caracteres.ajustar_lambdas(palabras_dev)
    return Corrector(vocabulario, lm_palabras, lm_caracteres)
