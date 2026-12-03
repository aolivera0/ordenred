"""Dobles de prueba del rol 6 para los módulos que aún son stubs (roles 2 y 5). Solo para pruebas y demos.

No implementan nada de esos roles: el tokenizador solo separa por espacios y reconoce IP, CIDR y NUM (como
`tests.tokens_fixture`), y el intérprete y los generadores son **oráculos** que devuelven el valor de oro
de `tests/fixtures/mini_corpus.jsonl`. Sirven para probar el cableado del pipeline, la CLI y la GUI con
los módulos reales que ya existen (PCFG, CYK, Naive Bayes, regresión logística, HMM).
"""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

from tests import FIXTURES

from ordenred.corpus import cargar_jsonl
from ordenred.semantica import FormaLogica
from ordenred.tokenizador import Token

CORPUS = FIXTURES / "mini_corpus.jsonl"


def _tipo(forma: str) -> str:
    if re.fullmatch(r"\d+\.\d+\.\d+\.\d+/\d+", forma):
        return "CIDR"
    if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", forma):
        return "IP"
    if re.fullmatch(r"\d+", forma):
        return "NUM"
    return "PALABRA"


def tokenizar_doble(texto: str) -> list[Token]:
    """Separa por espacios; minúsculas; IP, CIDR y NUM. No quita tildes ni separa contracciones (rol 5)."""
    return [Token(w, w.lower(), _tipo(w)) for w in texto.split()]


class InterpreteOraculo:
    """Devuelve las formas lógicas de oro de la orden del mini corpus con las mismas hojas."""

    def __init__(self, ruta=CORPUS):
        self.por_hojas = {tuple(r["tokens"]): r for r in cargar_jsonl(ruta)}

    def interpretar(self, arbol):
        from ordenred.arbol import hojas

        r = self.por_hojas.get(tuple(t.forma for t in hojas(arbol)))
        if r is None:
            raise KeyError("orden fuera del mini corpus: el oráculo no la conoce")
        return [FormaLogica.desde_dict(d) for d in r["formas_logicas"]]


class GeneradorOraculo:
    """a_iptables / a_acl_cisco de oro, buscados por las formas lógicas."""

    def __init__(self, ruta=CORPUS):
        self.por_fl = {}
        for r in cargar_jsonl(ruta):
            clave = json.dumps([FormaLogica.desde_dict(d).a_dict() for d in r["formas_logicas"]], sort_keys=True)
            self.por_fl[clave] = r

    def _registro(self, fls):
        return self.por_fl[json.dumps([fl.a_dict() for fl in fls], sort_keys=True)]

    def a_iptables(self, fls):
        return list(self._registro(fls)["iptables"])

    def a_acl_cisco(self, fls, numero=101):
        return [regla.replace("access-list 101", f"access-list {numero}") for regla in self._registro(fls)["acl"]]


class CorrectorDoble:
    """Corrector fijo: cambia las palabras de `cambios` y reporta el log P dado. No es el canal ruidoso."""

    def __init__(self, cambios: dict[str, str], logprob: float = -1.0):
        self.cambios, self.logprob = cambios, logprob

    def corregir(self, tokens):
        nuevos, hechas = [], []
        for t in tokens:
            if t.tipo == "PALABRA" and t.forma in self.cambios:
                nuevo = self.cambios[t.forma]
                nuevos.append(Token(nuevo, nuevo, "PALABRA"))
                hechas.append((t.forma, nuevo, self.logprob))
            else:
                nuevos.append(t)
        return nuevos, hechas


def modelos_fixtures(dir_modelos: str | Path | None = None) -> Path:
    """Entrena NB, RL, HMM y la PCFG con el mini corpus y la mini gramática (código real de los roles 1 y 4)."""
    from ordenred.entrenamiento import entrenar_modelos

    dir_modelos = Path(dir_modelos or tempfile.mkdtemp(prefix="ordenred_modelos_"))
    entrenar_modelos(CORPUS, dir_modelos, FIXTURES / "mini.pcfg", tokenizar=tokenizar_doble, epocas_rl=300)
    return dir_modelos


def componentes_dobles() -> dict:
    gen = GeneradorOraculo()
    return {
        "tokenizar": tokenizar_doble,
        "interprete": InterpreteOraculo(),
        "a_iptables": gen.a_iptables,
        "a_acl_cisco": gen.a_acl_cisco,
    }


def config_fixtures(dir_modelos: Path, **extra) -> dict:
    """Configuración del pipeline con la mini gramática y los modelos de `modelos_fixtures`."""
    return {
        "ruta_gramatica": str(FIXTURES / "mini.pcfg"),
        "ruta_objetos": str(FIXTURES / "mini_objetos.json"),
        "dir_modelos": str(dir_modelos),
        "ruta_train": str(CORPUS),
        "ruta_dev": str(CORPUS),
        "usar_corrector": False,
        **extra,
    }
