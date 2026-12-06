"""M2a · Modelos de n-gramas con suavizado (contrato C6).

AIMA §24.1.2 (n-gramas como cadenas de Markov de orden n-1), §24.1.3 (modelos de caracteres)
y §24.1.4 (suavizado: Laplace, backoff, interpolación lineal; <UNK>).
Todas las probabilidades se devuelven en logaritmo natural.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Iterable

import numpy as np

SUAVIZADOS = ("laplace", "backoff", "interpolacion")
UNIDADES = ("palabra", "caracter")

INICIO = "<s>"
FIN = "</s>"
UNK = "<UNK>"
_DESCUENTO_POR_OMISION = 0.5


def _generar_rejilla_simplex(n: int, paso_entero: int) -> list[tuple[float, ...]]:
    """Genera puntos en el símplex λ_1 + … + λ_n = 1 en múltiplos de 1/paso_entero."""
    puntos: list[tuple[float, ...]] = []

    def _rec(idx: int, restante: int, actual: list[int]) -> None:
        if idx == n - 1:
            actual.append(restante)
            puntos.append(tuple(v / paso_entero for v in actual))
            actual.pop()
            return
        for v in range(restante + 1):
            actual.append(v)
            _rec(idx + 1, restante - v, actual)
            actual.pop()

    _rec(0, paso_entero, [])
    return puntos


class ModeloNGramas:
    """Modelo de lenguaje de n-gramas para palabras o caracteres (AIMA §24.1.2–§24.1.4)."""

    def __init__(
        self,
        n: int,
        suavizado: str = "laplace",
        unidad: str = "palabra",
        umbral_unk: int = 1,
        descuento: float = _DESCUENTO_POR_OMISION,
    ) -> None:
        if n < 1:
            raise ValueError("n debe ser ≥ 1")
        if suavizado not in SUAVIZADOS:
            raise ValueError(f"suavizado inválido: {suavizado!r}; válidos: {SUAVIZADOS}")
        if unidad not in UNIDADES:
            raise ValueError(f"unidad inválida: {unidad!r}; válidas: {UNIDADES}")
        if umbral_unk < 1:
            raise ValueError("umbral_unk debe ser ≥ 1")
        if not (0.0 < descuento < 1.0):
            raise ValueError("descuento debe estar en (0, 1)")

        self.n = n
        self.suavizado = suavizado
        self.unidad = unidad
        self.umbral_unk = umbral_unk
        self.descuento = descuento

        self._entrenado = False
        self.vocabulario_conocido: set[str] = set()
        self.vocabulario: set[str] = set()
        self._conteos_ngrama: dict[int, Counter[tuple[str, ...]]] = {}
        self._conteos_contexto: dict[int, Counter[tuple[str, ...]]] = {}
        self._continuaciones: dict[int, dict[tuple[str, ...], set[str]]] = {}
        self._alpha_cache: dict[tuple[int, tuple[str, ...]], float] = {}

        # λ_1, λ_2, …, λ_n (de unigrama a n-grama); suma 1.0
        pesos = [float(k) for k in range(1, n + 1)]
        total_pesos = sum(pesos)
        self.lambdas: tuple[float, ...] = tuple(p / total_pesos for p in pesos)

    def _preparar_secuencia(self, secuencia: Iterable[str]) -> list[str]:
        """Reemplaza desconocidas por <UNK> y añade marcas <s> y </s>."""
        mapeada = [tok if tok in self.vocabulario_conocido else UNK for tok in secuencia]
        return [INICIO] * (self.n - 1) + mapeada + [FIN]

    def entrenar(self, secuencias: list[list[str]]) -> None:
        """Cuenta n-gramas (con marcas de inicio y fin) sobre secuencias de palabras o de caracteres."""
        if not secuencias:
            raise ValueError("secuencias no puede estar vacío")

        frecuencias: Counter[str] = Counter()
        for seq in secuencias:
            frecuencias.update(seq)

        self.vocabulario_conocido = {tok for tok, c in frecuencias.items() if c >= self.umbral_unk}
        self.vocabulario = self.vocabulario_conocido | {FIN, UNK}

        self._conteos_ngrama = {k: Counter() for k in range(1, self.n + 1)}
        self._conteos_contexto = {k: Counter() for k in range(1, self.n + 1)}
        self._continuaciones = {k: defaultdict(set) for k in range(1, self.n + 1)}
        self._alpha_cache.clear()

        offset = self.n - 1
        for seq in secuencias:
            prep = self._preparar_secuencia(seq)
            for i in range(offset, len(prep)):
                w = prep[i]
                for k in range(1, self.n + 1):
                    ctx = tuple(prep[i - k + 1 : i])
                    self._conteos_ngrama[k][ctx + (w,)] += 1
                    self._conteos_contexto[k][ctx] += 1
                    self._continuaciones[k][ctx].add(w)

        self._entrenado = True

    def _prob_unigrama(self, w: str) -> float:
        """Probabilidad base de orden 1; garantiza masa > 0 para <UNK> y suma 1 sobre V."""
        total = self._conteos_contexto[1][()]
        if total == 0:
            return 1.0 / max(1, len(self.vocabulario))
        c_w = self._conteos_ngrama[1].get((w,), 0)
        if self._conteos_ngrama[1].get((UNK,), 0) > 0:
            return c_w / total
        return (c_w + 1.0) / (total + len(self.vocabulario))

    def _prob_mle_orden(self, w: str, ctx: tuple[str, ...], orden: int) -> float:
        """MLE de orden `orden` con retroceso si el contexto nunca se vio en entrenamiento."""
        if orden == 1:
            return self._prob_unigrama(w)
        c_ctx = self._conteos_contexto[orden].get(ctx, 0)
        if c_ctx == 0:
            return self._prob_mle_orden(w, ctx[1:], orden - 1)
        return self._conteos_ngrama[orden].get(ctx + (w,), 0) / c_ctx

    def _alpha_backoff(self, ctx: tuple[str, ...], orden: int) -> float:
        """Factor de normalización α(ctx) para el backoff estilo Katz con descuento absoluto."""
        clave = (orden, ctx)
        if clave in self._alpha_cache:
            return self._alpha_cache[clave]

        c_ctx = self._conteos_contexto[orden][ctx]
        vistos = self._continuaciones[orden][ctx]
        masa_descontada = (self.descuento * len(vistos)) / c_ctx
        masa_inf_vistos = math.fsum(self._prob_backoff(v, ctx[1:], orden - 1) for v in vistos)
        denom = 1.0 - masa_inf_vistos
        alpha = masa_descontada / denom if denom > 1e-12 else 0.0
        self._alpha_cache[clave] = alpha
        return alpha

    def _prob_backoff(self, w: str, ctx: tuple[str, ...], orden: int) -> float:
        """Probabilidad suavizada por backoff normalizado estilo Katz (AIMA §24.1.4)."""
        if orden == 1:
            return self._prob_unigrama(w)
        c_ctx = self._conteos_contexto[orden].get(ctx, 0)
        if c_ctx == 0:
            return self._prob_backoff(w, ctx[1:], orden - 1)
        c_hw = self._conteos_ngrama[orden].get(ctx + (w,), 0)
        if c_hw > 0:
            return (c_hw - self.descuento) / c_ctx
        return self._alpha_backoff(ctx, orden) * self._prob_backoff(w, ctx[1:], orden - 1)

    def prob_condicional(self, simbolo: str, contexto: tuple[str, ...] | list[str]) -> float:
        """Devuelve P(simbolo | contexto) en escala lineal (en [0, 1])."""
        if not self._entrenado:
            raise RuntimeError("el modelo de n-gramas aún no ha sido entrenado")

        w = simbolo if (simbolo in self.vocabulario_conocido or simbolo == FIN) else UNK
        ctx_list = list(contexto)
        if len(ctx_list) < self.n - 1:
            ctx_list = [INICIO] * (self.n - 1 - len(ctx_list)) + ctx_list
        elif len(ctx_list) > self.n - 1:
            ctx_list = ctx_list[-(self.n - 1) :]
        ctx = tuple(
            tok if (tok in self.vocabulario_conocido or tok == INICIO) else UNK
            for tok in ctx_list
        )

        if self.suavizado == "laplace":
            c_ctx = self._conteos_contexto[self.n].get(ctx, 0)
            c_hw = self._conteos_ngrama[self.n].get(ctx + (w,), 0)
            return (c_hw + 1.0) / (c_ctx + len(self.vocabulario))

        if self.suavizado == "backoff":
            return self._prob_backoff(w, ctx, self.n)

        # interpolacion
        p = 0.0
        for k in range(1, self.n + 1):
            sub_ctx = ctx[self.n - k :] if k > 1 else ()
            p += self.lambdas[k - 1] * self._prob_mle_orden(w, sub_ctx, k)
        return p

    def logprob_condicional(self, simbolo: str, contexto: tuple[str, ...] | list[str]) -> float:
        """Devuelve log P(simbolo | contexto) en logaritmo natural."""
        p = self.prob_condicional(simbolo, contexto)
        return math.log(p) if p > 0.0 else -math.inf

    def ajustar_lambdas(self, dev: list[list[str]]) -> None:
        """Interpolación: busca λ_n + … + λ_1 = 1 que minimicen la perplejidad en `dev`."""
        if not self._entrenado:
            raise RuntimeError("el modelo de n-gramas aún no ha sido entrenado")
        if not dev:
            raise ValueError("dev no puede estar vacío")
        if self.suavizado != "interpolacion":
            return
        if self.n == 1:
            self.lambdas = (1.0,)
            return

        total_tokens = sum(len(s) + 1 for s in dev)
        matriz = np.zeros((total_tokens, self.n), dtype=np.float64)
        fila = 0
        offset = self.n - 1
        for seq in dev:
            prep = self._preparar_secuencia(seq)
            for i in range(offset, len(prep)):
                w = prep[i]
                for k in range(1, self.n + 1):
                    ctx = tuple(prep[i - k + 1 : i])
                    matriz[fila, k - 1] = self._prob_mle_orden(w, ctx, k)
                fila += 1

        paso_entero = 20 if self.n <= 3 else (10 if self.n == 4 else 5)
        candidatos = _generar_rejilla_simplex(self.n, paso_entero)

        def evaluar(cand: tuple[float, ...]) -> float:
            if cand[0] <= 0.0:
                return -math.inf
            vec = np.array(cand, dtype=np.float64)
            probs = matriz @ vec
            if np.any(probs <= 0.0):
                return -math.inf
            return float(np.sum(np.log(probs)))

        mejor_ll = -math.inf
        mejor_lambdas = self.lambdas
        for cand in candidatos:
            ll = evaluar(cand)
            if ll > mejor_ll:
                mejor_ll = ll
                mejor_lambdas = cand

        # Refinamiento local en pasos de 0.01 para n <= 3 (permite λ_1 = 0.01..0.04)
        if self.n <= 3:
            c_int = tuple(round(v * 100) for v in mejor_lambdas)
            if self.n == 2:
                vecinos = [
                    (a / 100.0, (100 - a) / 100.0)
                    for a in range(max(1, c_int[0] - 5), min(100, c_int[0] + 6))
                ]
            else:
                vecinos = []
                for a in range(max(1, c_int[0] - 5), min(100, c_int[0] + 6)):
                    for b in range(max(0, c_int[1] - 5), min(100 - a + 1, c_int[1] + 6)):
                        c = 100 - a - b
                        if c >= 0:
                            vecinos.append((a / 100.0, b / 100.0, c / 100.0))
            for cand in vecinos:
                ll = evaluar(cand)
                if ll > mejor_ll:
                    mejor_ll = ll
                    mejor_lambdas = cand

        self.lambdas = mejor_lambdas

    def logprob(self, secuencia: list[str]) -> float:
        """Devuelve log P(secuencia) = sum_i log P(w_i | contexto), incluyendo </s>."""
        if not self._entrenado:
            raise RuntimeError("el modelo de n-gramas aún no ha sido entrenado")

        prep = self._preparar_secuencia(secuencia)
        offset = self.n - 1
        total_lp = 0.0
        for i in range(offset, len(prep)):
            ctx = tuple(prep[i - offset : i]) if offset > 0 else ()
            lp = self.logprob_condicional(prep[i], ctx)
            if lp == -math.inf:
                return -math.inf
            total_lp += lp
        return total_lp

    def perplejidad(self, secuencias: list[list[str]]) -> float:
        """Calcula exp(-1/M * sum log P(s)) sobre `secuencias` (AIMA §24.1.2)."""
        if not self._entrenado:
            raise RuntimeError("el modelo de n-gramas aún no ha sido entrenado")
        if not secuencias:
            raise ValueError("secuencias no puede estar vacío")

        total_tokens = 0
        total_lp = 0.0
        for seq in secuencias:
            lp = self.logprob(seq)
            if lp == -math.inf:
                return math.inf
            total_lp += lp
            total_tokens += len(seq) + 1
        return math.exp(-total_lp / total_tokens)
