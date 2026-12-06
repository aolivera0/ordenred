"""M2b · Corrector ortográfico por canal ruidoso (contrato C6).

Elige la palabra w que maximiza P(w | contexto) · P(lo escrito | w):
P(w | contexto) del modelo de n-gramas de palabras; P(lo escrito | w) por tipo de edición
(distancia de Damerau-Levenshtein implementada a mano). AIMA §24.1.2-24.1.4.
No corrige tokens IP, CIDR, NUM, RANGO ni IFAZ.
"""
from __future__ import annotations

import math

from .ngramas import FIN, INICIO, ModeloNGramas
from .tokenizador import Token

# Vecinos en teclado QWERTY español (misma distribución que datos/ruido.py).
_VECINOS_QWERTY: dict[str, str] = {
    "q": "wa",
    "w": "qesa",
    "e": "wrds",
    "r": "etfd",
    "t": "rygf",
    "y": "tuhg",
    "u": "yijh",
    "i": "uokj",
    "o": "iplk",
    "p": "oñl",
    "a": "qwsz",
    "s": "awedxz",
    "d": "serfcx",
    "f": "drtgvc",
    "g": "ftyhbv",
    "h": "gyujnb",
    "j": "huikmn",
    "k": "jiolm",
    "l": "kopñ",
    "ñ": "pl",
    "z": "asx",
    "x": "zsdc",
    "c": "xdfv",
    "v": "cfgb",
    "b": "vghn",
    "n": "bhjm",
    "m": "njk",
}

# Log-probabilidades del canal ruidoso P(lo escrito | w) por tipo de edición (Kernighan et al., 1990).
_LP_COINCIDENCIA = math.log(0.95)
_LP_SUST_VECINA = math.log(0.045)
_LP_SUST_OTRA = math.log(0.015)
_LP_TRANSPOSICION = math.log(0.035)
_LP_OMISION = math.log(0.030)
_LP_INSERCION = math.log(0.025)

_DISTANCIA_MAX = 2
_TIPOS_PROTEGIDOS = frozenset({"IP", "CIDR", "NUM", "RANGO", "IFAZ"})


def distancia_damerau_levenshtein(origen: str, destino: str) -> int:
    """Distancia de Damerau-Levenshtein (alineación óptima con transposiciones adyacentes)."""
    if origen == destino:
        return 0
    m, n = len(origen), len(destino)
    if m == 0:
        return n
    if n == 0:
        return m

    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        ci = origen[i - 1]
        for j in range(1, n + 1):
            cj = destino[j - 1]
            costo_sust = 0 if ci == cj else 1
            mejor = min(
                dp[i - 1][j] + 1,          # omisión
                dp[i][j - 1] + 1,          # inserción
                dp[i - 1][j - 1] + costo_sust,  # sustitución o coincidencia
            )
            if i > 1 and j > 1 and ci == destino[j - 2] and origen[i - 2] == cj:
                trans = dp[i - 2][j - 2] + 1
                if trans < mejor:
                    mejor = trans
            dp[i][j] = mejor

    return dp[m][n]


def logprob_edicion(escrito: str, candidato: str) -> float:
    """Estima log P(escrito | candidato) sumando el log-costo mínimo por tipo de edición."""
    if escrito == candidato:
        return len(candidato) * _LP_COINCIDENCIA

    m, n = len(candidato), len(escrito)
    # Cada celda guarda (distancia_min, mejor_logprob)
    inf_estado = (m + n + 10, -math.inf)
    dp: list[list[tuple[int, float]]] = [[inf_estado] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = (0, 0.0)

    def _mejor(actual: tuple[int, float], nuevo_d: int, nuevo_lp: float) -> tuple[int, float]:
        if nuevo_d < actual[0]:
            return (nuevo_d, nuevo_lp)
        if nuevo_d == actual[0] and nuevo_lp > actual[1]:
            return (nuevo_d, nuevo_lp)
        return actual

    for i in range(m + 1):
        for j in range(n + 1):
            d_act, lp_act = dp[i][j]
            if d_act > m + n:
                continue
            if i < m and j < n:
                ci, cj = candidato[i], escrito[j]
                if ci == cj:
                    dp[i + 1][j + 1] = _mejor(dp[i + 1][j + 1], d_act, lp_act + _LP_COINCIDENCIA)
                else:
                    lp_s = _LP_SUST_VECINA if cj in _VECINOS_QWERTY.get(ci, "") else _LP_SUST_OTRA
                    dp[i + 1][j + 1] = _mejor(dp[i + 1][j + 1], d_act + 1, lp_act + lp_s)
            if i < m:
                dp[i + 1][j] = _mejor(dp[i + 1][j], d_act + 1, lp_act + _LP_OMISION)
            if j < n:
                dp[i][j + 1] = _mejor(dp[i][j + 1], d_act + 1, lp_act + _LP_INSERCION)
            if i + 1 < m and j + 1 < n and candidato[i] == escrito[j + 1] and candidato[i + 1] == escrito[j]:
                dp[i + 2][j + 2] = _mejor(dp[i + 2][j + 2], d_act + 1, lp_act + _LP_TRANSPOSICION)

    return dp[m][n][1]


class Corrector:
    """Corrector ortográfico de canal ruidoso (AIMA §24.1.2–§24.1.4)."""

    def __init__(
        self,
        vocabulario: set[str],
        lm_palabras: ModeloNGramas,
        lm_caracteres: ModeloNGramas,
    ) -> None:
        self.vocabulario = set(vocabulario)
        self.lm_palabras = lm_palabras
        self.lm_caracteres = lm_caracteres
        # Índice por longitud para filtrar rápido candidatos a distancia <= 2
        self._por_longitud: dict[int, list[str]] = {}
        for w in sorted(self.vocabulario):
            self._por_longitud.setdefault(len(w), []).append(w)

    def _candidatos(self, palabra: str) -> list[str]:
        """Devuelve las palabras del vocabulario a distancia Damerau-Levenshtein ≤ 2."""
        largo = len(palabra)
        candidatos: list[str] = []
        for l_cand in range(max(1, largo - _DISTANCIA_MAX), largo + _DISTANCIA_MAX + 1):
            for w in self._por_longitud.get(l_cand, ()):
                if distancia_damerau_levenshtein(palabra, w) <= _DISTANCIA_MAX:
                    candidatos.append(w)
        return candidatos

    def _logprob_contexto(self, corregidos: list[Token], tokens: list[Token], idx: int, candidato: str) -> float:
        """Calcula la contribución local log P(w_idx = candidato | contexto izq y der) en el LM de palabras."""
        n = self.lm_palabras.n
        offset = n - 1
        izq = [INICIO] * offset + [t.terminal for t in corregidos]
        der = [t.terminal for t in tokens[idx + 1 : idx + n]]
        if idx + n > len(tokens):
            der.append(FIN)
        ventana = izq[len(izq) - offset :] if offset > 0 else []
        secuencia = ventana + [candidato] + der

        lp = 0.0
        for pos in range(len(ventana), len(secuencia)):
            ctx = tuple(secuencia[pos - offset : pos]) if offset > 0 else ()
            lp += self.lm_palabras.logprob_condicional(secuencia[pos], ctx)
        return lp

    def corregir(self, tokens: list[Token]) -> tuple[list[Token], list[tuple[str, str, float]]]:
        """Devuelve (tokens corregidos, [(antes, después, logprob de la corrección)])."""
        corregidos: list[Token] = []
        cambios: list[tuple[str, str, float]] = []

        for i, tok in enumerate(tokens):
            if tok.tipo in _TIPOS_PROTEGIDOS or tok.tipo != "PALABRA" or tok.forma in self.vocabulario:
                corregidos.append(tok)
                continue

            cands = self._candidatos(tok.forma)
            if not cands:
                # Sin candidatos en el vocabulario: puntuar con el modelo de caracteres y conservar como <UNK>
                _ = self.lm_caracteres.logprob(list(tok.forma))
                corregidos.append(tok)
                continue

            mejor_w = cands[0]
            mejor_score = -math.inf
            mejor_desempate = -math.inf

            for w in cands:
                lp_canal = logprob_edicion(tok.forma, w)
                lp_ctx = self._logprob_contexto(corregidos, tokens, i, w)
                score = lp_ctx + lp_canal
                lp_chars = self.lm_caracteres.logprob(list(w))
                if score > mejor_score + 1e-12 or (
                    abs(score - mejor_score) <= 1e-12 and lp_chars > mejor_desempate
                ):
                    mejor_score = score
                    mejor_w = w
                    mejor_desempate = lp_chars

            corregidos.append(Token(mejor_w, mejor_w, "PALABRA"))
            cambios.append((tok.forma, mejor_w, mejor_score))

        return corregidos, cambios
