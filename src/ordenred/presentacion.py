"""Presentación del `Resultado` (C7) para la CLI y la GUI, sin depender de tkinter. Dueño: rol 6.

Aquí vive toda la lógica de la interfaz que se puede probar sin pantalla: el árbol en ASCII, la
disposición del árbol para dibujarlo en un Canvas, las barras de P(intención), el resaltado de las
correcciones y el texto completo que imprime la CLI. `gui.py` solo dibuja lo que esto le entrega.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

from .arbol import Arbol


def formato_prob(logprob: float) -> str:
    """'0.0001944' o '1.512e-06' a partir de log P (logaritmo natural); '0' si log P = -inf."""
    if logprob == -math.inf:
        return "0"
    return f"{math.exp(logprob):.4g}"


# ------------------------------------------------------------------------------ árbol en ASCII (CLI)


def arbol_ascii(arbol: Arbol) -> list[str]:
    """Líneas del árbol con ramas ASCII. Los preterminales muestran «ETIQUETA: palabra como se escribió».

    S
    `-- SV
        |-- VACC: bloquea
        `-- SN
            `-- SERV: ssh
    """
    lineas: list[str] = []

    def rotulo(a: Arbol) -> str:
        return f"{a.etiqueta}: {a.token.texto}" if a.es_preterminal else a.etiqueta

    def visitar(a: Arbol, prefijo: str, ultimo: bool, raiz: bool) -> None:
        if raiz:
            lineas.append(rotulo(a))
            hijo_prefijo = ""
        else:
            lineas.append(prefijo + ("`-- " if ultimo else "|-- ") + rotulo(a))
            hijo_prefijo = prefijo + ("    " if ultimo else "|   ")
        for i, h in enumerate(a.hijos):
            visitar(h, hijo_prefijo, i == len(a.hijos) - 1, False)

    visitar(arbol, "", True, True)
    return lineas


# ------------------------------------------------------------------------------ árbol para el Canvas (GUI)


@dataclass
class NodoDibujo:
    """Un nodo del árbol ya ubicado en una rejilla: columna x (puede ser fraccionaria) y fila y."""

    id: int
    texto: str  # etiqueta o palabra
    detalle: str  # "P = 1.944e-04" en los no terminales; "" en las palabras
    x: float
    y: int
    padre: int | None
    es_palabra: bool


def disponer_arbol(arbol: Arbol) -> list[NodoDibujo]:
    """Disposición en capas: cada palabra ocupa una columna (0, 1, 2…) en la última fila, cada nodo
    interno queda centrado sobre sus hijos y su fila es su profundidad. Los preterminales llevan debajo
    un nodo palabra. Devuelve los nodos en preorden (el primero es la raíz)."""
    nodos: list[NodoDibujo] = []

    def profundidad(a: Arbol) -> int:
        return 1 if a.es_preterminal else 1 + max(profundidad(h) for h in a.hijos)

    fila_palabras = profundidad(arbol)
    siguiente_columna = [0]

    def visitar(a: Arbol, y: int, padre: int | None) -> float:
        yo = len(nodos)
        nodos.append(NodoDibujo(yo, a.etiqueta, f"P = {formato_prob(a.logprob)}", 0.0, y, padre, False))
        if a.es_preterminal:
            x = float(siguiente_columna[0])
            siguiente_columna[0] += 1
            nodos.append(NodoDibujo(len(nodos), a.token.texto, "", x, fila_palabras, yo, True))
        else:
            xs = [visitar(h, y + 1, yo) for h in a.hijos]
            x = (xs[0] + xs[-1]) / 2
        nodos[yo].x = x
        return x

    visitar(arbol, 0, None)
    return nodos


def a_pixeles(nodos: list[NodoDibujo], ancho_columna: int = 90, alto_fila: int = 56, margen: int = 40):
    """{id: (px, py)} y el tamaño (ancho, alto) del dibujo completo."""
    pos = {n.id: (margen + n.x * ancho_columna, margen + n.y * alto_fila) for n in nodos}
    ancho = margen * 2 + (max(n.x for n in nodos) if nodos else 0) * ancho_columna
    alto = margen * 2 + (max(n.y for n in nodos) if nodos else 0) * alto_fila
    return pos, (int(ancho), int(alto))


# ------------------------------------------------------------------------------ intención y correcciones


def barras_intencion(prob_intencion: dict[str, float], largo_max: int = 200) -> list[tuple[str, float, int]]:
    """[(clase, P, largo de la barra en píxeles)] de mayor a menor P (empates: orden alfabético)."""
    orden = sorted(prob_intencion.items(), key=lambda kv: (-kv[1], kv[0]))
    return [(c, p, max(0, round(p * largo_max))) for c, p in orden]


def segmentos_correcciones(tokens, correcciones: list[tuple[str, str, float]]) -> list[tuple[str, str | None]]:
    """[(texto del token, palabra original si fue corregido o None)] para resaltar las correcciones.

    El contrato C6 no dice en qué posición quedó cada corrección; se marca, en orden, el primer token aún
    no marcado cuya forma es la palabra corregida."""
    marcas: dict[int, str] = {}
    for antes, despues, _lp in correcciones:
        for i, t in enumerate(tokens):
            if i not in marcas and t.forma == despues:
                marcas[i] = antes
                break
    return [(t.texto, marcas.get(i)) for i, t in enumerate(tokens)]


def texto_formas_logicas(formas_logicas) -> list[str]:
    """`FormaLogica.a_logica()`; si aún es un stub (rol 2) se muestra `a_dict()` en JSON."""
    lineas = []
    for fl in formas_logicas:
        try:
            lineas.append(fl.a_logica())
        except NotImplementedError:
            lineas.append(json.dumps(fl.a_dict(), ensure_ascii=False))
    return lineas


# ------------------------------------------------------------------------------ salida completa de la CLI


def formatear_resultado(r, formato: str = "ambos", mostrar_arbol: bool = False, mostrar_tiempos: bool = False) -> str:
    """Texto que imprime `cli traducir` para un `Resultado`."""
    out = [f"Orden: {r.texto}"]
    if r.tokens:
        out.append("Tokens: " + "  ".join(f"{t.texto}<{t.tipo}>" if t.tipo != "PALABRA" else t.texto for t in r.tokens))
    if r.correcciones:
        out.append("Correcciones: " + ", ".join(f"{a} -> {d} (log P = {lp:.3f})" for a, d, lp in r.correcciones))
    if r.intencion is not None:
        probs = ", ".join(f"{c} {p:.3f}" for c, p, _ in barras_intencion(r.prob_intencion)[:3])
        out.append(f"Intención: {r.intencion}  (P: {probs})")
    if r.etiquetas_unk:
        out.append("Etiquetas del HMM: " + ", ".join(f"{r.tokens[i].texto} -> {e}" for i, e in sorted(r.etiquetas_unk.items())))
    if r.arboles:
        out.append(f"Árboles: {len(r.arboles)}; mejor log P = {r.arboles[0].logprob:.4f} (P = {formato_prob(r.arboles[0].logprob)})")
        if mostrar_arbol:
            for i, a in enumerate(r.arboles, 1):
                out.append(f"\nÁrbol {i} de {len(r.arboles)}  log P = {a.logprob:.4f}  P = {formato_prob(a.logprob)}")
                out.extend("  " + linea for linea in arbol_ascii(a))
            out.append("")
    if r.formas_logicas:
        out.append("Forma lógica:")
        out.extend("  " + linea for linea in texto_formas_logicas(r.formas_logicas))
    if formato in ("iptables", "ambos") and r.iptables:
        out.append("iptables:")
        out.extend("  " + regla for regla in r.iptables)
    if formato in ("acl", "ambos") and r.acl:
        out.append("ACL Cisco:")
        out.extend("  " + regla for regla in r.acl)
    if r.advertencias:
        out.append("Advertencias:")
        out.extend("  - " + a for a in r.advertencias)
    if mostrar_tiempos and r.tiempos_ms:
        out.append("Tiempos (ms): " + ", ".join(f"{e} {t:.2f}" for e, t in r.tiempos_ms.items()))
    return "\n".join(out)


def resultado_a_dict(r) -> dict:
    """`Resultado` en un diccionario apto para JSON (`cli traducir --json`)."""
    from .arbol import a_corchetes

    return {
        "texto": r.texto,
        "tokens": [{"texto": t.texto, "forma": t.forma, "tipo": t.tipo} for t in r.tokens],
        "correcciones": [list(c) for c in r.correcciones],
        "intencion": r.intencion,
        "prob_intencion": r.prob_intencion,
        "etiquetas_unk": {str(k): v for k, v in r.etiquetas_unk.items()},
        "arboles": [{"corchetes": a_corchetes(a), "logprob": a.logprob} for a in r.arboles],
        "formas_logicas": [fl.a_dict() for fl in r.formas_logicas],
        "iptables": r.iptables,
        "acl": r.acl,
        "advertencias": r.advertencias,
        "tiempos_ms": r.tiempos_ms,
    }
