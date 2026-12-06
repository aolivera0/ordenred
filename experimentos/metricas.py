"""Métricas de punta a punta: compara un `Resultado` del pipeline (C7) con un registro de oro (C5). Dueño: rol 7.

Las usa E1 y sirven para E2 y E3. Cada comparación devuelve True/False, o None cuando el registro no trae
oro para ese nivel (p. ej. un registro sin árbol).

Niveles (de menos a más exigente):
- intencion: la clase del clasificador coincide con `intencion`.
- arbol: el mejor árbol, serializado con `a_corchetes`, es idéntico a `arbol` (estructura y hojas).
  Se compara la serialización y no `Arbol.__eq__`, porque este último también compara logprob.
- formas_logicas: el multiconjunto de formas lógicas coincide con `formas_logicas` (el orden no importa).
- iptables / acl: la lista de reglas coincide exactamente, en el mismo orden.
"""
from __future__ import annotations

import json

from ordenred.arbol import a_corchetes
from ordenred.semantica import FormaLogica


def _clave_fl(d: dict) -> str:
    """Forma canónica de una forma lógica: pasa por FormaLogica para normalizar valores por omisión."""
    return json.dumps(FormaLogica.desde_dict(d).a_dict(), sort_keys=True, ensure_ascii=False)


def comparar(resultado, registro: dict) -> dict:
    """Aciertos de un `Resultado` frente a un registro C5. No lanza excepciones por datos faltantes."""
    oro_arbol = registro.get("arbol")
    mejor = resultado.arboles[0] if resultado.arboles else None
    if oro_arbol is None:
        arbol_ok = None
    else:
        arbol_ok = mejor is not None and a_corchetes(mejor) == oro_arbol

    pred_fl = sorted(_clave_fl(fl.a_dict()) for fl in resultado.formas_logicas)
    oro_fl = sorted(_clave_fl(d) for d in registro["formas_logicas"])

    return {
        "intencion_ok": resultado.intencion == registro["intencion"],
        "arbol_ok": arbol_ok,
        "formas_logicas_ok": pred_fl == oro_fl,
        "iptables_ok": list(resultado.iptables) == list(registro["iptables"]),
        "acl_ok": list(resultado.acl) == list(registro["acl"]),
        "sin_analisis": not resultado.arboles,
        "n_arboles": len(resultado.arboles),
        "ambigua": bool(registro.get("ambigua", False)),
        "tiempo_ms": sum(resultado.tiempos_ms.values()) if resultado.tiempos_ms else None,
    }


METRICAS_E1 = ("intencion_ok", "arbol_ok", "formas_logicas_ok", "iptables_ok", "acl_ok", "sin_analisis")
