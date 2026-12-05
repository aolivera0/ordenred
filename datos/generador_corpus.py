"""Generador del corpus sintético y del treebank. Dueño: rol 5.

Estrategia (no circular): se muestrea primero una FormaLogica (o dos en coordinación)
y luego se realiza en texto construyendo al mismo tiempo el árbol de oro compatible
con `gramatica/reglas.pcfg` (contrato C2), sin invocar el intérprete semántico (rol 2).
Las reglas de oro salen de `a_iptables` / `a_acl_cisco` aplicadas a la forma lógica de oro.

Uso previsto:
    PYTHONPATH=src python datos/generador_corpus.py --n 5000 --semilla 2026 --salida datos/
    → datos/train.jsonl (70 %), dev.jsonl (15 %), test.jsonl (15 %)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import random
import sys

_RAIZ = Path(__file__).resolve().parent.parent
if str(_RAIZ) not in sys.path:
    sys.path.insert(0, str(_RAIZ))
if str(_RAIZ / "src") not in sys.path:
    sys.path.insert(0, str(_RAIZ / "src"))

from datos.ruido import agregar_ruido  # noqa: E402
from ordenred.arbol import Arbol, a_corchetes, hojas, preterminales
from ordenred.corpus import guardar_jsonl, validar_registro
from ordenred.cyk import ParserCYK
from ordenred.generador_reglas import a_acl_cisco, a_iptables
from ordenred.objetos import TablaObjetos
from ordenred.pcfg import PCFG
from ordenred.semantica import FormaLogica
from ordenred.tokenizador import Token, tokenizar

# Verbos agrupados por acción y forma (imperativo vs. infinitivo para VMOD).
_VERBOS_IMPERATIVO: dict[str, tuple[str, ...]] = {
    "PERMITIR": ("permite", "acepta", "habilita", "abre", "deja"),
    "BLOQUEAR": ("bloquea", "deniega", "niega", "descarta", "impide", "cierra", "prohibe", "corta"),
    "RECHAZAR": ("rechaza",),
    "LIMITAR": ("limita", "restringe"),
    "REDIRIGIR": ("redirige", "reenvia", "desvia"),
    "ELIMINAR": ("elimina", "borra", "quita"),
    "LISTAR": ("lista", "muestra", "consulta"),
}

_VERBOS_INFINITIVO: dict[str, tuple[str, ...]] = {
    "PERMITIR": ("permitir", "aceptar", "habilitar", "abrir", "dejar"),
    "BLOQUEAR": ("bloquear", "denegar", "negar", "descartar", "impedir", "cerrar", "prohibir", "cortar"),
    "RECHAZAR": ("rechazar",),
    "LIMITAR": ("limitar", "restringir"),
    "REDIRIGIR": ("redirigir", "reenviar", "desviar"),
    "ELIMINAR": ("eliminar", "borrar", "quitar"),
    "LISTAR": ("listar", "mostrar", "consultar"),
}

_MODALES = ("quiero", "necesito", "puedes", "podrias")

_PESOS_ACCIONES: tuple[tuple[str, float], ...] = (
    ("BLOQUEAR", 0.25),
    ("PERMITIR", 0.24),
    ("RECHAZAR", 0.13),
    ("LIMITAR", 0.11),
    ("REDIRIGIR", 0.10),
    ("ELIMINAR", 0.09),
    ("LISTAR", 0.08),
)

_UNIDADES_TIEMPO: tuple[tuple[str, str], ...] = (
    ("segundo", "second"),
    ("minuto", "minute"),
    ("hora", "hour"),
    ("dia", "day"),
)

_CADENAS_LEXICAS: tuple[tuple[str, str], ...] = (
    ("input", "INPUT"),
    ("entrada", "INPUT"),
    ("output", "OUTPUT"),
    ("salida", "OUTPUT"),
    ("forward", "FORWARD"),
    ("reenvio", "FORWARD"),
)

_INTERFACES = ("eth0", "eth1", "eth0.100", "wlan0", "wlan1", "enp3s0", "ens33", "Gi0/1", "Fa0/0")
_PUERTOS_COMUNES = (21, 22, 23, 25, 53, 80, 110, 143, 443, 445, 3306, 3389, 5432, 8080, 8443)
_RANGOS_COMUNES = ((1000, 2000), (8000, 8080), (3000, 3100), (5000, 5050), (6000, 6100), (20000, 21000))
_TASAS_NUMEROS = (5, 10, 15, 20, 30, 50, 100)


# ---------------------------------------------------------------------------
# Constructores de subárboles que respetan exactamente gramatica/reglas.pcfg
# ---------------------------------------------------------------------------


def _hoja(etiqueta: str, texto: str, tipo: str = "PALABRA") -> Arbol:
    return Arbol(etiqueta, [], Token(texto, texto.lower(), tipo))


def _nodo(etiqueta: str, *hijos: Arbol) -> Arbol:
    return Arbol(etiqueta, list(hijos))


def _ip_aleatoria(rng: random.Random) -> str:
    familia = rng.choice(("10.0", "192.168", "172.16"))
    return f"{familia}.{rng.randint(0, 20)}.{rng.randint(1, 250)}"


def _cidr_aleatorio(rng: random.Random) -> str:
    opciones = (
        f"10.{rng.randint(0, 10)}.0.0/16",
        f"10.0.{rng.randint(0, 30)}.0/24",
        f"192.168.{rng.randint(1, 90)}.0/24",
        f"172.16.{rng.randint(0, 15)}.0/24",
        "10.0.0.0/8",
    )
    return rng.choice(opciones)


def _sn_direccion(
    rng: random.Random,
    redes_simples: list[tuple[str, str]],
    tiene_servidor_web: bool,
    solo_ip: bool = False,
    permitir_nhost: bool = True,
) -> tuple[str, Arbol, bool]:
    """Devuelve (direccion_resuelta, subarbol SN, uso_nhost) compatible con reglas.pcfg."""
    if solo_ip:
        variantes = ["ip_sola"]
        if permitir_nhost:
            variantes.extend(["host_ip", "det_host_ip"])
            if tiene_servidor_web:
                variantes.append("servidor_web")
        v = rng.choice(variantes)
    else:
        variantes = ["ip_sola", "cidr_solo", "red_cidr", "det_red_cidr"]
        if permitir_nhost:
            variantes.extend(["host_ip", "det_host_ip"])
        if redes_simples:
            variantes.extend(["red_nombre", "red_nombre"])
        if permitir_nhost and tiene_servidor_web:
            variantes.append("servidor_web")
        v = rng.choice(variantes)

    if v == "ip_sola":
        ip = _ip_aleatoria(rng)
        return ip, _nodo("SN", _hoja("DIR", ip, "IP")), False
    if v == "cidr_solo":
        cidr = _cidr_aleatorio(rng)
        return cidr, _nodo("SN", _hoja("DIR", cidr, "CIDR")), False
    if v == "host_ip":
        ip = _ip_aleatoria(rng)
        nhost = rng.choice(("servidor", "host", "equipo", "maquina", "ip", "direccion"))
        return ip, _nodo("SN", _hoja("NHOST", nhost), _hoja("DIR", ip, "IP")), True
    if v == "det_host_ip":
        ip = _ip_aleatoria(rng)
        nhost = rng.choice(("servidor", "host", "equipo", "maquina", "ip", "direccion"))
        det = "la" if nhost in ("maquina", "ip", "direccion") else "el"
        return ip, _nodo("SN", _hoja("DET", det), _nodo("NUC", _hoja("NHOST", nhost), _hoja("DIR", ip, "IP"))), True
    if v == "red_cidr":
        cidr = _cidr_aleatorio(rng)
        nred = rng.choice(("red", "subred", "segmento"))
        return cidr, _nodo("SN", _hoja("NRED", nred), _hoja("DIR", cidr, "CIDR")), False
    if v == "det_red_cidr":
        cidr = _cidr_aleatorio(rng)
        nred = rng.choice(("red", "subred", "segmento"))
        det = "el" if nred == "segmento" else "la"
        return cidr, _nodo("SN", _hoja("DET", det), _nodo("NUC", _hoja("NRED", nred), _hoja("DIR", cidr, "CIDR"))), False
    if v == "servidor_web":
        return (
            "10.0.0.10",
            _nodo(
                "SN",
                _hoja("DET", "el"),
                _nodo("NUC", _hoja("NHOST", "servidor"), _hoja("NOMBRE", "web")),
            ),
            True,
        )
    # red_nombre: «la red de invitados», «la subred de dmz», «el segmento de oficina»
    nombre, cidr = rng.choice(redes_simples)
    nred = rng.choice(("red", "subred", "segmento"))
    det = "el" if nred == "segmento" else "la"
    nomc = _nodo("NOMC", _hoja("PREP", "de"), _hoja("NOMBRE", nombre))
    return cidr, _nodo("SN", _hoja("DET", det), _nodo("NUC", _hoja("NRED", nred), nomc)), False


def _sn_servicio(rng: random.Random, servicio: str, adjetivo: str | None = None) -> Arbol:
    if adjetivo is not None:
        base_nuc = rng.choice(
            (
                _nodo("NUC", _hoja("SERV", servicio)),
                _nodo("NUC", _hoja("NTRAF", rng.choice(("trafico", "acceso"))), _hoja("SERV", servicio)),
            )
        )
        return _nodo("SN", _hoja("DET", "el"), _nodo("NUC", base_nuc, _hoja("ADJ", adjetivo)))

    variante = rng.choice(("escueto", "det_serv", "det_traf_serv", "cuant_det_traf_serv"))
    if variante == "escueto":
        return _nodo("SN", _hoja("SERV", servicio))
    if variante == "det_serv":
        return _nodo("SN", _hoja("DET", "el"), _nodo("NUC", _hoja("SERV", servicio)))
    if variante == "det_traf_serv":
        ntraf = rng.choice(("trafico", "acceso"))
        return _nodo("SN", _hoja("DET", "el"), _nodo("NUC", _hoja("NTRAF", ntraf), _hoja("SERV", servicio)))
    ntraf = rng.choice(("trafico", "acceso"))
    sn_int = _nodo("SN", _hoja("DET", "el"), _nodo("NUC", _hoja("NTRAF", ntraf), _hoja("SERV", servicio)))
    return _nodo("SN", _hoja("CUANT", "todo"), sn_int)


def _sn_proto_o_trafico(rng: random.Random, proto: str, adjetivo: str | None = None) -> Arbol:
    if proto == "any":
        ntraf = rng.choice(("trafico", "acceso", "conexiones", "paquetes", "peticiones"))
        det = "las" if ntraf in ("conexiones", "peticiones") else ("los" if ntraf == "paquetes" else "el")
        nuc: Arbol = _nodo("NUC", _hoja("NTRAF", ntraf))
        if adjetivo is not None:
            adj_forma = adjetivo + "s" if ntraf in ("conexiones", "paquetes", "peticiones") else adjetivo
            nuc = _nodo("NUC", nuc, _hoja("ADJ", adj_forma))
        return _nodo("SN", _hoja("DET", det), nuc)

    if adjetivo is not None:
        nuc = _nodo("NUC", _hoja("NTRAF", "trafico"), _hoja("PROTO", proto))
        return _nodo("SN", _hoja("DET", "el"), _nodo("NUC", nuc, _hoja("ADJ", adjetivo)))

    variante = rng.choice(("proto", "traf_proto", "det_traf_proto", "det_nproto"))
    if variante == "proto":
        return _nodo("SN", _hoja("PROTO", proto))
    if variante == "traf_proto":
        return _nodo("SN", _hoja("NTRAF", "trafico"), _hoja("PROTO", proto))
    if variante == "det_traf_proto":
        ntraf = rng.choice(("trafico", "paquetes", "conexiones"))
        det = "las" if ntraf == "conexiones" else ("los" if ntraf == "paquetes" else "el")
        return _nodo("SN", _hoja("DET", det), _nodo("NUC", _hoja("NTRAF", ntraf), _hoja("PROTO", proto)))
    return _nodo("SN", _hoja("DET", "el"), _nodo("NUC", _hoja("NPROTO", "protocolo"), _hoja("PROTO", proto)))


def _sn_puerto(rng: random.Random, puerto: tuple[int, int]) -> Arbol:
    if puerto[0] == puerto[1]:
        num_str = str(puerto[0])
        if rng.random() < 0.65:
            return _nodo("SN", _hoja("DET", "el"), _nodo("NUC", _hoja("NPUERTO", "puerto"), _hoja("NUMERO", num_str, "NUM")))
        return _nodo("SN", _hoja("NPUERTO", "puerto"), _hoja("NUMERO", num_str, "NUM"))
    sep = rng.choice(("-", ":"))
    rango_str = f"{puerto[0]}{sep}{puerto[1]}"
    if rng.random() < 0.6:
        return _nodo("SN", _hoja("DET", "los"), _nodo("NUC", _hoja("NPUERTO", "puertos"), _hoja("RANGO", rango_str, "RANGO")))
    return _nodo("SN", _hoja("NPUERTO", "puertos"), _hoja("RANGO", rango_str, "RANGO"))


def _sn_interfaz(rng: random.Random, ifaz: str) -> Arbol:
    if rng.random() < 0.55:
        return _nodo("SN", _hoja("IFAZ", ifaz, "IFAZ"))
    return _nodo("SN", _hoja("DET", "la"), _nodo("NUC", _hoja("NIFAZ", "interfaz"), _hoja("IFAZ", ifaz, "IFAZ")))


def _sp_origen(rng: random.Random, sn_dir: Arbol) -> Arbol:
    prep = rng.choices(("desde", "de"), weights=(0.75, 0.25))[0]
    return _nodo("SP", _hoja("PORIG", prep), sn_dir)


def _sp_destino(rng: random.Random, sn_dir: Arbol) -> Arbol:
    prep = rng.choice(("hacia", "a", "para"))
    return _nodo("SP", _hoja("PDEST", prep), sn_dir)


def _sp_puerto(rng: random.Random, puerto: tuple[int, int]) -> Arbol:
    return _nodo("SP", _hoja("PPUERTO", "por"), _sn_puerto(rng, puerto))


def _sp_puerto_origen(rng: random.Random, puerto: tuple[int, int]) -> Arbol:
    return _nodo("SP", _hoja("PORIG", "desde"), _sn_puerto(rng, puerto))


def _sp_interfaz(rng: random.Random, ifaz: str) -> Arbol:
    return _nodo("SP", _hoja("PEN", "en"), _sn_interfaz(rng, ifaz))


def _sp_cadena(rng: random.Random, cadena_lex: str) -> Arbol:
    sn_cad = _nodo("SN", _hoja("DET", "la"), _nodo("NUC", _hoja("NCADENA", "cadena"), _hoja("CADENA", cadena_lex)))
    return _nodo("SP", _hoja("PEN", "en"), sn_cad)


def _sp_limite(rng: random.Random, numero: int, unidad_es: str) -> Arbol:
    ntraf = rng.choice(("conexiones", "paquetes", "peticiones", "solicitudes"))
    cant = _nodo("CANT", _hoja("NUMERO", str(numero), "NUM"), _hoja("NTRAF", ntraf))
    tasa = _nodo("TASA", _hoja("PPUERTO", "por"), _hoja("NTIEMPO", unidad_es))
    return _nodo("SP", _hoja("PDEST", "a"), _nodo("LIM", cant, tasa))


def _elegir_verbo(rng: random.Random, accion: str) -> tuple[Arbol, bool]:
    """Devuelve (hoja VACC, lleva_modal)."""
    if rng.random() < 0.14:
        return _hoja("VACC", rng.choice(_VERBOS_INFINITIVO[accion])), True
    return _hoja("VACC", rng.choice(_VERBOS_IMPERATIVO[accion])), False


def _envolver_oracion(rng: random.Random, sv: Arbol, lleva_modal: bool) -> Arbol:
    if lleva_modal:
        return _nodo("S", _hoja("VMOD", rng.choice(_MODALES)), sv)
    return _nodo("S", sv)


# ---------------------------------------------------------------------------
# Muestreo de FormaLogica + realización simultánea del árbol de oro
# ---------------------------------------------------------------------------


def _generar_ejemplo(
    rng: random.Random,
    servicios: list[tuple[str, str, int | None]],
    redes_simples: list[tuple[str, str]],
    tiene_servidor_web: bool,
) -> tuple[Arbol, list[FormaLogica]]:
    """Muestrea primero la(s) FormaLogica(s) y construye el árbol de oro correspondiente."""
    acciones = [a for a, _ in _PESOS_ACCIONES]
    pesos = [p for _, p in _PESOS_ACCIONES]
    accion = rng.choices(acciones, weights=pesos)[0]

    vacc, lleva_modal = _elegir_verbo(rng, accion)

    # 1. LISTAR
    if accion == "LISTAR":
        modo = rng.choice(("reglas", "cadena", "reglas_en_cadena"))
        if modo == "reglas":
            sn = _nodo("SN", _hoja("DET", "las"), _nodo("NUC", _hoja("NREGLA", "reglas")))
            sv = _nodo("SV", vacc, sn)
            return _envolver_oracion(rng, sv, lleva_modal), [FormaLogica("LISTAR", cadena="INPUT")]
        cad_lex, cad_val = rng.choice(_CADENAS_LEXICAS)
        if modo == "cadena":
            sn = _nodo("SN", _hoja("DET", "la"), _nodo("NUC", _hoja("NCADENA", "cadena"), _hoja("CADENA", cad_lex)))
            sv = _nodo("SV", vacc, sn)
            return _envolver_oracion(rng, sv, lleva_modal), [FormaLogica("LISTAR", cadena=cad_val)]
        sn = _nodo("SN", _hoja("DET", "las"), _nodo("NUC", _hoja("NREGLA", "reglas")))
        sv = _nodo("SV", _nodo("SV", vacc, sn), _sp_cadena(rng, cad_lex))
        return _envolver_oracion(rng, sv, lleva_modal), [FormaLogica("LISTAR", cadena=cad_val)]

    # 2. REDIRIGIR (siempre requiere redirigir_a con dirección IP/host)
    if accion == "REDIRIGIR":
        serv_nom, proto, puerto = rng.choice([s for s in servicios if s[2] is not None])
        sn_obj = _sn_servicio(rng, serv_nom)
        sv = _nodo("SV", vacc, sn_obj)

        origen: str | None = None
        uso_nhost = False
        if rng.random() < 0.45:
            origen, sn_orig, uso_nhost = _sn_direccion(rng, redes_simples, tiene_servidor_web)
            sv = _nodo("SV", sv, _sp_origen(rng, sn_orig))

        ip_blanco, sn_blanco, _ = _sn_direccion(
            rng, redes_simples, tiene_servidor_web, solo_ip=True, permitir_nhost=not uso_nhost
        )
        sv = _nodo("SV", sv, _sp_destino(rng, sn_blanco))

        interfaz: str | None = None
        if rng.random() < 0.25:
            interfaz = rng.choice(_INTERFACES)
            sv = _nodo("SV", sv, _sp_interfaz(rng, interfaz))

        fl = FormaLogica(
            accion="REDIRIGIR",
            protocolo=proto,
            origen=origen,
            puerto_destino=(puerto, puerto),
            interfaz=interfaz.lower() if interfaz is not None else None,
            redirigir_a=ip_blanco,
        )
        return _envolver_oracion(rng, sv, lleva_modal), [fl]

    # 3. LIMITAR (siempre incluye SP -> PDEST LIM con tasa)
    if accion == "LIMITAR":
        usar_serv = rng.random() < 0.70
        if usar_serv:
            serv_nom, proto, puerto_num = rng.choice(servicios)
            sn_obj = _sn_servicio(rng, serv_nom)
            puerto_dest = (puerto_num, puerto_num) if puerto_num is not None else None
        else:
            proto = rng.choice(("tcp", "udp", "icmp", "any"))
            sn_obj = _sn_proto_o_trafico(rng, proto)
            puerto_dest = None

        sv = _nodo("SV", vacc, sn_obj)
        origen = None
        if rng.random() < 0.45:
            origen, sn_orig, _ = _sn_direccion(rng, redes_simples, tiene_servidor_web)
            sv = _nodo("SV", sv, _sp_origen(rng, sn_orig))

        num_tasa = rng.choice(_TASAS_NUMEROS)
        uni_es, uni_en = rng.choice(_UNIDADES_TIEMPO)
        sv = _nodo("SV", sv, _sp_limite(rng, num_tasa, uni_es))

        interfaz = None
        if rng.random() < 0.20:
            interfaz = rng.choice(_INTERFACES)
            sv = _nodo("SV", sv, _sp_interfaz(rng, interfaz))

        fl = FormaLogica(
            accion="LIMITAR",
            protocolo=proto,
            origen=origen,
            puerto_destino=puerto_dest,
            interfaz=interfaz.lower() if interfaz is not None else None,
            tasa=f"{num_tasa}/{uni_en}",
        )
        return _envolver_oracion(rng, sv, lleva_modal), [fl]

    # 4. Coordinación de dos servicios (para PERMITIR / BLOQUEAR / RECHAZAR — aporta a E3)
    if accion in ("PERMITIR", "BLOQUEAR", "RECHAZAR") and rng.random() < 0.14:
        s1, s2 = rng.sample(servicios, 2)
        sn1 = _nodo("SN", _hoja("SERV", s1[0]))
        sn2 = _nodo("SN", _hoja("SERV", s2[0]))
        sn_coord = _nodo("SN", sn1, _nodo("SNC", _hoja("CONJ", "y"), sn2))
        sv = _nodo("SV", vacc, sn_coord)

        origen = None
        destino = None
        interfaz = None
        uso_nhost = False
        if rng.random() < 0.70:
            origen, sn_orig, uso_nhost = _sn_direccion(rng, redes_simples, tiene_servidor_web)
            sv = _nodo("SV", sv, _sp_origen(rng, sn_orig))
        if rng.random() < 0.35:
            destino, sn_dest, _ = _sn_direccion(
                rng, redes_simples, tiene_servidor_web, permitir_nhost=not uso_nhost
            )
            sv = _nodo("SV", sv, _sp_destino(rng, sn_dest))
        if rng.random() < 0.20:
            interfaz = rng.choice(_INTERFACES)
            sv = _nodo("SV", sv, _sp_interfaz(rng, interfaz))

        fls = [
            FormaLogica(
                accion=accion,
                protocolo=s[1],
                origen=origen,
                destino=destino,
                puerto_destino=(s[2], s[2]) if s[2] is not None else None,
                interfaz=interfaz.lower() if interfaz is not None else None,
            )
            for s in (s1, s2)
        ]
        return _envolver_oracion(rng, sv, lleva_modal), fls

    # 5. Reglas generales: PERMITIR, BLOQUEAR, RECHAZAR, ELIMINAR
    adjetivo: str | None = None
    cadena = "INPUT"
    if rng.random() < 0.18:
        adjetivo, cadena = rng.choice((("entrante", "INPUT"), ("saliente", "OUTPUT")))

    tipo_nucleo = rng.choices(("servicio", "proto_trafico", "puerto_directo"), weights=(0.52, 0.36, 0.12))[0]

    proto = "any"
    puerto_dest: tuple[int, int] | None = None
    puerto_orig: tuple[int, int] | None = None

    if tipo_nucleo == "servicio":
        serv_nom, proto, puerto_num = rng.choice(servicios)
        sn_obj = _sn_servicio(rng, serv_nom, adjetivo=adjetivo)
        puerto_dest = (puerto_num, puerto_num) if puerto_num is not None else None
    elif tipo_nucleo == "puerto_directo":
        adjetivo = None
        cadena = "INPUT"
        proto = "tcp"
        if rng.random() < 0.75:
            p = rng.choice(_PUERTOS_COMUNES)
            puerto_dest = (p, p)
        else:
            puerto_dest = rng.choice(_RANGOS_COMUNES)
        sn_obj = _sn_puerto(rng, puerto_dest)
    else:
        proto = rng.choices(("any", "tcp", "udp", "icmp"), weights=(0.35, 0.30, 0.20, 0.15))[0]
        sn_obj = _sn_proto_o_trafico(rng, proto, adjetivo=adjetivo)

    sv = _nodo("SV", vacc, sn_obj)

    origen = None
    destino = None
    interfaz = None

    # Complementos preposicionales (SV -> SV SP, fuente natural de ambigüedad con SN -> SN SP)
    uso_nhost = False
    if rng.random() < 0.65:
        origen, sn_orig, uso_nhost = _sn_direccion(rng, redes_simples, tiene_servidor_web)
        sv = _nodo("SV", sv, _sp_origen(rng, sn_orig))

    if rng.random() < 0.45:
        destino, sn_dest, _ = _sn_direccion(
            rng, redes_simples, tiene_servidor_web, permitir_nhost=not uso_nhost
        )
        sv = _nodo("SV", sv, _sp_destino(rng, sn_dest))

    # Puerto destino opcional si todavía no hay puerto y protocolo != icmp
    if puerto_dest is None and proto != "icmp" and rng.random() < 0.40:
        if rng.random() < 0.75:
            p = rng.choice(_PUERTOS_COMUNES)
            puerto_dest = (p, p)
        else:
            puerto_dest = rng.choice(_RANGOS_COMUNES)
        if proto == "any":
            proto = "tcp"
        sv = _nodo("SV", sv, _sp_puerto(rng, puerto_dest))

    # Puerto origen ocasional (cuando proto es tcp o udp y no hay origen ya o además)
    if proto in ("tcp", "udp") and rng.random() < 0.10:
        po = rng.choice(_PUERTOS_COMUNES)
        puerto_orig = (po, po)
        sv = _nodo("SV", sv, _sp_puerto_origen(rng, puerto_orig))

    # Interfaz ocasional
    if rng.random() < 0.18:
        interfaz = rng.choice(_INTERFACES)
        sv = _nodo("SV", sv, _sp_interfaz(rng, interfaz))

    # Cadena explícita ocasional si no hubo adjetivo
    if adjetivo is None and rng.random() < 0.10:
        cad_lex, cadena = rng.choice(_CADENAS_LEXICAS)
        sv = _nodo("SV", sv, _sp_cadena(rng, cad_lex))

    fl = FormaLogica(
        accion=accion,
        protocolo=proto,
        origen=origen,
        destino=destino,
        puerto_destino=puerto_dest,
        puerto_origen=puerto_orig,
        cadena=cadena,
        interfaz=interfaz.lower() if interfaz is not None else None,
    )
    return _envolver_oracion(rng, sv, lleva_modal), [fl]


def generar(n: int, semilla: int, ruta_gramatica: str, ruta_objetos: str) -> list[dict]:
    """Devuelve n registros que cumplen C5 (validados con ordenred.corpus.validar_registro).

    Estrategia no circular: muestrea primero `FormaLogica` y genera texto + árbol de oro
    usando `ruta_gramatica` y `ruta_objetos`, marcando `ambigua` mediante `ParserCYK` (k=2).
    """
    if n < 0:
        raise ValueError(f"n debe ser >= 0, se recibió {n!r}")
    if n == 0:
        return []

    pcfg = PCFG.desde_archivo(ruta_gramatica)
    parser = ParserCYK(pcfg)
    tabla = TablaObjetos.desde_archivo(ruta_objetos)

    # Extraer servicios y redes presentes tanto en objetos.json como en el léxico de la gramática
    servs_gram = sorted({r.der[0].strip('"') for r in pcfg.reglas if r.es_lexica and r.izq == "SERV"})
    nombres_gram = sorted({r.der[0].strip('"') for r in pcfg.reglas if r.es_lexica and r.izq == "NOMBRE"})

    servicios: list[tuple[str, str, int | None]] = []
    for nom in servs_gram:
        info = tabla.servicio(nom)
        if info is not None:
            servicios.append((nom, info[0], info[1]))

    redes_simples: list[tuple[str, str]] = []
    for nom in nombres_gram:
        dir_red = tabla.red(nom)
        if dir_red is not None:
            redes_simples.append((nom, dir_red))

    tiene_servidor_web = tabla.red("servidor web") is not None and "web" in nombres_gram

    if not servicios:
        raise ValueError("no hay servicios en común entre la gramática y objetos.json")

    rng = random.Random(semilla)
    rng_ruido = random.Random(semilla + 1)
    cache_ambigua: dict[tuple[str, ...], bool] = {}

    registros: list[dict] = []
    for idx in range(1, n + 1):
        arbol, formas = _generar_ejemplo(rng, servicios, redes_simples, tiene_servidor_web)
        hojas_arbol = hojas(arbol)
        orden = " ".join(t.texto for t in hojas_arbol)
        toks = tokenizar(orden)
        formas_tok = [t.forma for t in toks]
        terminales = tuple(t.terminal for t in toks)

        if terminales not in cache_ambigua:
            arboles_cyk = parser.analizar(list(terminales), k=2)
            cache_ambigua[terminales] = len(arboles_cyk) >= 2
        ambigua = cache_ambigua[terminales]

        reg = {
            "id": f"sint-{idx:06d}",
            "orden": orden,
            "orden_ruidosa": agregar_ruido(orden, 0.10, rng_ruido),
            "intencion": formas[0].accion,
            "tokens": formas_tok,
            "etiquetas": preterminales(arbol),
            "arbol": a_corchetes(arbol),
            "formas_logicas": [fl.a_dict() for fl in formas],
            "iptables": a_iptables(formas),
            "acl": a_acl_cisco(formas),
            "ambigua": ambigua,
            "fuente": "sintetico",
        }
        errores = validar_registro(reg)
        if errores:
            raise ValueError(f"Registro generado inválido {reg['id']!r}: {errores}")
        registros.append(reg)

    return registros


def dividir(
    registros: list[dict],
    semilla: int = 2026,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Divide `registros` en (train 70 %, dev 15 %, test 15 %) de forma reproducible.

    Estratifica por `intencion` cuando el campo existe para mantener proporciones
    balanceadas en las tres particiones sin mutar la lista de entrada.
    """
    if not isinstance(registros, list):
        raise TypeError(f"registros debe ser list, no {type(registros).__name__}")
    if not registros:
        return [], [], []

    rng = random.Random(semilla)
    grupos: dict[str, list[dict]] = defaultdict(list)
    for r in registros:
        clave = str(r.get("intencion", ""))
        grupos[clave].append(r)

    train: list[dict] = []
    dev: list[dict] = []
    test: list[dict] = []

    for clave in sorted(grupos):
        bloque = list(grupos[clave])
        rng.shuffle(bloque)
        total = len(bloque)
        n_train = int(round(total * 0.70))
        n_dev = int(round(total * 0.15))
        if n_train + n_dev > total:
            n_dev = max(0, total - n_train)
        train.extend(bloque[:n_train])
        dev.extend(bloque[n_train : n_train + n_dev])
        test.extend(bloque[n_train + n_dev :])

    rng.shuffle(train)
    rng.shuffle(dev)
    rng.shuffle(test)
    return train, dev, test


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Genera el corpus sintético de OrdenRed (contrato C5).")
    parser.add_argument("--n", type=int, default=5000, help="Número total de registros a generar.")
    parser.add_argument("--semilla", type=int, default=2026, help="Semilla para reproducibilidad.")
    parser.add_argument(
        "--gramatica",
        default="src/ordenred/gramatica/reglas.pcfg",
        help="Ruta a la gramática PCFG.",
    )
    parser.add_argument(
        "--objetos",
        default="src/ordenred/gramatica/objetos.json",
        help="Ruta a la tabla de objetos de red.",
    )
    parser.add_argument("--salida", default="datos", help="Directorio donde escribir train/dev/test.jsonl.")
    args = parser.parse_args(argv)

    registros = generar(args.n, args.semilla, args.gramatica, args.objetos)
    train, dev, test = dividir(registros, semilla=args.semilla)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    guardar_jsonl(train, salida / "train.jsonl")
    guardar_jsonl(dev, salida / "dev.jsonl")
    guardar_jsonl(test, salida / "test.jsonl")
    print(f"Generados {len(registros)} registros -> train={len(train)}, dev={len(dev)}, test={len(test)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
