"""M8 · Forma lógica → reglas de firewall (contrato C6). Dueño: rol 2.

Salida principal: iptables. Secundaria: ACL extendida numerada de Cisco IOS
(CIDR → máscara wildcard, eq / range, permit / deny).
No es una técnica del capítulo 24: es el «pegamento» de salida. Por eso estas
funciones no citan AIMA; la composición que produce la FormaLogica sí lo hace.
"""
from __future__ import annotations

from .objetos import validar_direccion
from .semantica import FormaLogica

# El salto de iptables. RECHAZAR avisa al origen (REJECT); BLOQUEAR tira el paquete (DROP).
_SALTO = {
    "PERMITIR": "ACCEPT",
    "BLOQUEAR": "DROP",
    "RECHAZAR": "REJECT",
}

# Cisco IOS solo tiene permit y deny. REJECT no existe: se traduce como deny.
_ACE = {
    "PERMITIR": "permit",
    "BLOQUEAR": "deny",
    "RECHAZAR": "deny",
}

# Estas acciones no tienen una línea de ACL extendida. ELIMINAR tampoco:
# borrar una entrada no es permitir ni denegar.
_SIN_ACL = ("LIMITAR", "REDIRIGIR", "LISTAR", "ELIMINAR")

# 32 unos. Sirve para el complemento a 1 de la máscara (el wildcard).
_TODOS_LOS_BITS = 0xFFFFFFFF


def a_iptables(fls: list[FormaLogica]) -> list[str]:
    """Una línea de iptables por forma lógica.

    Orden de las opciones, el mismo de mini_corpus.jsonl:
    iptables [-t nat] -A|-D|-L <cadena> -s -d -p --sport --dport -i [-m limit --limit] -j ...
    Se omite -p cuando el protocolo es any, y no se escribe un puerto vacío.
    Un rango sale como 1000:2000. --sport va antes que --dport, igual que -s antes que -d.
    """
    return [_linea_iptables(fl) for fl in fls]


def a_acl_cisco(fls: list[FormaLogica], numero: int = 101) -> list[str]:
    """Una línea de ACL extendida por forma lógica.

    access-list N permit|deny proto origen destino [eq P | range A B].
    Una IP suelta se escribe «host X»; un CIDR, «red wildcard»; lo que falta, «any».
    El protocolo any se escribe ip. LIMITAR, REDIRIGIR, LISTAR y ELIMINAR no tienen
    equivalente y devuelven un comentario en lugar de fallar.
    """
    if isinstance(numero, bool) or not isinstance(numero, int):
        raise ValueError(f"el número de ACL debe ser un entero, no {numero!r}")
    return [_linea_acl(fl, numero) for fl in fls]


def _linea_iptables(fl: FormaLogica) -> str:
    if fl.accion == "LISTAR":
        # -L no acepta el filtro de la forma lógica: solo muestra la cadena.
        return f"iptables -L {fl.cadena}"
    _exigir_puertos_con_transporte(fl)
    filtro = _filtro(fl)
    if fl.accion == "REDIRIGIR":
        if not fl.redirigir_a:
            raise ValueError("REDIRIGIR exige redirigir_a (el blanco del DNAT)")
        _token(fl.redirigir_a, "redirigir_a")
        # El destino nuevo se decide en PREROUTING, antes de elegir INPUT o FORWARD.
        partes = ["iptables", "-t", "nat", "-A", "PREROUTING", *filtro, "-j", "DNAT", "--to-destination", fl.redirigir_a]
        return " ".join(partes)
    if fl.accion == "ELIMINAR":
        # -D repite el filtro de la regla que se quiere borrar; no lleva -j.
        return " ".join(["iptables", "-D", fl.cadena, *filtro])
    if fl.accion == "LIMITAR":
        if not fl.tasa:
            raise ValueError("LIMITAR exige tasa (por ejemplo 10/minute)")
        _token(fl.tasa, "tasa")
        partes = ["iptables", "-A", fl.cadena, *filtro, "-m", "limit", "--limit", fl.tasa, "-j", "ACCEPT"]
        return " ".join(partes)
    salto = _SALTO.get(fl.accion)
    if salto is None:
        raise ValueError(f"acción sin traducción a iptables: {fl.accion!r}")
    return " ".join(["iptables", "-A", fl.cadena, *filtro, "-j", salto])


def _filtro(fl: FormaLogica) -> list[str]:
    """Las coincidencias, en el orden que el mini corpus ya fijó."""
    partes: list[str] = []
    if fl.origen is not None:
        partes += ["-s", _direccion(fl.origen, "origen")]
    if fl.destino is not None:
        partes += ["-d", _direccion(fl.destino, "destino")]
    if fl.protocolo != "any":
        partes += ["-p", fl.protocolo]
    if fl.puerto_origen is not None:
        partes += ["--sport", _puerto_iptables(fl.puerto_origen)]
    if fl.puerto_destino is not None:
        partes += ["--dport", _puerto_iptables(fl.puerto_destino)]
    if fl.interfaz is not None:
        partes += ["-i", _token(fl.interfaz, "interfaz")]
    return partes


def _linea_acl(fl: FormaLogica, numero: int) -> str:
    if fl.accion in _SIN_ACL:
        return f"! no soportado en ACL: {fl.accion}"
    verbo = _ACE.get(fl.accion)
    if verbo is None:
        raise ValueError(f"acción sin traducción a ACL: {fl.accion!r}")
    _exigir_puertos_con_transporte(fl)
    # En IOS, «ip» cubre cualquier protocolo. icmp se queda en icmp y no lleva puertos.
    proto = "ip" if fl.protocolo == "any" else fl.protocolo
    partes = ["access-list", str(numero), verbo, proto, _extremo_acl(fl.origen)]
    if fl.puerto_origen is not None:
        partes.append(_puerto_acl(fl.puerto_origen))
    partes.append(_extremo_acl(fl.destino))
    if fl.puerto_destino is not None:
        partes.append(_puerto_acl(fl.puerto_destino))
    return " ".join(partes)


def _exigir_puertos_con_transporte(fl: FormaLogica) -> None:
    hay_puerto = fl.puerto_destino is not None or fl.puerto_origen is not None
    if hay_puerto and fl.protocolo not in ("tcp", "udp"):
        raise ValueError(
            f"el protocolo {fl.protocolo} no admite puerto; hace falta tcp o udp"
        )


def _puerto_iptables(puerto: tuple[int, int]) -> str:
    if puerto[0] == puerto[1]:
        return str(puerto[0])
    return f"{puerto[0]}:{puerto[1]}"


def _puerto_acl(puerto: tuple[int, int]) -> str:
    if puerto[0] == puerto[1]:
        return f"eq {puerto[0]}"
    return f"range {puerto[0]} {puerto[1]}"


def _direccion(valor: str, campo: str) -> str:
    try:
        return validar_direccion(valor)
    except ValueError as error:
        raise ValueError(f"{campo} inválido en la forma lógica: {error}") from error


def _extremo_acl(direccion: str | None) -> str:
    """None → any; IP → «host X»; CIDR → «red wildcard» (también /32, que no se abrevia)."""
    if direccion is None:
        return "any"
    texto = validar_direccion(direccion)
    if "/" not in texto:
        return f"host {texto}"
    ip, prefijo = texto.split("/")
    return f"{ip} {_texto_wildcard(int(prefijo))}"


def _texto_wildcard(prefijo: int) -> str:
    """Máscara wildcard de Cisco: los bits de host en 1.

    Se construye la máscara de red (los `prefijo` bits altos en 1) y se niega
    dentro de 32 bits. Eso es lo mismo que restar la máscara de 255.255.255.255,
    octeto por octeto, porque máscara y wildcard no comparten ningún bit en 1.

    /8: máscara 255.0.0.0; 255.255.255.255 − 255.0.0.0 = 0.255.255.255.
    El wildcard depende solo del prefijo, no de la dirección de red.
    """
    if not 0 <= prefijo <= 32:
        raise ValueError(f"prefijo CIDR inválido: {prefijo}")
    unos_altos = (1 << prefijo) - 1
    mascara = unos_altos << (32 - prefijo)
    wildcard = _TODOS_LOS_BITS ^ mascara
    octetos = [(wildcard >> corrimiento) & 0xFF for corrimiento in (24, 16, 8, 0)]
    return ".".join(str(octeto) for octeto in octetos)


def _token(valor: str, campo: str) -> str:
    if not isinstance(valor, str) or not valor.strip() or any(c.isspace() for c in valor):
        raise ValueError(f"{campo} inválido para la regla: {valor!r}")
    return valor.strip()
