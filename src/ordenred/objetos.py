"""Tabla de servicios y redes con nombre. Dueño: rol 2.

Archivo: gramatica/objetos.json (formato de ejemplo en tests/fixtures/mini_objetos.json):
    {"servicios": {"ssh": ["tcp", 22], "dns": ["udp", 53], "ping": ["icmp", null]},
     "redes":     {"invitados": "192.168.50.0/24", "servidor web": "10.0.0.10"}}

La validación de IP y CIDR se hace a mano, octeto por octeto. No usa ipaddress:
así se puede explicar en la sustentación qué se acepta y qué se rechaza.
"""
from __future__ import annotations

import json
from pathlib import Path

_PROTOCOLOS_SERVICIO = ("tcp", "udp", "icmp")
_PUERTO_MAX = 65535


def validar_direccion(valor: str) -> str:
    """Devuelve la IP o el CIDR, ya recortado, si cumple el formato.

    Una IP son cuatro números decimales separados por punto, cada uno entre 0 y 255.
    Un CIDR es esa IP, una barra y un prefijo entre 0 y 32. Cualquier otra cosa
    lanza ValueError con el texto que falló.
    """
    if not isinstance(valor, str):
        raise ValueError(f"la dirección debe ser texto, no {type(valor).__name__}")
    texto = valor.strip()
    if not texto:
        raise ValueError("la dirección está vacía")
    if texto.count("/") > 1:
        raise ValueError(f"CIDR inválido (hay más de una barra): {valor!r}")
    if "/" in texto:
        ip, prefijo = texto.split("/")
        _validar_ip(ip, valor)
        if not prefijo.isdigit():
            raise ValueError(f"prefijo CIDR inválido en {valor!r}")
        numero = int(prefijo)
        if not 0 <= numero <= 32:
            raise ValueError(f"prefijo CIDR fuera de 0–32: {valor!r}")
        return texto
    _validar_ip(texto, valor)
    return texto


def _validar_ip(ip: str, original: str) -> None:
    octetos = ip.split(".")
    if len(octetos) != 4:
        raise ValueError(f"una IP tiene 4 octetos, no {len(octetos)}: {original!r}")
    for octeto in octetos:
        if not octeto.isdigit():
            raise ValueError(f"octeto no numérico en {original!r}")
        numero = int(octeto)
        if not 0 <= numero <= 255:
            raise ValueError(f"octeto fuera de 0–255 en {original!r}")


class TablaObjetos:
    """Servicios (nombre → protocolo y puerto) y redes con nombre (nombre → IP o CIDR).

    Sin argumentos la tabla queda vacía: servicio() y red() responden None.
    Eso permite construir el intérprete en pruebas antes de cargar el JSON.
    """

    def __init__(self, servicios: dict | None = None, redes: dict | None = None) -> None:
        self._servicios: dict[str, tuple[str, int | None]] = {}
        self._redes: dict[str, str] = {}
        for nombre, spec in (servicios or {}).items():
            clave = _normalizar_nombre(nombre)
            if clave in self._servicios:
                raise ValueError(f"servicio repetido: {clave!r}")
            self._servicios[clave] = _validar_servicio(clave, spec)
        for nombre, direccion in (redes or {}).items():
            clave = _normalizar_nombre(nombre)
            if clave in self._redes:
                raise ValueError(f"red repetida: {clave!r}")
            self._redes[clave] = _validar_red(clave, direccion)

    @classmethod
    def desde_archivo(cls, ruta: str) -> TablaObjetos:
        """Lee el JSON de servicios y redes. Lanza ValueError si el archivo o el contenido no sirven."""
        path = Path(ruta)
        try:
            texto = path.read_text(encoding="utf-8")
        except OSError as error:
            raise ValueError(f"no se pudo leer la tabla de objetos {ruta!r}: {error}") from error
        try:
            datos = json.loads(texto)
        except json.JSONDecodeError as error:
            raise ValueError(f"JSON inválido en {ruta!r}: {error}") from error
        if not isinstance(datos, dict):
            raise ValueError(
                f"la tabla de objetos debe ser un objeto JSON, no {type(datos).__name__}"
            )
        desconocidas = set(datos) - {"servicios", "redes"}
        if desconocidas:
            raise ValueError(
                f"claves desconocidas en la tabla de objetos: {sorted(desconocidas)}"
            )
        if "servicios" not in datos or "redes" not in datos:
            raise ValueError("la tabla de objetos necesita las claves 'servicios' y 'redes'")
        if not isinstance(datos["servicios"], dict) or not isinstance(datos["redes"], dict):
            raise ValueError("'servicios' y 'redes' deben ser objetos JSON")
        return cls(datos["servicios"], datos["redes"])

    def servicio(self, nombre: str) -> tuple[str, int | None] | None:
        """("tcp", 22) para "ssh"; ("icmp", None) para "ping"; None si no existe."""
        if not isinstance(nombre, str):
            return None
        return self._servicios.get(_clave(nombre))

    def red(self, nombre: str) -> str | None:
        """IP o CIDR de una red con nombre ("invitados" → "192.168.50.0/24"); None si no existe."""
        if not isinstance(nombre, str):
            return None
        return self._redes.get(_clave(nombre))


def _clave(nombre: str) -> str:
    return nombre.strip().lower()


def _normalizar_nombre(nombre: object) -> str:
    if not isinstance(nombre, str) or not nombre.strip():
        raise ValueError(f"nombre de objeto inválido: {nombre!r}")
    return _clave(nombre)


def _validar_servicio(nombre: str, spec: object) -> tuple[str, int | None]:
    if not isinstance(spec, (list, tuple)) or len(spec) != 2:
        raise ValueError(f"el servicio {nombre!r} debe ser [protocolo, puerto], no {spec!r}")
    protocolo, puerto = spec
    if protocolo not in _PROTOCOLOS_SERVICIO:
        raise ValueError(
            f"protocolo inválido en el servicio {nombre!r}: {protocolo!r}; "
            f"válidos: {_PROTOCOLOS_SERVICIO}"
        )
    if puerto is None:
        return (protocolo, None)
    # bool es subclase de int: True no es un puerto.
    if isinstance(puerto, bool) or not isinstance(puerto, int):
        raise ValueError(f"puerto inválido en el servicio {nombre!r}: {puerto!r}")
    if not 0 <= puerto <= _PUERTO_MAX:
        raise ValueError(f"puerto fuera de 0–{_PUERTO_MAX} en el servicio {nombre!r}: {puerto}")
    if protocolo == "icmp":
        raise ValueError(f"el servicio {nombre!r} es icmp y no puede tener puerto {puerto}")
    return (protocolo, puerto)


def _validar_red(nombre: str, direccion: object) -> str:
    if not isinstance(direccion, str):
        raise ValueError(f"la red {nombre!r} debe ser una IP o un CIDR, no {direccion!r}")
    try:
        return validar_direccion(direccion)
    except ValueError as error:
        raise ValueError(f"la red {nombre!r} tiene una dirección inválida: {error}") from error
