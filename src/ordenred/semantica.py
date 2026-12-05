"""M7 · Forma lógica e intérprete semántico (contrato C4 y C6). Dueño: rol 2.

AIMA 4.ª ed., cap. 24, §24.4 (gramáticas aumentadas), §24.4.1
(interpretación semántica composicional) y §24.4.2 (gramáticas semánticas:
la categoría ya dice qué hacer con la palabra).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

from .arbol import Arbol
from .objetos import TablaObjetos, validar_direccion

ACCIONES = ("PERMITIR", "BLOQUEAR", "RECHAZAR", "LIMITAR", "REDIRIGIR", "ELIMINAR", "LISTAR")
PROTOCOLOS = ("tcp", "udp", "icmp", "any")
CADENAS = ("INPUT", "OUTPUT", "FORWARD")

# Varias palabras comparten la categoría VACC. El diccionario es la función léxica de esa categoría.
VERBOS_ACCION = {
    "permite": "PERMITIR", "permitir": "PERMITIR", "acepta": "PERMITIR", "aceptar": "PERMITIR",
    "habilita": "PERMITIR", "habilitar": "PERMITIR", "abre": "PERMITIR", "abrir": "PERMITIR",
    "deja": "PERMITIR", "dejar": "PERMITIR",
    "bloquea": "BLOQUEAR", "bloquear": "BLOQUEAR", "deniega": "BLOQUEAR", "denegar": "BLOQUEAR",
    "niega": "BLOQUEAR", "negar": "BLOQUEAR", "descarta": "BLOQUEAR", "descartar": "BLOQUEAR",
    "impide": "BLOQUEAR", "impedir": "BLOQUEAR", "cierra": "BLOQUEAR", "cerrar": "BLOQUEAR",
    "prohibe": "BLOQUEAR", "prohibir": "BLOQUEAR", "corta": "BLOQUEAR", "cortar": "BLOQUEAR",
    "rechaza": "RECHAZAR", "rechazar": "RECHAZAR",
    "limita": "LIMITAR", "limitar": "LIMITAR", "restringe": "LIMITAR", "restringir": "LIMITAR",
    "redirige": "REDIRIGIR", "redirigir": "REDIRIGIR", "reenvia": "REDIRIGIR", "reenviar": "REDIRIGIR",
    "desvia": "REDIRIGIR", "desviar": "REDIRIGIR",
    "elimina": "ELIMINAR", "eliminar": "ELIMINAR", "borra": "ELIMINAR", "borrar": "ELIMINAR",
    "quita": "ELIMINAR", "quitar": "ELIMINAR",
    "lista": "LISTAR", "listar": "LISTAR", "muestra": "LISTAR", "mostrar": "LISTAR",
    "consulta": "LISTAR", "consultar": "LISTAR",
}

_CADENA_LEXICA = {
    "input": "INPUT", "entrada": "INPUT",
    "output": "OUTPUT", "salida": "OUTPUT",
    "forward": "FORWARD", "reenvio": "FORWARD",
}

_ADJETIVO_CADENA = {
    "entrante": "INPUT", "entrantes": "INPUT",
    "saliente": "OUTPUT", "salientes": "OUTPUT",
}

# iptables escribe la unidad en inglés: 10/minute, no «10/minuto».
_UNIDAD_TASA = {
    "segundo": "second", "minuto": "minute", "hora": "hour", "dia": "day",
}

_NOMBRE_ACCION = {
    "PERMITIR": "Permitir", "BLOQUEAR": "Bloquear", "RECHAZAR": "Rechazar",
    "LIMITAR": "Limitar", "REDIRIGIR": "Redirigir", "ELIMINAR": "Eliminar", "LISTAR": "Listar",
}

# Rasgos que se unifican. Si los dos hijos traen el mismo rasgo con valores distintos, hay contradicción.
_RASGOS = (
    "accion", "protocolo", "origen", "destino", "puerto_destino", "puerto_origen",
    "cadena", "interfaz", "tasa", "redirigir_a", "direccion", "puerto",
    "nombre", "anfitrion", "numero", "unidad",
)

_MENSAJE_RASGO = {
    "accion": "contradicción de acción",
    "protocolo": "contradicción de protocolo",
    "origen": "contradicción de origen",
    "destino": "contradicción de destino",
    "puerto_destino": "contradicción de puerto de destino",
    "puerto_origen": "contradicción de puerto de origen",
    "cadena": "contradicción de cadena",
    "interfaz": "contradicción de interfaz",
    "tasa": "contradicción de tasa",
    "redirigir_a": "contradicción de destino de redirección",
    "direccion": "contradicción de dirección",
    "puerto": "contradicción de puerto",
    "nombre": "contradicción de nombre",
    "anfitrion": "contradicción de anfitrión",
    "numero": "contradicción de número",
    "unidad": "contradicción de unidad de tiempo",
}


@dataclass
class FormaLogica:
    accion: str
    protocolo: str = "any"
    origen: str | None = None  # IP o CIDR ya resuelto
    destino: str | None = None
    puerto_destino: tuple[int, int] | None = None  # (22, 22) o (1000, 2000)
    puerto_origen: tuple[int, int] | None = None
    cadena: str = "INPUT"
    interfaz: str | None = None
    tasa: str | None = None  # "10/second" (LIMITAR)
    redirigir_a: str | None = None  # "192.168.1.10:8080" (REDIRIGIR)

    def __post_init__(self) -> None:
        if self.accion not in ACCIONES:
            raise ValueError(f"acción inválida: {self.accion!r}; válidas: {ACCIONES}")
        if self.protocolo not in PROTOCOLOS:
            raise ValueError(f"protocolo inválido: {self.protocolo!r}; válidos: {PROTOCOLOS}")
        if self.cadena not in CADENAS:
            raise ValueError(f"cadena inválida: {self.cadena!r}; válidas: {CADENAS}")
        for nombre in ("puerto_destino", "puerto_origen"):
            p = getattr(self, nombre)
            if p is not None:
                p = tuple(p)
                if len(p) != 2 or not (0 <= p[0] <= p[1] <= 65535):
                    raise ValueError(f"{nombre} inválido: {p!r}")
                setattr(self, nombre, p)

    def a_logica(self) -> str:
        """Forma lógica legible (AIMA 4.ª ed., cap. 24, §24.4).

        Ejemplo: "Bloquear(x) ∧ Origen(x, 10.0.0.0/8) ∧ Puerto(x, 22) ∧ Proto(x, tcp)".
        Solo entran los predicados que dicen algo: se omiten los None y los valores
        por omisión de C4 (protocolo any, cadena INPUT). Un rango se escribe 1000-2000;
        iptables luego lo pasa a 1000:2000 y la ACL a «range 1000 2000».
        """
        partes = [f"{_NOMBRE_ACCION[self.accion]}(x)"]
        if self.origen is not None:
            partes.append(f"Origen(x, {self.origen})")
        if self.destino is not None:
            partes.append(f"Destino(x, {self.destino})")
        if self.puerto_destino is not None:
            partes.append(f"Puerto(x, {_intervalo(self.puerto_destino)})")
        if self.puerto_origen is not None:
            partes.append(f"PuertoOrigen(x, {_intervalo(self.puerto_origen)})")
        if self.protocolo != "any":
            partes.append(f"Proto(x, {self.protocolo})")
        if self.cadena != "INPUT":
            partes.append(f"Cadena(x, {self.cadena})")
        if self.interfaz is not None:
            partes.append(f"Interfaz(x, {self.interfaz})")
        if self.tasa is not None:
            partes.append(f"Tasa(x, {self.tasa})")
        if self.redirigir_a is not None:
            partes.append(f"RedirigirA(x, {self.redirigir_a})")
        return " ∧ ".join(partes)

    def a_dict(self) -> dict:
        """Diccionario apto para JSON (C5). Omite los campos que valen None."""
        d = asdict(self)
        for nombre in ("puerto_destino", "puerto_origen"):
            if d[nombre] is not None:
                d[nombre] = list(d[nombre])
        return {k: v for k, v in d.items() if v is not None}

    @classmethod
    def desde_dict(cls, d: dict) -> FormaLogica:
        validos = {f.name for f in fields(cls)}
        sobrantes = set(d) - validos
        if sobrantes:
            raise ValueError(f"campos desconocidos en la forma lógica: {sorted(sobrantes)}")
        return cls(**d)


@dataclass
class _Sem:
    """Significado de un constituyente, todavía a medias.

    `direccion` y `puerto` todavía no tienen papel: «10.0.0.0/8» puede acabar
    siendo origen o destino según la preposición que lo envuelva. `rol` solo
    vive en la preposición. `huella` guarda la palabra del servicio para que
    el mensaje de contradicción pueda decir «ping» y no solo «icmp».
    """

    accion: str | None = None
    protocolo: str | None = None
    origen: str | None = None
    destino: str | None = None
    puerto_destino: tuple[int, int] | None = None
    puerto_origen: tuple[int, int] | None = None
    cadena: str | None = None
    interfaz: str | None = None
    tasa: str | None = None
    redirigir_a: str | None = None
    direccion: str | None = None
    puerto: tuple[int, int] | None = None
    nombre: str | None = None
    anfitrion: str | None = None
    numero: int | None = None
    unidad: str | None = None
    rol: str | None = None
    huella: str | None = None


class Interprete:
    def __init__(self, objetos: TablaObjetos) -> None:
        self.objetos = objetos

    def interpretar(self, arbol: Arbol) -> list[FormaLogica]:
        """Compone el significado del árbol de abajo hacia arriba.

        AIMA 4.ª ed., cap. 24, §24.4 (cada regla de la gramática aumentada lleva
        una función semántica), §24.4.1 (el significado del padre es función del
        significado de los hijos) y §24.4.2 (la categoría preterminal ya dice
        cómo leer la palabra: SERV se busca en la tabla, DIR es una dirección).

        Una coordinación («http y ssh») no mezcla los dos servicios en un solo
        objeto: suma alternativas. Por eso el resultado es una lista, y un
        complemento posterior («desde 10.0.0.0/8») se reparte entre todas.

        Valores por omisión, aplicados al cerrar cada alternativa:
        sin protocolo y sin puerto → any; con puerto y sin protocolo → tcp
        (así está anotado el mini corpus, e iptables exige -p tcp|udp para
        --dport); sin cadena → INPUT; una dirección sin preposición, en el
        complemento directo, es el destino. REDIRIGIR mueve ese destino al
        blanco del DNAT. LIMITAR sin tasa, REDIRIGIR sin blanco, un objeto que
        no está en la tabla o dos rasgos distintos son ValueError.

        Regla → cómo se compone
        -----------------------
        S → SV                         el SV, tal cual
        S → VMOD SV                    el modal (quiero, puedes…) no aporta
        SV → VACC SN                   la acción se aplica a cada alternativa del SN
        SV → SV SP                     el complemento se une a cada alternativa
        SV → VACC                      solo la acción
        SN → DET NUC                   el artículo no aporta
        SN → SERV | DIR | PROTO | IFAZ | ANY
                                       el hijo, tal cual (ANY no restringe)
        SN → NPUERTO NUMERO            el número, como puerto todavía sin papel
        SN → NPUERTO RANGO             el rango, todavía sin papel
        SN → NHOST DIR | NRED DIR      la dirección escrita
        SN → NTRAF PROTO               el protocolo
        SN → CUANT SN | CUALQ NUC      el cuantificador no restringe
        SN → SN SP                     igual que SV → SV SP
        SN → SN SNC                    coordinación: se suman alternativas, no se cruzan
        NUC → NTRAF | NHOST | NLUGAR | NREGLA | SERV
                                       unario: el hijo; el nombre común solo no aporta
        NUC → NPUERTO NUMERO | NPUERTO RANGO
                                       el puerto, todavía sin papel
        NUC → NPUERTO SERV | NTRAF SERV | NTRAF PROTO | NPROTO PROTO
                                       el servicio o el protocolo
        NUC → NUC ADJ                  entrante → INPUT, saliente → OUTPUT
        NUC → NHOST NOMBRE             «servidor» + nombre en la tabla; si no existe
                                       el compuesto, se usa solo el nombre
        NUC → NRED NOMC                la red que NOMC ya resolvió
        NUC → NIFAZ IFAZ               la interfaz
        NUC → NCADENA CADENA           la cadena
        NUC → NREGLA NUMERO            el número de regla no tiene campo en C4: se ignora
        NOMC → PREP NOMBRE             busca el nombre en la tabla de redes
        SNC → CONJ SN                  «y» no aporta; quedan las alternativas del SN
        SP → PORIG SN                  dirección → origen; puerto suelto → puerto de origen
        SP → PDEST SN                  dirección → destino; puerto suelto → puerto de destino
        SP → PPUERTO SN                el puerto pasa a ser puerto de destino
        SP → PREP SN                   «de» como origen (la pertenencia interna va en NOMC)
        SP → PEN SN                    interfaz, o cadena si el SN nombra una
        SP → PDEST LIM                 la tasa; aquí «a» no es un destino de red
        LIM → CANT TASA                «N/unidad», con la unidad ya en inglés
        CANT → NUMERO NTRAF            el número
        TASA → PPUERTO NTIEMPO         la unidad; este «por» significa «cada», no un puerto
        cualquier otra regla binaria   unificación de rasgos; si chocan, ValueError

        Léxico: VACC → acción; SERV → (protocolo, puerto) en la tabla, y ese
        puerto ya es de destino; DIR → la IP o el CIDR escrito; PROTO → tcp,
        udp o icmp; NUMERO → el entero; RANGO → el intervalo; IFAZ → la interfaz;
        NOMBRE → nombre aún sin buscar; CADENA y ADJ → la cadena; NTIEMPO → la
        unidad; PORIG, PDEST, PPUERTO, PREP y PEN → el papel del complemento.
        DET, NTRAF, NPUERTO, NPROTO, NHOST (solo), NRED, NLUGAR, NIFAZ, NREGLA,
        NCADENA, VMOD, ANY, CUALQ, CUANT y CONJ no aportan un rasgo.
        """
        if not isinstance(arbol, Arbol):
            raise TypeError(f"se esperaba un Arbol, no {type(arbol).__name__}")
        fragmentos = self._denotar(arbol)
        if not fragmentos:
            raise ValueError("el árbol no produjo ninguna forma lógica")
        return [self._cerrar(fragmento) for fragmento in fragmentos]

    def _denotar(self, nodo: Arbol) -> list[_Sem]:
        """Significado de un nodo: la hoja, o la función semántica de la regla (AIMA §24.4.1)."""
        if nodo.es_preterminal:
            if nodo.token is None:
                raise ValueError(f"el preterminal {nodo.etiqueta} no tiene token")
            return [self._hoja(nodo)]
        if not nodo.hijos:
            raise ValueError(f"el nodo {nodo.etiqueta} no tiene hijos ni token")
        significados = [self._denotar(hijo) for hijo in nodo.hijos]
        if len(nodo.hijos) == 1:
            return significados[0]
        return self._componer(nodo.etiqueta, nodo.hijos, significados)

    def _componer(
        self,
        padre: str,
        hijos: list[Arbol],
        significados: list[list[_Sem]],
    ) -> list[_Sem]:
        etiquetas = tuple(hijo.etiqueta for hijo in hijos)
        if etiquetas == ("SN", "SNC"):
            # «http y ssh»: dos órdenes, no una orden con dos puertos a la vez.
            return significados[0] + significados[1]
        return [self._fundir(padre, etiquetas, combo) for combo in _producto(significados)]

    def _fundir(self, padre: str, etiquetas: tuple[str, ...], partes: tuple[_Sem, ...]) -> _Sem:
        a, b = partes
        if padre == "NOMC" and etiquetas == ("PREP", "NOMBRE"):
            return self._resolver_nombre(b)
        if padre == "NUC" and etiquetas == ("NHOST", "NOMBRE"):
            return self._resolver_compuesto(a, b)
        if padre in ("NUC", "SN") and etiquetas == ("NPUERTO", "NUMERO"):
            return _puerto_de_numero(b)
        if padre in ("NUC", "SN") and etiquetas == ("NPUERTO", "RANGO"):
            if b.puerto is None:
                raise ValueError("el rango de puertos está vacío")
            return _Sem(puerto=b.puerto)
        if padre == "CANT":
            numero = a.numero if a.numero is not None else b.numero
            if numero is None:
                raise ValueError("falta el número de la tasa")
            return _Sem(numero=numero)
        if padre == "TASA":
            # «por minuto»: PPUERTO aquí no pide un puerto; pide la unidad de tiempo.
            unidad = b.unidad if b.unidad is not None else a.unidad
            if unidad is None:
                raise ValueError("falta la unidad de tiempo («segundo», «minuto», «hora» o «dia»)")
            return _Sem(unidad=unidad)
        if padre == "LIM":
            numero = a.numero if a.numero is not None else b.numero
            unidad = b.unidad if b.unidad is not None else a.unidad
            if numero is None or unidad is None:
                raise ValueError("límite de tasa incompleto: se espera «N conexiones por minuto»")
            if numero <= 0:
                raise ValueError(f"la tasa debe ser un entero positivo, no {numero}")
            return _Sem(tasa=f"{numero}/{unidad}")
        if padre == "SP" and etiquetas == ("PDEST", "LIM"):
            if b.tasa is None:
                raise ValueError("el límite de tasa está vacío")
            return _Sem(tasa=b.tasa)
        if padre == "SP" and etiquetas[0] in ("PORIG", "PDEST", "PPUERTO", "PREP", "PEN"):
            return self._aplicar_rol(a, b)
        return _unir(a, b)

    def _hoja(self, nodo: Arbol) -> _Sem:
        """La categoría dice cómo leer la palabra; la palabra aporta el valor (AIMA §24.4.2)."""
        forma = nodo.token.forma if nodo.token is not None else ""
        etiqueta = nodo.etiqueta
        if etiqueta == "VACC":
            accion = VERBOS_ACCION.get(forma)
            if accion is None:
                raise ValueError(f"verbo de acción desconocido: {forma!r}")
            return _Sem(accion=accion)
        if etiqueta == "SERV":
            spec = self.objetos.servicio(forma)
            if spec is None:
                raise ValueError(f"servicio desconocido: {forma!r}")
            protocolo, puerto = spec
            destino = None if puerto is None else (puerto, puerto)
            return _Sem(protocolo=protocolo, puerto_destino=destino, huella=forma)
        if etiqueta == "DIR":
            try:
                direccion = validar_direccion(forma)
            except ValueError as error:
                raise ValueError(f"dirección inválida en el árbol: {error}") from error
            return _Sem(direccion=direccion)
        if etiqueta == "PROTO":
            if forma not in ("tcp", "udp", "icmp"):
                raise ValueError(f"protocolo desconocido: {forma!r}")
            return _Sem(protocolo=forma)
        if etiqueta == "NUMERO":
            if not forma.isdigit():
                raise ValueError(f"número inválido: {forma!r}")
            return _Sem(numero=int(forma))
        if etiqueta == "RANGO":
            return _Sem(puerto=_parse_rango(forma))
        if etiqueta == "IFAZ":
            if not forma:
                raise ValueError("la interfaz está vacía")
            return _Sem(interfaz=forma)
        if etiqueta == "NOMBRE":
            if not forma:
                raise ValueError("el nombre de red está vacío")
            return _Sem(nombre=forma)
        if etiqueta == "CADENA":
            cadena = _CADENA_LEXICA.get(forma)
            if cadena is None:
                raise ValueError(f"cadena desconocida: {forma!r}")
            return _Sem(cadena=cadena)
        if etiqueta == "ADJ":
            cadena = _ADJETIVO_CADENA.get(forma)
            if cadena is None:
                raise ValueError(f"adjetivo de dirección desconocido: {forma!r}")
            return _Sem(cadena=cadena)
        if etiqueta == "NTIEMPO":
            unidad = _UNIDAD_TASA.get(forma)
            if unidad is None:
                raise ValueError(f"unidad de tiempo desconocida: {forma!r}")
            return _Sem(unidad=unidad)
        if etiqueta == "NHOST":
            return _Sem(anfitrion=forma)
        if etiqueta == "PORIG":
            return _Sem(rol="origen")
        if etiqueta == "PDEST":
            return _Sem(rol="destino")
        if etiqueta == "PPUERTO":
            return _Sem(rol="puerto")
        if etiqueta == "PREP":
            return _Sem(rol="prep")
        if etiqueta == "PEN":
            return _Sem(rol="en")
        # Artículo, nombres comunes, cuantificadores y la conjunción no rellenan ningún rasgo.
        return _Sem()

    def _aplicar_rol(self, marca: _Sem, contenido: _Sem) -> _Sem:
        """La preposición decide en qué casilla cae la dirección o el puerto del complemento."""
        c = self._materializar_nombre(contenido)
        puesto = _Sem()
        rol = marca.rol
        if rol in ("origen", "prep"):
            if c.direccion is not None:
                puesto.origen = c.direccion
                c = replace(c, direccion=None)
            if c.puerto is not None:
                puesto.puerto_origen = c.puerto
                c = replace(c, puerto=None)
            if puesto.origen is None and puesto.puerto_origen is None:
                raise ValueError("«desde» o «de» exige una dirección de origen o un puerto de origen")
        elif rol == "destino":
            if c.direccion is not None:
                puesto.destino = c.direccion
                c = replace(c, direccion=None)
            if c.puerto is not None:
                puesto.puerto_destino = c.puerto
                c = replace(c, puerto=None)
            if puesto.destino is None and puesto.puerto_destino is None:
                raise ValueError("«hacia», «a» o «para» exige un destino o un puerto")
        elif rol == "puerto":
            if c.puerto is not None:
                puesto.puerto_destino = c.puerto
                c = replace(c, puerto=None)
            elif c.puerto_destino is not None:
                # «por el puerto ssh»: el servicio ya traía el puerto de destino.
                puesto.puerto_destino = c.puerto_destino
                c = replace(c, puerto_destino=None)
            else:
                raise ValueError("«por» exige un puerto")
        elif rol == "en":
            if c.interfaz is not None:
                puesto.interfaz = c.interfaz
                c = replace(c, interfaz=None)
            if c.cadena is not None:
                puesto.cadena = c.cadena
                c = replace(c, cadena=None)
            if puesto.interfaz is None and puesto.cadena is None:
                raise ValueError("«en» exige una interfaz o una cadena")
        else:
            raise ValueError(f"preposición sin papel semántico: {rol!r}")
        return _unir(puesto, c)

    def _resolver_nombre(self, nombre: _Sem) -> _Sem:
        if not nombre.nombre:
            raise ValueError("falta el nombre de la red")
        return _Sem(direccion=self._exigir_red(nombre.nombre))

    def _resolver_compuesto(self, anfitrion: _Sem, nombre: _Sem) -> _Sem:
        if not anfitrion.anfitrion or not nombre.nombre:
            raise ValueError("falta el anfitrión o el nombre para resolver la red")
        return _Sem(direccion=self._direccion_compuesta(anfitrion.anfitrion, nombre.nombre))

    def _materializar_nombre(self, fragmento: _Sem) -> _Sem:
        if fragmento.nombre is None:
            return replace(fragmento)
        if fragmento.anfitrion is not None:
            direccion = self._direccion_compuesta(fragmento.anfitrion, fragmento.nombre)
        else:
            direccion = self._exigir_red(fragmento.nombre)
        if fragmento.direccion is not None and fragmento.direccion != direccion:
            raise ValueError(f"contradicción de dirección: {fragmento.direccion} y {direccion}")
        return replace(fragmento, direccion=direccion, nombre=None, anfitrion=None)

    def _direccion_compuesta(self, anfitrion: str, nombre: str) -> str:
        compuesto = f"{anfitrion} {nombre}"
        direccion = self.objetos.red(compuesto)
        if direccion is None:
            direccion = self.objetos.red(nombre)
        if direccion is None:
            raise ValueError(f"red desconocida: {compuesto!r}")
        return direccion

    def _exigir_red(self, nombre: str) -> str:
        direccion = self.objetos.red(nombre)
        if direccion is None:
            raise ValueError(f"red desconocida: {nombre!r}")
        return direccion

    def _cerrar(self, fragmento: _Sem) -> FormaLogica:
        """Pasa el fragmento al contrato C4 y aplica los valores por omisión."""
        s = self._materializar_nombre(fragmento)
        if s.puerto is not None:
            if s.puerto_destino is not None and s.puerto_destino != s.puerto:
                raise ValueError(f"contradicción de puerto de destino: {s.puerto_destino} y {s.puerto}")
            s = replace(s, puerto_destino=s.puerto_destino or s.puerto, puerto=None)
        if s.direccion is not None:
            if s.destino is not None and s.destino != s.direccion:
                raise ValueError(f"contradicción de destino: {s.destino} y {s.direccion}")
            # Sin preposición, el complemento directo nombra a quién se le aplica la orden.
            s = replace(s, destino=s.destino or s.direccion, direccion=None)
        if s.accion is None:
            raise ValueError("la orden no tiene verbo de acción")
        if s.tasa is not None and s.accion != "LIMITAR":
            raise ValueError(f"contradicción: hay una tasa pero la acción es {s.accion}, no LIMITAR")
        if s.accion == "LIMITAR" and s.tasa is None:
            raise ValueError("limitar exige una tasa («a 10 conexiones por minuto»)")
        if s.accion == "REDIRIGIR":
            # «hacia 10.0.0.5» es el blanco del DNAT, no la dirección que la regla compara.
            if s.redirigir_a is None and s.destino is not None:
                s = replace(s, redirigir_a=s.destino, destino=None)
            if s.redirigir_a is None:
                raise ValueError("redirigir exige un destino («hacia 10.0.0.5»)")
        elif s.redirigir_a is not None:
            raise ValueError(
                f"contradicción: hay un destino de redirección pero la acción es {s.accion}"
            )
        if s.protocolo == "icmp" and (s.puerto_destino is not None or s.puerto_origen is not None):
            quien = f" ({s.huella})" if s.huella else ""
            raise ValueError(f"contradicción: icmp{quien} no admite puerto")
        protocolo = s.protocolo or "any"
        if protocolo == "any" and (s.puerto_destino is not None or s.puerto_origen is not None):
            protocolo = "tcp"
        return FormaLogica(
            accion=s.accion,
            protocolo=protocolo,
            origen=s.origen,
            destino=s.destino,
            puerto_destino=s.puerto_destino,
            puerto_origen=s.puerto_origen,
            cadena=s.cadena or "INPUT",
            interfaz=s.interfaz,
            tasa=s.tasa,
            redirigir_a=s.redirigir_a,
        )


def _unir(a: _Sem, b: _Sem) -> _Sem:
    """Unifica dos fragmentos. El mismo rasgo con dos valores distintos es una contradicción."""
    r = _Sem(huella=a.huella or b.huella)
    for campo in _RASGOS:
        va = getattr(a, campo)
        vb = getattr(b, campo)
        if va is None:
            setattr(r, campo, vb)
        elif vb is None or va == vb:
            setattr(r, campo, va)
        elif campo == "protocolo":
            izq = f"{a.huella} ({va})" if a.huella else va
            der = f"{b.huella} ({vb})" if b.huella else vb
            raise ValueError(f"contradicción de protocolo: {izq} y {der}")
        else:
            raise ValueError(f"{_MENSAJE_RASGO[campo]}: {va} y {vb}")
    if r.protocolo == "icmp" and (r.puerto or r.puerto_destino or r.puerto_origen):
        quien = f" ({r.huella})" if r.huella else ""
        raise ValueError(f"contradicción: icmp{quien} no admite puerto")
    return r


def _puerto_de_numero(fragmento: _Sem) -> _Sem:
    numero = fragmento.numero
    if numero is None or not 0 <= numero <= 65535:
        raise ValueError(f"puerto inválido: {numero!r}")
    return _Sem(puerto=(numero, numero))


def _parse_rango(forma: str) -> tuple[int, int]:
    separador = ":" if ":" in forma else "-"
    if separador not in forma:
        raise ValueError(f"rango de puertos inválido: {forma!r}")
    izquierda, derecha = forma.split(separador, 1)
    if not izquierda.isdigit() or not derecha.isdigit():
        raise ValueError(f"rango de puertos inválido: {forma!r}")
    inicio, fin = int(izquierda), int(derecha)
    if not 0 <= inicio <= fin <= 65535:
        raise ValueError(f"rango de puertos fuera de 0–65535: {forma!r}")
    return (inicio, fin)


def _producto(listas: list[list[_Sem]]) -> list[tuple[_Sem, ...]]:
    combinaciones: list[tuple[_Sem, ...]] = [()]
    for lista in listas:
        combinaciones = [previo + (elemento,) for previo in combinaciones for elemento in lista]
    return combinaciones


def _intervalo(puerto: tuple[int, int]) -> str:
    if puerto[0] == puerto[1]:
        return str(puerto[0])
    return f"{puerto[0]}-{puerto[1]}"
