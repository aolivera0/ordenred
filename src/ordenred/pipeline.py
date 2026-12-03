"""Pipeline completo (contrato C7). Dueño: rol 6.

La CLI, la GUI y los experimentos SOLO usan `Pipeline` y `Resultado`.

Orden de las etapas en `traducir` (cada una llena campos de Resultado):
  1. tokenizar (M1)                      → tokens
  2. Corrector.corregir (M2)             → tokens, correcciones        (si config["usar_corrector"])
  3. Clasificador.predecir (M3)          → intencion, prob_intencion
  4. HMM.etiquetas_unk sobre los <UNK>   → etiquetas_unk               (si config["usar_hmm"])
  5. ParserCYK.analizar (M5, PCFG de M6) → arboles (k mejores)
  6. Interprete.interpretar (M7)         → formas_logicas (del mejor árbol)
  7. a_iptables / a_acl_cisco (M8)       → iptables, acl
  + advertencias (orden ambigua, sin análisis, intención y árbol no coinciden…)
  + tiempos_ms por etapa (para E5)

Integración con módulos que aún no existen
------------------------------------------
Cada componente se construye de forma **perezosa**, la primera vez que una etapa lo necesita
(`_componente`). Así el pipeline funciona apenas cada rol mezcla su código, sin tocar este archivo.

- `config["estricto"] = True` (por omisión): cualquier error de una etapa se propaga. Es lo que necesita
  el runner de experimentos: un `NotImplementedError` de un *stub* se informa como escenario «pendiente»
  y no como un resultado malo.
- `config["estricto"] = False` (lo usan la CLI y la GUI): una etapa que falla (un *stub* con
  `NotImplementedError`, un modelo sin entrenar, un archivo que falta) se salta, se anota en
  `Resultado.advertencias` con el rol dueño y el resto del pipeline sigue con lo que haya.
- `componentes`: permite inyectar cualquier pieza (pruebas, experimentos o dobles de prueba). Claves:
  "tokenizar", "corrector", "clasificador", "hmm", "pcfg", "parser", "interprete", "a_iptables",
  "a_acl_cisco". Lo que no se inyecta se carga con la configuración.

`tiempos_ms` mide solo el trabajo de cada etapa, no la carga perezosa de los modelos.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

from .arbol import Arbol
from .semantica import FormaLogica
from .tokenizador import Token

RAIZ = Path(__file__).resolve().parent.parent.parent  # carpeta del proyecto (la que tiene src/)

CONFIG_POR_OMISION: dict = {
    "ruta_gramatica": "src/ordenred/gramatica/reglas.pcfg",
    "ruta_objetos": "src/ordenred/gramatica/objetos.json",
    "dir_modelos": "modelos",
    "ruta_train": "datos/train.jsonl",  # para construir el corrector (los n-gramas no se guardan, C6)
    "ruta_dev": "datos/dev.jsonl",  # para ajustar los λ de la interpolación
    "usar_corrector": True,
    "suavizado": "interpolacion",  # "laplace" | "backoff" | "interpolacion"
    "orden_ngramas": 3,  # n de los modelos de palabras y de caracteres del corrector
    "clasificador": "nb",  # "nb" | "rl"
    "usar_hmm": True,
    "usar_pcfg_aprendida": True,  # modelos/pcfg.pcfg (M6) si existe; si no, la gramática inicial
    "k": 3,
    "numero_acl": 101,
    "estricto": True,  # True: los errores se propagan; False: se anotan en advertencias (CLI, GUI)
}

ETAPAS = ("tokenizar", "corregir", "clasificar", "etiquetar", "analizar", "interpretar", "generar")

# Etapa → (componente que necesita, rol dueño). Sirve para los mensajes de advertencia.
DUENOS = {
    "tokenizar": "rol 5",
    "corrector": "rol 3",
    "clasificador": "rol 4",
    "hmm": "rol 4",
    "pcfg": "rol 1",
    "parser": "rol 1",
    "interprete": "rol 2",
    "a_iptables": "rol 2",
    "a_acl_cisco": "rol 2",
}

ARCHIVOS_MODELOS = {"nb": "nb.json", "rl": "rl.json", "hmm": "hmm.json", "pcfg": "pcfg.pcfg"}


@dataclass
class Resultado:
    texto: str
    tokens: list[Token] = field(default_factory=list)
    correcciones: list[tuple[str, str, float]] = field(default_factory=list)
    intencion: str | None = None
    prob_intencion: dict[str, float] = field(default_factory=dict)
    etiquetas_unk: dict[int, str] = field(default_factory=dict)  # posición → etiqueta del HMM
    arboles: list[Arbol] = field(default_factory=list)  # k mejores
    formas_logicas: list[FormaLogica] = field(default_factory=list)  # del mejor árbol
    iptables: list[str] = field(default_factory=list)
    acl: list[str] = field(default_factory=list)
    advertencias: list[str] = field(default_factory=list)
    tiempos_ms: dict[str, float] = field(default_factory=dict)


class EtapaFallida(Exception):
    """Uso interno: una etapa falló en modo no estricto (ya quedó anotada en advertencias)."""


def resolver_ruta(ruta: str | Path) -> Path:
    """Las rutas relativas de la configuración son relativas a la raíz del proyecto, no al cwd."""
    p = Path(ruta)
    return p if p.is_absolute() else RAIZ / p


def describir_error(e: BaseException) -> str:
    """Texto corto de un error para las advertencias."""
    if isinstance(e, NotImplementedError):
        return f"aún no implementado ({e})" if str(e) else "aún no implementado"
    if isinstance(e, FileNotFoundError):
        return f"falta un archivo: {e}"
    return f"{type(e).__name__}: {e}"


class Pipeline:
    def __init__(self, config: dict | None = None, componentes: dict | None = None) -> None:
        desconocidas = set(config or {}) - set(CONFIG_POR_OMISION)
        if desconocidas:
            raise ValueError(f"opciones de configuración desconocidas: {sorted(desconocidas)}")
        self.config = {**CONFIG_POR_OMISION, **(config or {})}
        self._validar_config()
        claves_validas = set(DUENOS)
        sobrantes = set(componentes or {}) - claves_validas
        if sobrantes:
            raise ValueError(f"componentes desconocidos: {sorted(sobrantes)}; válidos: {sorted(claves_validas)}")
        self._inyectados = dict(componentes or {})
        self._cache: dict[str, object] = {}
        self._errores_carga: dict[str, BaseException] = {}

    def _validar_config(self) -> None:
        c = self.config
        if not isinstance(c["k"], int) or c["k"] < 1:
            raise ValueError(f"k debe ser un entero >= 1, no {c['k']!r}")
        if c["clasificador"] not in ("nb", "rl"):
            raise ValueError(f"clasificador inválido: {c['clasificador']!r}; válidos: 'nb', 'rl'")
        if c["suavizado"] not in ("laplace", "backoff", "interpolacion"):
            raise ValueError(f"suavizado inválido: {c['suavizado']!r}")
        if not isinstance(c["orden_ngramas"], int) or c["orden_ngramas"] < 1:
            raise ValueError("orden_ngramas debe ser un entero >= 1")
        if not isinstance(c["numero_acl"], int) or not (100 <= c["numero_acl"] <= 199 or 2000 <= c["numero_acl"] <= 2699):
            raise ValueError("numero_acl debe ser de ACL extendida: 100–199 o 2000–2699")

    # ------------------------------------------------------------------ carga perezosa de componentes

    def recargar(self) -> None:
        """Olvida los componentes cargados (p. ej. después de `cli entrenar`). Los inyectados se conservan."""
        self._cache.clear()
        self._errores_carga.clear()

    def _componente(self, nombre: str):
        """Devuelve el componente `nombre`, construyéndolo la primera vez. Si falla, guarda el error y lo relanza."""
        if nombre in self._inyectados:
            return self._inyectados[nombre]
        if nombre in self._cache:
            return self._cache[nombre]
        if nombre in self._errores_carga:
            raise self._errores_carga[nombre]
        try:
            valor = getattr(self, f"_cargar_{nombre}")()
        except Exception as e:
            self._errores_carga[nombre] = e
            raise
        self._cache[nombre] = valor
        return valor

    def ruta_modelo(self, clave: str) -> Path:
        return resolver_ruta(self.config["dir_modelos"]) / ARCHIVOS_MODELOS[clave]

    def _cargar_tokenizar(self):
        from .tokenizador import tokenizar

        return tokenizar

    def _cargar_pcfg(self):
        from .pcfg import PCFG

        aprendida = self.ruta_modelo("pcfg")
        if self.config["usar_pcfg_aprendida"] and aprendida.is_file():
            return PCFG.desde_archivo(aprendida)
        ruta = resolver_ruta(self.config["ruta_gramatica"])
        if not ruta.is_file():
            raise FileNotFoundError(f"no existe la gramática {ruta} (gramatica/reglas.pcfg, rol 1)")
        return PCFG.desde_archivo(ruta)

    def _cargar_parser(self):
        from .cyk import ParserCYK

        return ParserCYK(self._componente("pcfg"))

    def _cargar_clasificador(self):
        from .clasificadores import NaiveBayes, RegresionLogistica

        clave = self.config["clasificador"]
        ruta = self.ruta_modelo(clave)
        if not ruta.is_file():
            raise FileNotFoundError(f"no existe {ruta}; entrene con «python -m ordenred.cli entrenar»")
        return (NaiveBayes if clave == "nb" else RegresionLogistica).cargar(ruta)

    def _cargar_hmm(self):
        from .hmm import HMM

        ruta = self.ruta_modelo("hmm")
        if not ruta.is_file():
            raise FileNotFoundError(f"no existe {ruta}; entrene con «python -m ordenred.cli entrenar»")
        return HMM.cargar(ruta)

    def _cargar_corrector(self):
        from .entrenamiento import construir_corrector

        return construir_corrector(
            ruta_train=resolver_ruta(self.config["ruta_train"]),
            ruta_dev=resolver_ruta(self.config["ruta_dev"]),
            pcfg=self._componente("pcfg"),
            tokenizar=self._componente("tokenizar"),
            suavizado=self.config["suavizado"],
            n=self.config["orden_ngramas"],
        )

    def _cargar_interprete(self):
        from .objetos import TablaObjetos
        from .semantica import Interprete

        ruta = resolver_ruta(self.config["ruta_objetos"])
        if not ruta.is_file():
            raise FileNotFoundError(f"no existe {ruta} (gramatica/objetos.json, rol 2)")
        return Interprete(TablaObjetos.desde_archivo(str(ruta)))

    def _cargar_a_iptables(self):
        from .generador_reglas import a_iptables

        return a_iptables

    def _cargar_a_acl_cisco(self):
        from .generador_reglas import a_acl_cisco

        return a_acl_cisco

    # ------------------------------------------------------------------ traducción

    def _fallo(self, r: Resultado, etapa: str, componente: str, e: BaseException) -> None:
        """En modo estricto relanza; si no, anota la advertencia y lanza EtapaFallida."""
        if self.config["estricto"]:
            raise e
        r.advertencias.append(
            f"etapa «{etapa}» omitida: {componente} ({DUENOS[componente]}) {describir_error(e)}"
        )
        raise EtapaFallida(etapa) from e

    def _ejecutar(self, r: Resultado, etapa: str, componente: str, funcion):
        """Carga el componente (sin medir) y ejecuta `funcion(componente)` midiendo su tiempo."""
        try:
            pieza = self._componente(componente)
        except Exception as e:
            self._fallo(r, etapa, componente, e)
        inicio = time.perf_counter()
        try:
            return funcion(pieza)
        except Exception as e:
            self._fallo(r, etapa, componente, e)
        finally:
            r.tiempos_ms[etapa] = r.tiempos_ms.get(etapa, 0.0) + (time.perf_counter() - inicio) * 1000.0

    def traducir(self, texto: str) -> Resultado:
        """Traduce una orden. Ver el docstring del módulo para las etapas y el modo estricto."""
        r = Resultado(texto=texto)
        c = self.config

        # 1. Tokenizar (M1)
        try:
            r.tokens = list(self._ejecutar(r, "tokenizar", "tokenizar", lambda f: f(texto)))
        except EtapaFallida:
            return r
        if not r.tokens:
            r.advertencias.append("la orden está vacía: no hay nada que traducir")
            return r

        # 2. Corrector (M2)
        if c["usar_corrector"]:
            try:
                corregidos, cambios = self._ejecutar(r, "corregir", "corrector", lambda co: co.corregir(r.tokens))
                r.tokens, r.correcciones = list(corregidos), list(cambios)
            except EtapaFallida:
                pass
        terminales = [t.terminal for t in r.tokens]

        # 3. Intención (M3)
        try:
            r.intencion, r.prob_intencion = self._ejecutar(
                r, "clasificar", "clasificador", lambda cl: cl.predecir(terminales)
            )
        except EtapaFallida:
            pass

        # 4. Palabras fuera del léxico → etiqueta del HMM (M4)
        pcfg = None
        if "parser" in self._inyectados and "pcfg" not in self._inyectados:
            pcfg = getattr(self._inyectados["parser"], "pcfg", None)  # parser inyectado: usa su gramática
        else:
            try:
                pcfg = self._componente("pcfg")
            except Exception as e:
                try:
                    self._fallo(r, "analizar", "pcfg", e)
                except EtapaFallida:
                    return r
        if pcfg is not None:
            self._etiquetar_desconocidas(r, pcfg, terminales)

        # 5. CYK (M5 con la PCFG de M6)
        try:
            r.arboles = list(
                self._ejecutar(
                    r,
                    "analizar",
                    "parser",
                    lambda p: p.analizar(terminales, k=c["k"], etiquetas_unk=r.etiquetas_unk or None, tokens=r.tokens),
                )
            )
        except EtapaFallida:
            return r
        if not r.arboles:
            r.advertencias.append(
                "sin análisis: la gramática no genera esta orden, así que no se pueden construir reglas"
            )
            return r
        self._advertir_ambiguedad(r)

        # 6. Semántica (M7)
        try:
            r.formas_logicas = list(
                self._ejecutar(r, "interpretar", "interprete", lambda i: i.interpretar(r.arboles[0]))
            )
        except EtapaFallida:
            return r
        if not r.formas_logicas:
            r.advertencias.append("el intérprete no produjo ninguna forma lógica para el mejor árbol")
            return r
        acciones = sorted({fl.accion for fl in r.formas_logicas})
        if r.intencion is not None and acciones != [r.intencion]:
            r.advertencias.append(
                f"intención y árbol no coinciden: el clasificador dice {r.intencion} y el árbol dice "
                f"{', '.join(acciones)}; las reglas salen del árbol"
            )

        # 7. Reglas (M8)
        try:
            r.iptables = list(self._ejecutar(r, "generar", "a_iptables", lambda g: g(r.formas_logicas)))
        except EtapaFallida:
            pass
        try:
            r.acl = list(
                self._ejecutar(r, "generar", "a_acl_cisco", lambda g: g(r.formas_logicas, numero=c["numero_acl"]))
            )
        except EtapaFallida:
            pass
        return r

    def _etiquetar_desconocidas(self, r: Resultado, pcfg, terminales: list[str]) -> None:
        """Posiciones fuera del léxico de la PCFG → `HMM.etiquetas_unk` (acuerdo del rol 4 en C6)."""
        fuera = [i for i, t in enumerate(terminales) if t.lower() not in pcfg.indice_lexico]
        if not fuera:
            return
        palabras = [i for i in fuera if r.tokens[i].tipo == "PALABRA"]
        especiales = [i for i in fuera if r.tokens[i].tipo != "PALABRA"]
        for i in especiales:
            r.advertencias.append(
                f"el terminal {terminales[i]} («{r.tokens[i].texto}», posición {i}) no existe en la gramática"
            )
        if not palabras:
            return
        lista = ", ".join(f"«{r.tokens[i].texto}» ({i})" for i in palabras)
        if not self.config["usar_hmm"]:
            r.advertencias.append(f"palabras fuera del léxico sin etiquetar (HMM desactivado): {lista}")
            return
        from .hmm import preterminales_de_palabra

        permitidas = preterminales_de_palabra(pcfg)
        try:
            r.etiquetas_unk = dict(
                self._ejecutar(r, "etiquetar", "hmm", lambda h: h.etiquetas_unk(terminales, palabras, permitidas))
            )
        except EtapaFallida:
            return
        propuestas = ", ".join(f"«{r.tokens[i].texto}» -> {r.etiquetas_unk[i]}" for i in palabras)
        r.advertencias.append(f"palabras fuera del léxico etiquetadas por el HMM: {propuestas}")

    @staticmethod
    def _advertir_ambiguedad(r: Resultado) -> None:
        if len(r.arboles) < 2:
            return
        lps = [a.logprob for a in r.arboles]
        maximo = max(lps)
        total = sum(math.exp(lp - maximo) for lp in lps)
        cuota = 1.0 / total  # P(mejor) / suma de P de los árboles devueltos
        r.advertencias.append(
            f"orden ambigua: la gramática le da al menos {len(r.arboles)} árboles; se usa el más probable, "
            f"que concentra el {100 * cuota:.1f} % de la probabilidad de los {len(r.arboles)} mostrados"
        )
