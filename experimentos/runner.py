"""Ejecutor de los escenarios E1–E5. Dueño: rol 7.

Corre un escenario con varias semillas, guarda las filas crudas y un resumen con media e intervalo de
confianza del 95 % en `experimentos/resultados/`, y (con `--figuras`) regenera sus figuras en
`experimentos/figuras/`.

Uso (desde la raíz del proyecto):
    PYTHONPATH=src python3 experimentos/runner.py E4 --semillas 5
    PYTHONPATH=src python3 experimentos/runner.py E4 --fixtures --semillas 2 --figuras    # prueba de humo
    PYTHONPATH=src python3 experimentos/runner.py todos --figuras                         # lo que esté listo
    PYTHONPATH=src python3 experimentos/runner.py --listar

Cada escenario es una función `correr(semilla, opciones) -> list[dict]` que devuelve filas planas con la
columna "tabla" (el mismo formato de `e4_clasificacion_etiquetado.correr`). Para registrar un escenario
nuevo basta con agregarlo a `ESCENARIOS` con sus tablas: qué columnas son factores (`por`) y cuáles son
métricas.

Archivos que escribe, por escenario y tabla:
    <e>_<tabla>.csv          filas crudas, una por semilla (o por orden en E1)
    <e>_<tabla>_resumen.csv  una fila por (grupo, métrica): n, media, desv, ic_inf, ic_sup
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
for _ruta in (RAIZ / "src", RAIZ / "experimentos"):
    if str(_ruta) not in sys.path:
        sys.path.insert(0, str(_ruta))

import estadistica  # noqa: E402
import metricas  # noqa: E402

DATOS = RAIZ / "datos"
FIXTURE_CORPUS = RAIZ / "tests" / "fixtures" / "mini_corpus.jsonl"
SALIDA_POR_OMISION = RAIZ / "experimentos" / "resultados"
FIGURAS_POR_OMISION = RAIZ / "experimentos" / "figuras"
SEMILLAS_POR_OMISION = 5


class EscenarioPendiente(RuntimeError):
    """El escenario todavía depende de código o datos de otro rol."""


class ContratoIncumplido(RuntimeError):
    """El módulo del escenario existe pero no cumple el contrato de PROTOCOLOS.md (es un error, no un pendiente)."""


@dataclass
class Tabla:
    por: list[str]  # columnas que definen el grupo
    metricas: list[str]  # columnas que se resumen
    intervalo: str = "t"  # "t": media sobre semillas · "wilson": proporción sobre órdenes (E1)
    por_semilla: bool = False  # True: filas por orden; se promedia dentro de cada semilla antes del IC (E3)


@dataclass
class Escenario:
    clave: str
    titulo: str
    dueno_codigo: str
    tablas: dict[str, Tabla] = field(default_factory=dict)
    correr: Callable[[int, dict], list[dict]] | None = None
    usa_semillas: bool = True  # False: el escenario es determinista y se corre una sola vez


def _cargar_modulo(nombre: str):
    """Carga experimentos/<nombre>.py (los escenarios no son un paquete)."""
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / "experimentos" / f"{nombre}.py")
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo  # necesario si el módulo define dataclasses
    spec.loader.exec_module(modulo)
    return modulo


# --------------------------------------------------------------------------------------------
# E1 · Órdenes limpias de punta a punta (pipeline del rol 6)
# --------------------------------------------------------------------------------------------


def _relativa(ruta: Path) -> str:
    return str(ruta.relative_to(RAIZ)) if ruta.is_relative_to(RAIZ) else str(ruta)


def _conjuntos_e1(opciones: dict) -> dict[str, Path]:
    if opciones.get("fixtures"):
        return {"fixtures": FIXTURE_CORPUS}
    test, humano = DATOS / "test.jsonl", DATOS / "humano.jsonl"
    if not test.is_file():
        raise EscenarioPendiente(f"faltan los datos del rol 5: {_relativa(test)}")
    if not humano.is_file():  # opcional: sin él, E1 mide solo test (H1c queda sin evaluar)
        print(f"  aviso: no existe {_relativa(humano)}; E1 se corre solo con test", file=sys.stderr)
        return {"test": test}
    return {"test": test, "humano": humano}


def correr_e1(semilla: int, opciones: dict) -> list[dict]:
    """Traduce cada orden de oro con el pipeline y compara con `metricas.comparar`.

    opciones["pipeline"] permite inyectar un objeto con `traducir(texto) -> Resultado` (pruebas);
    si no, se construye `Pipeline(opciones.get("config"))`.
    """
    from ordenred.corpus import cargar_jsonl

    pipeline = opciones.get("pipeline")
    if pipeline is None:
        from ordenred.pipeline import Pipeline

        pipeline = Pipeline(opciones.get("config"))
    filas = []
    for nombre, ruta in _conjuntos_e1(opciones).items():
        for r in cargar_jsonl(ruta):
            fila = {"tabla": "ordenes", "semilla": semilla, "conjunto": nombre, "id": r["id"]}
            try:
                fila.update(metricas.comparar(pipeline.traducir(r["orden"]), r))
                fila["error"] = ""
            except NotImplementedError as e:
                raise EscenarioPendiente(f"el pipeline aún no está implementado ({e})") from e
            except Exception as e:  # una orden que rompe el pipeline cuenta como fallo, no detiene E1
                fila.update({m: False for m in metricas.METRICAS_E1})
                fila["sin_analisis"] = True
                fila["error"] = f"{type(e).__name__}: {e}"
            filas.append(fila)
    return filas


# --------------------------------------------------------------------------------------------
# E2, E3, E5 · un módulo experimentos/eN_<nombre>.py con correr(semilla, opciones) (PROTOCOLOS.md)
# --------------------------------------------------------------------------------------------


def _desde_modulo(nombre: str, dueno: str) -> Callable[[int, dict], list[dict]]:
    """Adaptador para un escenario que vive en su propio archivo y todavía puede no existir."""

    def correr_modulo(semilla: int, opciones: dict) -> list[dict]:
        if not (RAIZ / "experimentos" / f"{nombre}.py").is_file():
            raise EscenarioPendiente(f"falta experimentos/{nombre}.py ({dueno}); contrato en PROTOCOLOS.md")
        modulo = _cargar_modulo(nombre)
        if not callable(getattr(modulo, "correr", None)):
            raise ContratoIncumplido(f"experimentos/{nombre}.py no define correr(semilla, opciones); "
                                     "ver «Contrato de un escenario» en PROTOCOLOS.md")
        try:
            return modulo.correr(semilla, opciones)
        except (FileNotFoundError, NotImplementedError) as e:
            raise EscenarioPendiente(f"{type(e).__name__}: {e}") from e
        except RuntimeError as e:
            if isinstance(e, (EscenarioPendiente, ContratoIncumplido)):
                raise
            raise EscenarioPendiente(f"{type(e).__name__}: {e}") from e

    return correr_modulo


# --------------------------------------------------------------------------------------------
# E4 · Tamaño de entrenamiento y palabras desconocidas (código del rol 4)
# --------------------------------------------------------------------------------------------


def correr_e4(semilla: int, opciones: dict) -> list[dict]:
    e4 = _cargar_modulo("e4_clasificacion_etiquetado")
    if opciones.get("fixtures"):
        rutas, modo = {"train": FIXTURE_CORPUS, "eval": FIXTURE_CORPUS}, "fixtures"
    else:
        rutas, modo = {"train": DATOS / "train.jsonl", "eval": DATOS / "dev.jsonl"}, "tokenizar"
    try:
        return e4.correr(semilla, rutas, modo, epocas_rl=opciones.get("epocas_rl", e4.EPOCAS_RL))
    except FileNotFoundError as e:
        raise EscenarioPendiente(str(e)) from e
    except RuntimeError as e:  # el tokenizador del rol 5 aún es un stub
        raise EscenarioPendiente(str(e)) from e


# --------------------------------------------------------------------------------------------
# Registro de escenarios
# --------------------------------------------------------------------------------------------

ESCENARIOS: dict[str, Escenario] = {
    "E1": Escenario(
        "E1", "Órdenes limpias dentro de la gramática", "rol 6 (pipeline); métricas del rol 7",
        {"ordenes": Tabla(["conjunto"], list(metricas.METRICAS_E1), "wilson")},
        correr_e1, usa_semillas=False,
    ),
    "E2": Escenario(
        "E2", "Ruido tipográfico (0–20 %)", "rol 3 (corrector y suavizados)",
        {
            "exactitud": Tabla(["tasa_ruido", "corrector"], ["exactitud_intencion", "exactitud_regla"]),
            "perplejidad": Tabla(["suavizado", "conjunto"], ["perplejidad"]),
        },
        _desde_modulo("e2_ruido", "rol 3"),
    ),
    "E3": Escenario(
        "E3", "Ambigüedad estructural", "rol 1 (PCFG aprendida vs. uniforme, k mejores)",
        {"rango": Tabla(["pcfg"], ["top1", "en_k", "rango_reciproco"], por_semilla=True)},
        _desde_modulo("e3_ambiguedad", "rol 1"),
    ),
    "E4": Escenario(
        "E4", "Tamaño de entrenamiento y palabras desconocidas", "rol 4",
        {
            "curvas": Tabla(["modelo", "fraccion"], ["exactitud", "perdida_final", "convergio"]),
            "hmm_unk": Tabla(["condicion"], [
                "exactitud", "exactitud_conocidas", "exactitud_desconocidas",
                "exactitud_desconocidas_base", "exactitud_base_firma", "exactitud_retenidas",
            ]),
            "confusion": Tabla(["modelo", "real", "predicha"], ["n"]),
        },
        correr_e4,
    ),
    "E5": Escenario(
        "E5", "Escalabilidad del CYK", "rol 1 (tiempos vs. n y |G|)",
        {"tiempos": Tabla(["longitud", "reglas"], ["tiempo_ms"])},
        _desde_modulo("e5_escalabilidad", "rol 1"),
    ),
}


def correr(clave: str, semillas: list[int], opciones: dict | None = None) -> list[dict]:
    """Corre el escenario con cada semilla y concatena las filas. EscenarioPendiente si aún no se puede."""
    opciones = opciones or {}
    esc = ESCENARIOS[clave]
    if esc.correr is None:
        raise EscenarioPendiente(f"{clave}: falta el código de {esc.dueno_codigo}")
    if not semillas:
        raise ValueError("se necesita al menos una semilla")
    usadas = semillas if esc.usa_semillas else semillas[:1]
    filas = [fila for s in usadas for fila in esc.correr(s, opciones)]
    _verificar_filas(esc, filas)
    return filas


def _verificar_filas(esc: Escenario, filas: list[dict]) -> None:
    """Cada fila debe nombrar una tabla del escenario y traer sus columnas de grupo y sus métricas."""
    if not filas:
        raise ContratoIncumplido(f"{esc.clave}: correr no devolvió ninguna fila")
    for f in filas:
        tabla = esc.tablas.get(f.get("tabla"))
        if tabla is None:
            raise ContratoIncumplido(f"{esc.clave}: tabla desconocida {f.get('tabla')!r}; "
                                     f"se esperaba una de {sorted(esc.tablas)}")
        faltan = [c for c in (*tabla.por, *tabla.metricas) if c not in f]
        if faltan:
            raise ContratoIncumplido(f"{esc.clave}.{f['tabla']}: faltan las columnas {faltan}")


def resumir(clave: str, filas: list[dict], confianza: float = 0.95) -> dict[str, list[dict]]:
    """Resumen por tabla del escenario: una fila por (grupo, métrica) con n, media, desv e IC."""
    salida = {}
    for nombre, tabla in ESCENARIOS[clave].tablas.items():
        de_tabla = [f for f in filas if f.get("tabla") == nombre]
        if tabla.por_semilla:
            de_tabla = _promediar_por_semilla(de_tabla, tabla)
        if tabla.intervalo == "t":
            salida[nombre] = estadistica.resumir(de_tabla, tabla.por, tabla.metricas, confianza)
        else:
            salida[nombre] = _resumir_wilson(de_tabla, tabla, confianza)
    return salida


def _promediar_por_semilla(filas: list[dict], tabla: Tabla) -> list[dict]:
    """Una fila por (grupo, semilla) con la media de cada métrica: la unidad del IC es la semilla, no la orden."""
    grupos: dict[tuple, list[dict]] = {}
    for f in filas:
        grupos.setdefault(tuple(f.get(c) for c in tabla.por) + (f.get("semilla"),), []).append(f)
    salida = []
    for clave, miembros in grupos.items():
        fila = {**dict(zip(tabla.por, clave)), "semilla": clave[-1]}
        for m in tabla.metricas:
            valores = [v for v in (estadistica._a_numero(f.get(m)) for f in miembros) if v is not None]
            fila[m] = math.fsum(valores) / len(valores) if valores else None
        salida.append(fila)
    return salida


def _resumir_wilson(filas: list[dict], tabla: Tabla, confianza: float) -> list[dict]:
    if set(tabla.por) & estadistica.RESERVADAS:
        raise ValueError(f"columnas de grupo reservadas: {sorted(set(tabla.por) & estadistica.RESERVADAS)}")
    grupos: dict[tuple, list[dict]] = {}
    for f in filas:
        grupos.setdefault(tuple(f.get(c) for c in tabla.por), []).append(f)
    salida = []
    for clave, miembros in grupos.items():
        for m in tabla.metricas:
            valores = [estadistica._a_numero(f.get(m)) for f in miembros]
            valores = [v for v in valores if v is not None]
            aciertos = int(sum(valores))
            salida.append({**dict(zip(tabla.por, clave)), "metrica": m,
                           **estadistica.intervalo_wilson(aciertos, len(valores), confianza)})
    return salida


# --------------------------------------------------------------------------------------------
# CSV
# --------------------------------------------------------------------------------------------


def _formatear(v):
    if isinstance(v, float):
        return "nan" if math.isnan(v) else repr(v)
    return "" if v is None else v


def escribir_csv(filas: list[dict], ruta: Path) -> Path:
    """CSV con la unión de columnas en orden de aparición (la columna "tabla" no se escribe)."""
    columnas: list[str] = []
    for f in filas:
        for c in f:
            if c != "tabla" and c not in columnas:
                columnas.append(c)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columnas, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for f in filas:
            w.writerow({c: _formatear(f.get(c)) for c in columnas})
    return ruta


def leer_csv(ruta: Path) -> list[dict]:
    with open(ruta, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def guardar(clave: str, filas: list[dict], resumen: dict[str, list[dict]], salida: Path) -> list[Path]:
    rutas = []
    prefijo = clave.lower()
    for nombre in ESCENARIOS[clave].tablas:
        rutas.append(escribir_csv([f for f in filas if f.get("tabla") == nombre], salida / f"{prefijo}_{nombre}.csv"))
        rutas.append(escribir_csv(resumen[nombre], salida / f"{prefijo}_{nombre}_resumen.csv"))
    return rutas


def texto_resumen(clave: str, resumen: dict[str, list[dict]]) -> str:
    """Tabla de texto con media [IC 95 %] por grupo y métrica, para la terminal."""
    lineas = [f"{clave} · {ESCENARIOS[clave].titulo}"]
    for nombre, filas in resumen.items():
        lineas.append(f"  [{nombre}]")
        por = ESCENARIOS[clave].tablas[nombre].por
        for f in filas[:60]:
            grupo = ", ".join(f"{c}={f[c]}" for c in por)
            ic = "" if math.isnan(f["ic_inf"]) else f" [{f['ic_inf']:.3f}, {f['ic_sup']:.3f}]"
            lineas.append(f"    {grupo:<40} {f['metrica']:<28} n={f['n']:<4} {f['media']:.3f}{ic}")
        if len(filas) > 60:
            lineas.append(f"    … {len(filas) - 60} filas más en el CSV de resumen")
    return "\n".join(lineas)


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------


def _estado(esc: Escenario) -> str:
    modulos = {"E2": "e2_ruido", "E3": "e3_ambiguedad", "E5": "e5_escalabilidad"}
    if esc.correr is None:
        return "pendiente"
    if esc.clave in modulos:
        if not (RAIZ / "experimentos" / f"{modulos[esc.clave]}.py").is_file():
            return "pendiente"
        if not callable(getattr(_cargar_modulo(modulos[esc.clave]), "correr", None)):
            return "sin contrato"
    return "listo"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Corre los escenarios E1–E5 y resume con IC del 95 %.")
    p.add_argument("escenarios", nargs="*", help="E1 … E5, o «todos»")
    p.add_argument("--semillas", type=int, default=SEMILLAS_POR_OMISION, help="número de semillas (0..N-1)")
    p.add_argument("--fixtures", action="store_true", help="usa tests/fixtures/mini_corpus.jsonl (prueba de humo)")
    p.add_argument("--salida", default=str(SALIDA_POR_OMISION), help="directorio de los CSV")
    p.add_argument("--figuras", action="store_true", help="regenera las figuras con matplotlib")
    p.add_argument("--dir-figuras", default=str(FIGURAS_POR_OMISION))
    p.add_argument("--epocas-rl", type=int, default=None, help="épocas de la regresión logística en E4")
    p.add_argument("--listar", action="store_true", help="muestra los escenarios y su estado")
    args = p.parse_args(argv)

    if args.listar or not args.escenarios:
        for esc in ESCENARIOS.values():
            estado = _estado(esc)
            print(f"{esc.clave}  {estado:<9}  {esc.titulo}  (código: {esc.dueno_codigo})")
        return 0
    if args.semillas < 1:
        p.error("--semillas debe ser ≥ 1")
    claves = list(ESCENARIOS) if args.escenarios == ["todos"] else [e.upper() for e in args.escenarios]
    desconocidos = [c for c in claves if c not in ESCENARIOS]
    if desconocidos:
        p.error(f"escenarios desconocidos: {desconocidos}")

    opciones = {"fixtures": args.fixtures}
    if args.epocas_rl is not None:
        opciones["epocas_rl"] = args.epocas_rl
    semillas = list(range(args.semillas))
    salida = Path(args.salida)
    pendientes = errores = 0
    for clave in claves:
        try:
            filas = correr(clave, semillas, opciones)
        except EscenarioPendiente as e:
            print(f"{clave}: pendiente · {e}", file=sys.stderr)
            pendientes += 1
            continue
        except ContratoIncumplido as e:
            print(f"{clave}: ERROR de contrato · {e}", file=sys.stderr)
            errores += 1
            continue
        resumen = resumir(clave, filas)
        rutas = guardar(clave, filas, resumen, salida)
        print(texto_resumen(clave, resumen))
        print("  CSV: " + ", ".join(str(r) for r in rutas))
        if args.figuras:
            import figuras

            for r in figuras.generar(clave, salida, Path(args.dir_figuras)):
                print(f"  figura: {r}")
    if errores:
        return 1
    if pendientes == len(claves):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
