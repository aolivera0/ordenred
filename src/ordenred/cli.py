"""Interfaz de línea de comandos. Dueño: rol 6.

Uso:
    PYTHONPATH=src python -m ordenred.cli traducir "bloquea el ssh desde 10.0.0.0/8" --formato ambos --arbol
    PYTHONPATH=src python -m ordenred.cli lote ordenes.txt --formato iptables
    PYTHONPATH=src python -m ordenred.cli entrenar

La CLI solo usa `Pipeline` y `Resultado` (C7), en modo no estricto: si una etapa de otro rol aún no
está implementada, la salida lo dice en «Advertencias» en lugar de terminar con una traza.

Códigos de salida: 0 si se generaron reglas (en `lote`: para todas las órdenes; en `entrenar`: todos los
modelos), 1 si no, 2 si los argumentos son inválidos.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Callable

from .pipeline import CONFIG_POR_OMISION, Pipeline, resolver_ruta
from .presentacion import formatear_resultado, resultado_a_dict


def _opciones_traduccion() -> argparse.ArgumentParser:
    o = argparse.ArgumentParser(add_help=False)
    o.add_argument("--formato", choices=["iptables", "acl", "ambos"], default="ambos")
    o.add_argument("--k", type=int, default=3, help="número de árboles alternativos (k mejores)")
    o.add_argument("--sin-corrector", action="store_true", help="no corrige la ortografía")
    o.add_argument("--clasificador", choices=["nb", "rl"], default="nb", help="Naive Bayes o regresión logística")
    o.add_argument("--sin-hmm", action="store_true", help="no etiqueta las palabras fuera del léxico")
    o.add_argument("--numero-acl", type=int, default=101, help="número de la ACL extendida (100–199)")
    o.add_argument("--modelos", default=CONFIG_POR_OMISION["dir_modelos"], help="carpeta de los modelos entrenados")
    return o


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ordenred", description="Traduce órdenes en español a reglas de firewall.")
    sub = p.add_subparsers(dest="comando", required=True)
    comunes = _opciones_traduccion()

    t = sub.add_parser("traducir", parents=[comunes], help="traduce una orden")
    t.add_argument("orden")
    t.add_argument("--arbol", action="store_true", help="muestra los k árboles en ASCII")
    t.add_argument("--tiempos", action="store_true", help="muestra el tiempo de cada etapa")
    t.add_argument("--json", action="store_true", help="imprime el Resultado completo en JSON")

    lo = sub.add_parser("lote", parents=[comunes], help="traduce un archivo con una orden por línea")
    lo.add_argument("archivo", help="texto UTF-8; se ignoran las líneas vacías y las que empiezan por #")

    e = sub.add_parser("entrenar", help="reentrena los modelos y los guarda en modelos/")
    e.add_argument("--corpus", default=CONFIG_POR_OMISION["ruta_train"], help="corpus de entrenamiento (C5)")
    e.add_argument("--gramatica", default=CONFIG_POR_OMISION["ruta_gramatica"], help="gramática inicial (C2)")
    e.add_argument("--modelos", default=CONFIG_POR_OMISION["dir_modelos"], help="carpeta de salida")
    e.add_argument("--suavizado-pcfg", type=float, default=1.0, help="α aditivo de la PCFG aprendida (M6)")
    return p


def config_desde_args(args: argparse.Namespace) -> dict:
    return {
        "k": args.k,
        "usar_corrector": not args.sin_corrector,
        "clasificador": args.clasificador,
        "usar_hmm": not args.sin_hmm,
        "numero_acl": args.numero_acl,
        "dir_modelos": args.modelos,
        "estricto": False,
    }


def _traducir(args, fabrica: Callable[[dict], Pipeline], salida) -> int:
    r = fabrica(config_desde_args(args)).traducir(args.orden)
    if args.json:
        print(json.dumps(resultado_a_dict(r), ensure_ascii=False, indent=2), file=salida)
    else:
        print(formatear_resultado(r, args.formato, args.arbol, args.tiempos), file=salida)
    return 0 if (r.iptables or r.acl) else 1


def _lote(args, fabrica: Callable[[dict], Pipeline], salida) -> int:
    try:
        with open(args.archivo, encoding="utf-8") as f:
            ordenes = [linea.strip() for linea in f if linea.strip() and not linea.lstrip().startswith("#")]
    except OSError as e:
        print(f"error: no se pudo leer {args.archivo}: {e}", file=sys.stderr)
        return 1
    pipeline = fabrica(config_desde_args(args))
    con_reglas = 0
    for i, orden in enumerate(ordenes, 1):
        r = pipeline.traducir(orden)
        reglas = (r.iptables if args.formato in ("iptables", "ambos") else []) + (
            r.acl if args.formato in ("acl", "ambos") else []
        )
        con_reglas += bool(r.iptables or r.acl)
        print(f"[{i}] {orden}", file=salida)
        for regla in reglas:
            print(f"    {regla}", file=salida)
        if not reglas:
            motivo = r.advertencias[-1] if r.advertencias else "sin reglas"
            print(f"    (sin reglas: {motivo})", file=salida)
    print(f"\n{con_reglas} de {len(ordenes)} órdenes con reglas.", file=salida)
    return 0 if ordenes and con_reglas == len(ordenes) else 1


def _entrenar(args, salida, tokenizar=None) -> int:
    from .entrenamiento import entrenar_modelos

    try:
        resumen = entrenar_modelos(
            ruta_train=resolver_ruta(args.corpus),
            dir_modelos=resolver_ruta(args.modelos),
            ruta_gramatica=resolver_ruta(args.gramatica),
            tokenizar=tokenizar,
            suavizado_pcfg=args.suavizado_pcfg,
            informar=lambda m: print(m, file=salida),
        )
    except NotImplementedError as e:
        print(f"No se puede entrenar: el tokenizador (rol 5) aún no está implementado ({e}).", file=salida)
        return 1
    except (OSError, ValueError) as e:
        print(f"No se puede entrenar: {e}", file=salida)
        return 1
    print(f"Modelos guardados: {len(resumen['guardados'])} de 4.", file=salida)
    return 0 if not resumen["errores"] else 1


def main(
    argv: list[str] | None = None,
    fabrica_pipeline: Callable[[dict], Pipeline] = Pipeline,
    salida=None,
    tokenizar=None,
) -> int:
    """`fabrica_pipeline` y `tokenizar` permiten inyectar dobles en las pruebas; por omisión, los reales."""
    salida = salida or sys.stdout
    args = construir_parser().parse_args(argv)
    if args.comando in ("traducir", "lote"):
        if args.k < 1:
            print("error: --k debe ser >= 1", file=sys.stderr)
            return 2
        try:
            Pipeline(config_desde_args(args))  # solo valida la configuración (no carga nada)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    if args.comando == "traducir":
        return _traducir(args, fabrica_pipeline, salida)
    if args.comando == "lote":
        return _lote(args, fabrica_pipeline, salida)
    return _entrenar(args, salida, tokenizar)


if __name__ == "__main__":
    sys.exit(main())
