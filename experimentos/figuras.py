"""Figuras de los escenarios con un solo estilo para todo el informe. Dueño: rol 7.

Lee los CSV de resumen que escribe `runner.py` (no vuelve a correr nada), así que se pueden regenerar las
figuras sin repetir los experimentos:

    PYTHONPATH=src python3 experimentos/figuras.py E4 --resultados experimentos/resultados

Cada figura sale en PDF (vectorial, para `\\includegraphics` en el informe) y en PNG (vista rápida).

Estilo (igual en todas las figuras):
- Colores categóricos en orden fijo: el color sigue a la entidad (NB siempre azul, RL siempre naranja),
  nunca al rango. Las magnitudes (matriz de confusión) usan una sola tonalidad, de claro a oscuro.
- Barras delgadas, líneas de 2 px, marcadores ≥ 8 px, cuadrícula y ejes discretos, un solo eje y.
- El texto usa tinta gris/negra, nunca el color de la serie; leyenda siempre que hay ≥ 2 series.
- Los intervalos de confianza del 95 % se dibujan como banda (curvas) o bigotes (barras).
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent

# Paleta (modo claro: el informe es un PDF impreso)
SUPERFICIE = "#ffffff"
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
TINTA_TENUE = "#898781"
CUADRICULA = "#e1e0d9"
EJE = "#c3c2b7"
CATEGORICOS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SECUENCIAL = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

# Identidad fija de cada entidad en todas las figuras
COLOR = {"nb": CATEGORICOS[0], "rl": CATEGORICOS[1]}
NOMBRE = {"nb": "Naive Bayes", "rl": "Regresión logística"}

ESTILO = {
    "figure.facecolor": SUPERFICIE,
    "axes.facecolor": SUPERFICIE,
    "savefig.facecolor": SUPERFICIE,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlecolor": TINTA,
    "axes.labelsize": 9,
    "axes.labelcolor": TINTA_2,
    "axes.edgecolor": EJE,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": CUADRICULA,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "xtick.color": TINTA_TENUE,
    "ytick.color": TINTA_TENUE,
    "xtick.labelcolor": TINTA_2,
    "ytick.labelcolor": TINTA_2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "legend.labelcolor": TINTA_2,
    "lines.linewidth": 2.0,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "pdf.fonttype": 42,  # fuentes TrueType incrustadas (texto seleccionable en el PDF)
}

ANCHO_COLUMNA = 6.3  # pulgadas: ancho de texto del informe con márgenes de 2,5 cm en carta


# --------------------------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------------------------


def leer(ruta: Path) -> list[dict]:
    with open(ruta, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def _serie(resumen: list[dict], metrica: str, **filtro) -> list[dict]:
    return [f for f in resumen if f["metrica"] == metrica and all(f.get(k) == v for k, v in filtro.items())]


def _guardar(fig, directorio: Path, nombre: str) -> list[Path]:
    directorio.mkdir(parents=True, exist_ok=True)
    rutas = []
    for ext in ("pdf", "png"):
        ruta = directorio / f"{nombre}.{ext}"
        fig.savefig(ruta, dpi=200, bbox_inches="tight")
        rutas.append(ruta)
    plt.close(fig)
    return rutas


def _porcentaje(eje):
    eje.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


# --------------------------------------------------------------------------------------------
# E4
# --------------------------------------------------------------------------------------------


def figura_e4_curvas(resumen: list[dict], directorio: Path) -> list[Path]:
    """Exactitud de la intención vs. fracción de train, NB y RL, con banda del IC 95 %."""
    fig, ax = plt.subplots(figsize=(ANCHO_COLUMNA * 0.62, 2.8))
    ultimo = {}
    piso = 1.0
    for modelo in ("nb", "rl"):
        filas = sorted(_serie(resumen, "exactitud", modelo=modelo), key=lambda f: num(f["fraccion"]))
        if not filas:
            continue
        x = [num(f["fraccion"]) * 100 for f in filas]
        y = [num(f["media"]) for f in filas]
        inf = [num(f["ic_inf"]) if not math.isnan(num(f["ic_inf"])) else num(f["media"]) for f in filas]
        sup = [num(f["ic_sup"]) if not math.isnan(num(f["ic_sup"])) else num(f["media"]) for f in filas]
        # El IC de la media puede salirse de [0, 1]: se recorta al rango posible de una exactitud
        inf, sup = [max(0.0, v) for v in inf], [min(1.0, v) for v in sup]
        piso = min(piso, *inf)
        c = COLOR[modelo]
        ax.fill_between(x, inf, sup, color=c, alpha=0.12, linewidth=0)
        ax.plot(x, y, color=c, label=NOMBRE[modelo], marker="o", markersize=5,
                markeredgecolor=SUPERFICIE, markeredgewidth=1.5)
        ultimo[modelo] = (x[-1], y[-1])
    ax.set_xlabel("Porcentaje de train usado")
    ax.set_ylabel("Exactitud de la intención")
    ax.set_xscale("log")  # 10, 25, 50, 100 % quedan casi equiespaciados
    ax.set_xticks([10, 25, 50, 100])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f} %"))
    # Eje y desde un múltiplo de 5 % por debajo del mínimo: con exactitudes de 88–100 % un eje desde 0
    # aplasta las curvas contra el techo y esconde la diferencia entre los modelos.
    ax.set_ylim(max(0.0, math.floor((piso - 0.02) * 20) / 20), 1.01)
    _porcentaje(ax)
    ax.set_title("E4 · Curvas de aprendizaje (media e IC 95 %)")
    ax.legend(loc="lower right")
    return _guardar(fig, directorio, "e4_curvas")


_BARRAS_HMM = [
    ("exactitud_desconocidas_base", "Base: etiqueta más frecuente", CATEGORICOS[2]),
    ("exactitud_base_firma", "Base: firma de la palabra", CATEGORICOS[1]),
    ("exactitud_desconocidas", "HMM + Viterbi", CATEGORICOS[0]),
]
_CONDICIONES = {"completo": "train completo", "retenido": "vocabulario retenido"}


def figura_e4_hmm(resumen: list[dict], directorio: Path) -> list[Path]:
    """Exactitud en palabras desconocidas: HMM frente a las dos líneas base, por condición."""
    condiciones = [c for c in _CONDICIONES if _serie(resumen, "exactitud_desconocidas", condicion=c)]
    fig, ax = plt.subplots(figsize=(ANCHO_COLUMNA * 0.62, 2.8))
    ancho = 0.22
    for i, (metrica, etiqueta, color) in enumerate(_BARRAS_HMM):
        xs, ys, errores = [], [], [[], []]
        for j, cond in enumerate(condiciones):
            f = _serie(resumen, metrica, condicion=cond)[0]
            m, lo, hi = num(f["media"]), num(f["ic_inf"]), num(f["ic_sup"])
            xs.append(j + (i - 1) * (ancho + 0.03))
            ys.append(m)
            errores[0].append(0 if math.isnan(lo) else max(0.0, m - max(0.0, lo)))
            errores[1].append(0 if math.isnan(hi) else max(0.0, min(1.0, hi) - m))
        ax.bar(xs, ys, width=ancho, color=color, label=etiqueta, edgecolor=SUPERFICIE, linewidth=1)
        ax.errorbar(xs, ys, yerr=errores, fmt="none", ecolor=TINTA_2, elinewidth=1, capsize=2.5)
        for x, y, e in zip(xs, ys, errores[1]):
            ax.text(x, y + e + 0.02, f"{y:.0%}", ha="center", va="bottom", fontsize=7.5, color=TINTA_2)
    ax.set_xticks(range(len(condiciones)), [_CONDICIONES[c] for c in condiciones])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    _porcentaje(ax)
    ax.set_ylabel("Exactitud en palabras desconocidas")
    ax.set_title("E4 · Etiquetado de palabras desconocidas")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=7.5, handlelength=1.2)
    return _guardar(fig, directorio, "e4_hmm_desconocidas")


def figura_e4_confusion(resumen: list[dict], crudas: list[dict] | None, directorio: Path) -> list[Path]:
    """Matrices de confusión de NB y RL (media sobre semillas; idénticas entre semillas)."""
    clases: list[str] = []
    for f in crudas or resumen:  # el orden de las clases sale del CSV crudo (semantica.ACCIONES)
        for c in (f["real"], f["predicha"]):
            if c not in clases:
                clases.append(c)
    modelos = [m for m in ("nb", "rl") if _serie(resumen, "n", modelo=m)]
    mapa = LinearSegmentedColormap.from_list("secuencial", SECUENCIAL)
    fig, ejes = plt.subplots(1, len(modelos), figsize=(ANCHO_COLUMNA, 3.2), squeeze=False)
    tope = max((num(f["media"]) for f in _serie(resumen, "n")), default=1.0) or 1.0
    for ax, modelo in zip(ejes[0], modelos):
        matriz = [[0.0] * len(clases) for _ in clases]
        for f in _serie(resumen, "n", modelo=modelo):
            matriz[clases.index(f["real"])][clases.index(f["predicha"])] = num(f["media"])
        ax.imshow(matriz, cmap=mapa, vmin=0, vmax=tope)
        ax.grid(False)
        # separación de 2 px color superficie entre celdas
        ax.set_xticks([k - 0.5 for k in range(1, len(clases))], minor=True)
        ax.set_yticks([k - 0.5 for k in range(1, len(clases))], minor=True)
        ax.grid(which="minor", color=SUPERFICIE, linewidth=2)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        for i, fila in enumerate(matriz):
            for j, v in enumerate(fila):
                if v > 0:
                    claro = v / tope > 0.55
                    ax.text(j, i, f"{v:.0f}" if v == int(v) else f"{v:.1f}", ha="center", va="center",
                            fontsize=7, color="#ffffff" if claro else TINTA)
        cortas = [c[:4].capitalize() + "." for c in clases]
        ax.set_xticks(range(len(clases)), cortas, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(clases)), cortas, fontsize=7)
        ax.set_xlabel("Predicha")
        ax.set_ylabel("Real")
        ax.set_title(NOMBRE[modelo], fontsize=9)
    fig.suptitle("E4 · Matrices de confusión de la intención (todo train)", x=0.02, ha="left",
                 fontsize=10, fontweight="bold", color=TINTA)
    fig.tight_layout()
    return _guardar(fig, directorio, "e4_confusion")


def generar_e4(resultados: Path, directorio: Path) -> list[Path]:
    rutas = []
    if (resultados / "e4_curvas_resumen.csv").is_file():
        rutas += figura_e4_curvas(leer(resultados / "e4_curvas_resumen.csv"), directorio)
    if (resultados / "e4_hmm_unk_resumen.csv").is_file():
        rutas += figura_e4_hmm(leer(resultados / "e4_hmm_unk_resumen.csv"), directorio)
    if (resultados / "e4_confusion_resumen.csv").is_file():
        crudas = resultados / "e4_confusion.csv"
        rutas += figura_e4_confusion(leer(resultados / "e4_confusion_resumen.csv"),
                                     leer(crudas) if crudas.is_file() else None, directorio)
    return rutas


# --------------------------------------------------------------------------------------------
# E1
# --------------------------------------------------------------------------------------------

_NIVELES_E1 = [
    ("intencion_ok", "Intención"),
    ("arbol_ok", "Árbol\nexacto"),
    ("formas_logicas_ok", "Formas\nlógicas"),
    ("iptables_ok", "Reglas\niptables"),
    ("acl_ok", "ACL de\nCisco"),
]


def figura_e1(resumen: list[dict], directorio: Path) -> list[Path]:
    """Exactitud por nivel (de menos a más exigente) y conjunto, con IC de Wilson."""
    conjuntos = list(dict.fromkeys(f["conjunto"] for f in resumen))
    fig, ax = plt.subplots(figsize=(ANCHO_COLUMNA * 0.75, 2.8))
    ancho = min(0.7 / max(1, len(conjuntos)), 0.3)
    for i, conjunto in enumerate(conjuntos):
        xs, ys, errores = [], [], [[], []]
        for j, (metrica, _) in enumerate(_NIVELES_E1):
            f = _serie(resumen, metrica, conjunto=conjunto)
            if not f or num(f[0]["n"]) == 0:
                continue
            m, lo, hi = num(f[0]["media"]), num(f[0]["ic_inf"]), num(f[0]["ic_sup"])
            xs.append(j + (i - (len(conjuntos) - 1) / 2) * (ancho + 0.03))
            ys.append(m)
            errores[0].append(m - lo)
            errores[1].append(hi - m)
        ax.bar(xs, ys, width=ancho, color=CATEGORICOS[i], label=conjunto, edgecolor=SUPERFICIE, linewidth=1)
        ax.errorbar(xs, ys, yerr=errores, fmt="none", ecolor=TINTA_2, elinewidth=1, capsize=2.5)
    ax.set_xticks(range(len(_NIVELES_E1)), [e for _, e in _NIVELES_E1], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1.05)
    _porcentaje(ax)
    ax.set_ylabel("Proporción de órdenes correctas")
    ax.set_title("E1 · Exactitud por nivel (IC de Wilson 95 %)")
    if len(conjuntos) > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(conjuntos))
    return _guardar(fig, directorio, "e1_niveles")


def generar_e1(resultados: Path, directorio: Path) -> list[Path]:
    ruta = resultados / "e1_ordenes_resumen.csv"
    return figura_e1(leer(ruta), directorio) if ruta.is_file() else []


# --------------------------------------------------------------------------------------------
# E2
# --------------------------------------------------------------------------------------------

COLOR_CORRECTOR = {"si": CATEGORICOS[0], "no": CATEGORICOS[1]}
NOMBRE_CORRECTOR = {"si": "Con corrector", "no": "Sin corrector"}
NOMBRE_SUAVIZADO = {"laplace": "Laplace", "backoff": "Backoff", "interpolacion": "Interpolación"}


def _banda(ax, filas: list[dict], x_de, color: str, etiqueta: str, recortar=(0.0, 1.0)):
    """Línea de la media con banda del IC 95 % (el IC se recorta al rango posible de la métrica)."""
    filas = sorted(filas, key=x_de)
    x = [x_de(f) for f in filas]
    y = [num(f["media"]) for f in filas]
    lo = [num(f["ic_inf"]) for f in filas]
    hi = [num(f["ic_sup"]) for f in filas]
    lo = [m if math.isnan(v) else v for v, m in zip(lo, y)]
    hi = [m if math.isnan(v) else v for v, m in zip(hi, y)]
    if recortar:
        lo = [max(recortar[0], v) for v in lo]
        hi = [min(recortar[1], v) for v in hi]
    ax.fill_between(x, lo, hi, color=color, alpha=0.12, linewidth=0)
    ax.plot(x, y, color=color, label=etiqueta, marker="o", markersize=5,
            markeredgecolor=SUPERFICIE, markeredgewidth=1.5)


def figura_e2_ruido(resumen: list[dict], directorio: Path) -> list[Path]:
    """Exactitud de la regla y de la intención vs. tasa de ruido, con y sin corrector (dos paneles, mismo eje)."""
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO_COLUMNA, 2.8), sharey=True)
    for ax, (metrica, titulo) in zip(ejes, [("exactitud_regla", "Regla exacta"),
                                            ("exactitud_intencion", "Intención")]):
        for corrector in ("si", "no"):
            filas = _serie(resumen, metrica, corrector=corrector)
            if filas:
                _banda(ax, filas, lambda f: num(f["tasa_ruido"]) * 100, COLOR_CORRECTOR[corrector],
                       NOMBRE_CORRECTOR[corrector])
        ax.set_title(titulo, fontsize=9)
        ax.set_xlabel("Caracteres alterados")
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f} %"))
        ax.set_ylim(0, 1.05)
        _porcentaje(ax)
    ejes[0].set_ylabel("Exactitud")
    handles, labels = ejes[0].get_legend_handles_labels()
    fig.suptitle("E2 · Ruido tipográfico (media e IC 95 %)", x=0.02, ha="left",
                 fontsize=10, fontweight="bold", color=TINTA)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    return _guardar(fig, directorio, "e2_ruido")


def figura_e2_perplejidad(resumen: list[dict], directorio: Path) -> list[Path]:
    """Perplejidad por suavizado (barras) en cada conjunto; menor es mejor."""
    conjuntos = list(dict.fromkeys(f["conjunto"] for f in resumen))
    suavizados = [s for s in NOMBRE_SUAVIZADO if any(f["suavizado"] == s for f in resumen)]
    fig, ax = plt.subplots(figsize=(ANCHO_COLUMNA * 0.62, 2.8))

    if len(conjuntos) == 1:
        conj = conjuntos[0]
        xs, ys, err, colores = [], [], [[], []], []
        for i, suav in enumerate(suavizados):
            f = _serie(resumen, "perplejidad", suavizado=suav, conjunto=conj)
            if not f:
                continue
            m, lo, hi = num(f[0]["media"]), num(f[0]["ic_inf"]), num(f[0]["ic_sup"])
            xs.append(len(xs))
            ys.append(m)
            err[0].append(0 if math.isnan(lo) else m - lo)
            err[1].append(0 if math.isnan(hi) else hi - m)
            colores.append(CATEGORICOS[i])
        ax.bar(xs, ys, width=0.5, color=colores, edgecolor=SUPERFICIE, linewidth=1)
        if any(e > 0 for e in err[0] + err[1]):
            ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor=TINTA_2, elinewidth=1, capsize=2.5)
        for x, y, e in zip(xs, ys, err[1]):
            ax.text(x, y + e + 0.02 * max(ys), f"{y:.2f}".replace(".", ","),
                    ha="center", va="bottom", fontsize=8, color=TINTA_2)
        ax.set_xticks(xs, [NOMBRE_SUAVIZADO[s] for s in suavizados])
        ax.set_xlabel("Suavizado (n = 3)")
        ax.set_title(f"E2 · Perplejidad de los trigramas en {conj}")
    else:
        ancho = min(0.7 / max(1, len(suavizados)), 0.24)
        for i, suav in enumerate(suavizados):
            xs, ys, err = [], [], [[], []]
            for j, conj in enumerate(conjuntos):
                f = _serie(resumen, "perplejidad", suavizado=suav, conjunto=conj)
                if not f:
                    continue
                m, lo, hi = num(f[0]["media"]), num(f[0]["ic_inf"]), num(f[0]["ic_sup"])
                xs.append(j + (i - (len(suavizados) - 1) / 2) * (ancho + 0.03))
                ys.append(m)
                err[0].append(0 if math.isnan(lo) else m - lo)
                err[1].append(0 if math.isnan(hi) else hi - m)
            ax.bar(xs, ys, width=ancho, color=CATEGORICOS[i], label=NOMBRE_SUAVIZADO[suav],
                   edgecolor=SUPERFICIE, linewidth=1)
            if any(e > 0 for e in err[0] + err[1]):
                ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor=TINTA_2, elinewidth=1, capsize=2.5)
            for x, y, e in zip(xs, ys, err[1]):
                ax.text(x, y + e + 0.02 * max(ys), f"{y:.2f}".replace(".", ","),
                        ha="center", va="bottom", fontsize=7.5, color=TINTA_2)
        ax.set_xticks(range(len(conjuntos)), conjuntos)
        ax.set_title("E2 · Perplejidad de los trigramas")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=len(suavizados), fontsize=8, handlelength=1.2)

    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Perplejidad (menor es mejor)")
    ax.margins(y=0.14)
    return _guardar(fig, directorio, "e2_perplejidad")


def generar_e2(resultados: Path, directorio: Path) -> list[Path]:
    rutas = []
    if (resultados / "e2_exactitud_resumen.csv").is_file():
        rutas += figura_e2_ruido(leer(resultados / "e2_exactitud_resumen.csv"), directorio)
    if (resultados / "e2_perplejidad_resumen.csv").is_file():
        rutas += figura_e2_perplejidad(leer(resultados / "e2_perplejidad_resumen.csv"), directorio)
    return rutas


# --------------------------------------------------------------------------------------------
# E3
# --------------------------------------------------------------------------------------------

_METRICAS_E3 = [("top1", "Correcta en el\nprimer lugar"), ("en_k", "Correcta entre\nlos k mejores"),
                ("rango_reciproco", "Rango recíproco\nmedio")]
COLOR_PCFG = {"aprendida": CATEGORICOS[0], "uniforme": CATEGORICOS[1]}
NOMBRE_PCFG = {"aprendida": "PCFG aprendida (MLE)", "uniforme": "Probabilidades uniformes"}


def figura_e3(resumen: list[dict], directorio: Path) -> list[Path]:
    pcfgs = [p for p in NOMBRE_PCFG if any(f["pcfg"] == p for f in resumen)]
    fig, ax = plt.subplots(figsize=(ANCHO_COLUMNA * 0.62, 2.8))
    ancho = 0.3
    for i, pcfg in enumerate(pcfgs):
        xs, ys, err = [], [], [[], []]
        for j, (metrica, _) in enumerate(_METRICAS_E3):
            f = _serie(resumen, metrica, pcfg=pcfg)
            if not f:
                continue
            m, lo, hi = num(f[0]["media"]), num(f[0]["ic_inf"]), num(f[0]["ic_sup"])
            xs.append(j + (i - (len(pcfgs) - 1) / 2) * (ancho + 0.03))
            ys.append(m)
            err[0].append(0 if math.isnan(lo) else m - max(0.0, lo))
            err[1].append(0 if math.isnan(hi) else min(1.0, hi) - m)
        ax.bar(xs, ys, width=ancho, color=COLOR_PCFG[pcfg], label=NOMBRE_PCFG[pcfg],
               edgecolor=SUPERFICIE, linewidth=1)
        ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor=TINTA_2, elinewidth=1, capsize=2.5)
    ax.set_xticks(range(len(_METRICAS_E3)), [e for _, e in _METRICAS_E3], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Proporción / valor medio")
    ax.set_title("E3 · Órdenes ambiguas (media e IC 95 %)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.5)
    return _guardar(fig, directorio, "e3_rango")


def generar_e3(resultados: Path, directorio: Path) -> list[Path]:
    ruta = resultados / "e3_rango_resumen.csv"
    return figura_e3(leer(ruta), directorio) if ruta.is_file() else []


# --------------------------------------------------------------------------------------------
# E5
# --------------------------------------------------------------------------------------------


def pendiente_loglog(xs: list[float], ys: list[float]) -> float:
    """Pendiente por mínimos cuadrados de log(y) contra log(x): el exponente empírico del crecimiento."""
    pares = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if len(pares) < 2:
        return math.nan
    mx = math.fsum(p[0] for p in pares) / len(pares)
    my = math.fsum(p[1] for p in pares) / len(pares)
    sxx = math.fsum((p[0] - mx) ** 2 for p in pares)
    sxy = math.fsum((p[0] - mx) * (p[1] - my) for p in pares)
    return sxy / sxx if sxx else math.nan


def figura_e5(resumen: list[dict], directorio: Path) -> list[Path]:
    """Tiempo vs. n (log-log), una línea por tamaño de gramática, con la referencia de pendiente 3."""
    tamanos = sorted({int(num(f["reglas"])) for f in resumen})[:4]  # tope de 4 series (paleta validada)
    fig, ax = plt.subplots(figsize=(ANCHO_COLUMNA * 0.62, 3.0))
    todos_x, todos_y = [], []
    for i, reglas in enumerate(tamanos):
        filas = [f for f in _serie(resumen, "tiempo_ms") if int(num(f["reglas"])) == reglas]
        filas.sort(key=lambda f: num(f["longitud"]))
        x = [num(f["longitud"]) for f in filas]
        y = [num(f["media"]) for f in filas]
        b = pendiente_loglog(x, y)
        _banda(ax, filas, lambda f: num(f["longitud"]), CATEGORICOS[i], f"|G| = {reglas} reglas · pendiente {b:.2f}".replace(".", ","),
               recortar=None)
        todos_x += x
        todos_y += y
    if todos_x:
        # Recta de referencia de pendiente 3 anclada en el primer punto de la gramática más pequeña
        x0, y0 = todos_x[0], todos_y[0]
        xr = [min(todos_x), max(todos_x)]
        ax.plot(xr, [y0 * (x / x0) ** 3 for x in xr], color=TINTA_TENUE, linewidth=1, linestyle=(0, (4, 3)),
                label="referencia O(n³)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    xs = sorted({num(f["longitud"]) for f in resumen})
    ax.set_xticks(xs, [f"{v:.0f}" for v in xs])
    ax.grid(which="minor", visible=False)
    ax.set_xlabel("Longitud de la orden n (palabras)")
    ax.set_ylabel("Tiempo del CYK (ms)")
    ax.set_title("E5 · Escalabilidad del CYK (media e IC 95 %)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.5)
    return _guardar(fig, directorio, "e5_tiempos")


def generar_e5(resultados: Path, directorio: Path) -> list[Path]:
    ruta = resultados / "e5_tiempos_resumen.csv"
    return figura_e5(leer(ruta), directorio) if ruta.is_file() else []


GENERADORES = {"E1": generar_e1, "E2": generar_e2, "E3": generar_e3, "E4": generar_e4, "E5": generar_e5}


def generar(clave: str, resultados: Path, directorio: Path) -> list[Path]:
    """Genera las figuras de un escenario a partir de sus CSV. [] si aún no tiene figuras definidas."""
    gen = GENERADORES.get(clave.upper())
    if gen is None:
        return []
    with plt.rc_context(ESTILO):
        return gen(Path(resultados), Path(directorio))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Regenera las figuras a partir de los CSV de resumen.")
    p.add_argument("escenarios", nargs="+", help="E1 … E5, o «todos»")
    p.add_argument("--resultados", default=str(RAIZ / "experimentos" / "resultados"))
    p.add_argument("--salida", default=str(RAIZ / "experimentos" / "figuras"))
    args = p.parse_args(argv)
    claves = list(GENERADORES) if args.escenarios == ["todos"] else args.escenarios
    total = 0
    for clave in claves:
        rutas = generar(clave, Path(args.resultados), Path(args.salida))
        for r in rutas:
            print(r)
        total += len(rutas)
    return 0 if total else 1


if __name__ == "__main__":
    sys.exit(main())
