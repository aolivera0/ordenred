"""Interfaz gráfica con tkinter. Dueño: rol 6.

Requiere el paquete del sistema: sudo apt install python3-tk   (en Windows y macOS ya viene con Python)
tkinter se importa dentro de las funciones para que el resto del paquete funcione sin él.

    PYTHONPATH=src python -m ordenred.gui

Contenido: campo de orden, botón «Traducir», opciones (k, clasificador, corrector), correcciones
resaltadas, barras de P(intención), árbol dibujado en un Canvas con la probabilidad de cada subárbol,
una pestaña por cada uno de los k mejores árboles, formas lógicas, iptables y ACL con botón «Copiar»,
panel de advertencias y tiempos por etapa.

Toda la lógica que no es dibujo (disposición del árbol, barras, resaltado) está en `presentacion.py` y se
prueba sin pantalla; esta vista solo la pinta. La GUI solo usa `Pipeline` y `Resultado` (C7).
"""
from __future__ import annotations

from typing import Callable

from .presentacion import (
    a_pixeles,
    barras_intencion,
    disponer_arbol,
    formato_prob,
    segmentos_correcciones,
    texto_formas_logicas,
)

FUENTE = ("TkDefaultFont", 10)
FUENTE_MONO = ("TkFixedFont", 10)
FUENTE_NODO = ("TkDefaultFont", 10, "bold")
ALTO_BARRA = 17  # píxeles por intención en el gráfico de barras


def tamano_ventana(ancho_pantalla: int, alto_pantalla: int) -> str:
    """Geometría inicial: 1280 × 840 si cabe; si no, lo que deja la pantalla sin barras del sistema."""
    ancho = max(900, min(1280, ancho_pantalla - 40))
    alto = max(560, min(840, alto_pantalla - 110))
    return f"{ancho}x{alto}"


def fabrica_por_omision(config: dict):
    from .pipeline import Pipeline

    return Pipeline({**config, "estricto": False})


class AplicacionOrdenRed:
    """Ventana principal. `fabrica_pipeline(config)` crea el Pipeline (se puede inyectar en pruebas y demos)."""

    def __init__(self, raiz, fabrica_pipeline: Callable[[dict], object] = fabrica_por_omision) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.raiz = raiz
        self.fabrica = fabrica_pipeline
        self._pipelines: dict[tuple, object] = {}
        self.resultado = None
        raiz.title("OrdenRed · órdenes en español → reglas de firewall")
        raiz.geometry(tamano_ventana(raiz.winfo_screenwidth(), raiz.winfo_screenheight()))
        raiz.minsize(900, 560)

        # --- Fila superior: orden y opciones ---------------------------------------------------------
        arriba = ttk.Frame(raiz, padding=8)
        arriba.pack(fill="x")
        ttk.Label(arriba, text="Orden:").pack(side="left")
        self.var_orden = tk.StringVar()
        self.entrada = ttk.Entry(arriba, textvariable=self.var_orden, width=70, font=FUENTE)
        self.entrada.pack(side="left", fill="x", expand=True, padx=6)
        self.entrada.bind("<Return>", lambda _e: self.traducir())
        self.boton = ttk.Button(arriba, text="Traducir", command=self.traducir)
        self.boton.pack(side="left")

        opciones = ttk.Frame(raiz, padding=(8, 0))
        opciones.pack(fill="x")
        ttk.Label(opciones, text="k árboles:").pack(side="left")
        self.var_k = tk.IntVar(value=3)
        ttk.Spinbox(opciones, from_=1, to=10, width=4, textvariable=self.var_k).pack(side="left", padx=(2, 12))
        ttk.Label(opciones, text="Clasificador:").pack(side="left")
        self.var_clasificador = tk.StringVar(value="nb")
        ttk.Combobox(opciones, values=("nb", "rl"), width=4, state="readonly",
                     textvariable=self.var_clasificador).pack(side="left", padx=(2, 12))
        self.var_corrector = tk.BooleanVar(value=True)
        ttk.Checkbutton(opciones, text="Corregir ortografía", variable=self.var_corrector).pack(side="left")
        self.var_hmm = tk.BooleanVar(value=True)
        ttk.Checkbutton(opciones, text="HMM para palabras desconocidas", variable=self.var_hmm).pack(side="left", padx=8)

        # La barra de estado se empaqueta antes que el cuerpo para que nunca quede fuera de la ventana.
        self.var_estado = tk.StringVar(value="Escriba una orden y pulse «Traducir» (o Enter).")
        ttk.Label(raiz, textvariable=self.var_estado, relief="sunken", anchor="w", padding=4).pack(
            side="bottom", fill="x")

        cuerpo = ttk.PanedWindow(raiz, orient="horizontal")
        cuerpo.pack(fill="both", expand=True, padx=8, pady=8)
        izquierda = ttk.Frame(cuerpo)
        derecha = ttk.Frame(cuerpo)
        cuerpo.add(izquierda, weight=2)
        cuerpo.add(derecha, weight=3)

        # --- Izquierda: tokens/correcciones, intención, formas lógicas, reglas -----------------------
        ttk.Label(izquierda, text="Orden analizada (correcciones resaltadas)").pack(anchor="w")
        self.txt_tokens = tk.Text(izquierda, height=2, wrap="word", font=FUENTE)
        self.txt_tokens.tag_configure("corregida", underline=True, font=FUENTE_NODO, background="#dddddd")
        self.txt_tokens.tag_configure("especial", foreground="#444444", font=FUENTE_MONO)
        self.txt_tokens.pack(fill="x")

        ttk.Label(izquierda, text="P(intención | orden)").pack(anchor="w", pady=(8, 0))
        self.cv_barras = tk.Canvas(izquierda, height=7 * ALTO_BARRA + 10, background="white", highlightthickness=1,
                                   highlightbackground="#999999")
        self.cv_barras.pack(fill="x")

        self.txt_fl = self._bloque_copiable(izquierda, "Formas lógicas", 3)
        self.txt_ipt = self._bloque_copiable(izquierda, "iptables", 2)
        self.txt_acl = self._bloque_copiable(izquierda, "ACL extendida de Cisco", 2)

        # Las advertencias ocupan el espacio que sobre y tienen barra de desplazamiento: en una pantalla
        # baja (p. ej. 1366 × 768) siguen visibles y se pueden leer completas.
        ttk.Label(izquierda, text="Advertencias").pack(anchor="w", pady=(8, 0))
        self.txt_adv = self._texto_con_barra(izquierda, 3, FUENTE, fill="both", expand=True)
        self.txt_adv.configure(foreground="#202020")

        # --- Derecha: pestañas con los k mejores árboles ------------------------------------------------
        ttk.Label(derecha, text="Árboles sintácticos (k mejores, del más probable al menos)").pack(anchor="w")
        self.pestanas = ttk.Notebook(derecha)
        self.pestanas.pack(fill="both", expand=True)

        self.entrada.focus_set()

    # ------------------------------------------------------------------ construcción de bloques

    def _bloque_copiable(self, padre, titulo: str, alto: int):
        tk, ttk = self.tk, self.ttk
        marco = ttk.Frame(padre)
        marco.pack(fill="x", pady=(8, 0))
        ttk.Label(marco, text=titulo).pack(side="left")
        texto = self._texto_con_barra(padre, alto, FUENTE_MONO, fill="x")
        ttk.Button(marco, text="Copiar", command=lambda: self.copiar(texto)).pack(side="right")
        return texto

    def _texto_con_barra(self, padre, alto: int, fuente, **empaque):
        """Text con barra vertical: si hay más líneas de las que caben (varias reglas), se desplaza."""
        tk, ttk = self.tk, self.ttk
        marco = ttk.Frame(padre)
        marco.pack(**empaque)
        texto = tk.Text(marco, height=alto, wrap="word", font=fuente)
        barra = ttk.Scrollbar(marco, orient="vertical", command=texto.yview)
        texto.configure(yscrollcommand=barra.set)
        barra.pack(side="right", fill="y")
        texto.pack(side="left", fill="both", expand=True)
        return texto

    def copiar(self, texto) -> None:
        contenido = texto.get("1.0", "end").strip()
        self.raiz.clipboard_clear()
        self.raiz.clipboard_append(contenido)
        self.var_estado.set("Copiado al portapapeles." if contenido else "No hay nada que copiar.")

    # ------------------------------------------------------------------ acciones

    def config_actual(self) -> dict:
        try:
            k = max(1, int(self.var_k.get()))
        except (ValueError, self.tk.TclError):
            k = 3
        return {
            "k": k,
            "clasificador": self.var_clasificador.get(),
            "usar_corrector": bool(self.var_corrector.get()),
            "usar_hmm": bool(self.var_hmm.get()),
            "estricto": False,
        }

    def traducir(self) -> None:
        orden = self.var_orden.get().strip()
        if not orden:
            self.var_estado.set("Escriba una orden primero.")
            return
        config = self.config_actual()
        clave = tuple(sorted(config.items()))
        try:
            if clave not in self._pipelines:
                self._pipelines[clave] = self.fabrica(config)
            self.resultado = self._pipelines[clave].traducir(orden)
        except Exception as e:  # la GUI nunca debe cerrarse por un error de un módulo
            self.var_estado.set(f"Error: {type(e).__name__}: {e}")
            return
        self.mostrar(self.resultado)

    # ------------------------------------------------------------------ pintar el Resultado

    @staticmethod
    def _poner(texto, lineas: list[str]) -> None:
        texto.configure(state="normal")
        texto.delete("1.0", "end")
        texto.insert("1.0", "\n".join(lineas))
        texto.configure(state="disabled")

    def mostrar(self, r) -> None:
        # Tokens con correcciones resaltadas
        t = self.txt_tokens
        t.configure(state="normal")
        t.delete("1.0", "end")
        for (texto, original), token in zip(segmentos_correcciones(r.tokens, r.correcciones), r.tokens):
            if original is not None:
                t.insert("end", texto, "corregida")
                t.insert("end", f" (antes: {original})")
            elif token.tipo != "PALABRA":
                t.insert("end", f"{texto}<{token.tipo}>", "especial")
            else:
                t.insert("end", texto)
            t.insert("end", "  ")
        t.configure(state="disabled")

        self._dibujar_barras(r.prob_intencion, r.intencion)
        self._poner(self.txt_fl, texto_formas_logicas(r.formas_logicas))
        self._poner(self.txt_ipt, r.iptables)
        self._poner(self.txt_acl, r.acl)
        self._poner(self.txt_adv, [f"• {a}" for a in r.advertencias] or ["(ninguna)"])

        for pestana in self.pestanas.tabs():
            self.pestanas.forget(pestana)
        for i, arbol in enumerate(r.arboles, 1):
            self._pestana_arbol(i, arbol)
        if not r.arboles:
            vacio = self.ttk.Frame(self.pestanas)
            self.ttk.Label(vacio, text="Sin árbol: vea las advertencias.").pack(padx=20, pady=20)
            self.pestanas.add(vacio, text="Sin análisis")

        total = sum(r.tiempos_ms.values())
        detalle = ", ".join(f"{e} {ms:.2f}" for e, ms in r.tiempos_ms.items())
        self.var_estado.set(f"Tiempo total {total:.2f} ms ({detalle})" if r.tiempos_ms else "Sin etapas ejecutadas.")

    def _dibujar_barras(self, prob: dict[str, float], ganadora: str | None) -> None:
        cv = self.cv_barras
        cv.delete("all")
        if not prob:
            cv.create_text(10, 20, anchor="w", text="(sin clasificación)", font=FUENTE)
            return
        filas = barras_intencion(prob, largo_max=220)
        cv.configure(height=max(40, ALTO_BARRA * len(filas) + 10))
        for j, (clase, p, largo) in enumerate(filas):
            y = 6 + ALTO_BARRA * j
            relleno = "#333333" if clase == ganadora else "#aaaaaa"
            cv.create_text(8, y + 6, anchor="w", text=clase, font=FUENTE)
            cv.create_rectangle(100, y, 100 + largo, y + 12, fill=relleno, outline="black")
            cv.create_text(100 + largo + 6, y + 6, anchor="w", text=f"{p:.3f}", font=FUENTE)

    def _pestana_arbol(self, i: int, arbol) -> None:
        tk, ttk = self.tk, self.ttk
        marco = ttk.Frame(self.pestanas)
        cv = tk.Canvas(marco, background="white")
        barra_x = ttk.Scrollbar(marco, orient="horizontal", command=cv.xview)
        barra_y = ttk.Scrollbar(marco, orient="vertical", command=cv.yview)
        cv.configure(xscrollcommand=barra_x.set, yscrollcommand=barra_y.set)
        barra_y.pack(side="right", fill="y")
        barra_x.pack(side="bottom", fill="x")
        cv.pack(fill="both", expand=True)
        hojas = sum(1 for n in disponer_arbol(arbol) if n.es_palabra)
        disponible = max(self.pestanas.winfo_width(), 600) - 80
        dibujar_arbol(cv, arbol, ancho_columna=max(56, min(110, disponible // max(1, hojas))))
        self.pestanas.add(marco, text=f"Árbol {i} · P = {formato_prob(arbol.logprob)}")


def dibujar_arbol(cv, arbol, ancho_columna: int = 96, alto_fila: int = 58) -> tuple[int, int]:
    """Dibuja `arbol` en el Canvas `cv` (blanco y negro) y devuelve el tamaño del dibujo."""
    nodos = disponer_arbol(arbol)
    pos, (ancho, alto) = a_pixeles(nodos, ancho_columna, alto_fila)
    for n in nodos:
        if n.padre is not None:
            (x0, y0), (x1, y1) = pos[n.padre], pos[n.id]
            cv.create_line(x0, y0 + 16, x1, y1 - 10, fill="#555555")
    for n in nodos:
        x, y = pos[n.id]
        if n.es_palabra:
            cv.create_text(x, y, text=n.texto, font=FUENTE_MONO, fill="black")
        else:
            cv.create_text(x, y - 2, text=n.texto, font=FUENTE_NODO, fill="black")
            cv.create_text(x, y + 11, text=n.detalle, font=("TkDefaultFont", 8), fill="#444444")
    cv.configure(scrollregion=(0, 0, ancho + 40, alto + 20))
    return ancho, alto


def main(fabrica_pipeline: Callable[[dict], object] | None = None, orden_inicial: str | None = None) -> None:
    import tkinter

    raiz = tkinter.Tk()
    app = AplicacionOrdenRed(raiz, fabrica_pipeline or fabrica_por_omision)
    if orden_inicial:
        app.var_orden.set(orden_inicial)
        raiz.after(100, app.traducir)
    raiz.mainloop()


if __name__ == "__main__":
    main()
