# Protocolos de los escenarios E1–E5

Dueño: rol 7. **Los revisan los dueños de cada módulo** (rol 6 → E1, rol 3 → E2, rol 1 → E3 y E5, rol 4 → E4):
comente en el PR o edite directamente la sección de su escenario.

Cada protocolo fija **antes de correr**:
- la hipótesis;
- las variables;
- las métricas;
- la configuración;
- las figuras.

Así el análisis del informe contrasta con lo que se esperaba y no se ajusta a lo que salió.

## Reglas comunes

- **Semillas.**
  - Cada escenario estocástico se corre con las semillas 0–4 (`--semillas 5`).
  - Se reporta la media y el intervalo de confianza del 95 % de la t de Student: x̄ ± t₀.₉₇₅,ₙ₋₁ · s/√n (`experimentos/estadistica.py`).
  - Con 5 semillas, t₀.₉₇₅,₄ = 2,776.
  - Lo que se varía con la semilla se dice en cada escenario (submuestra, inicialización, ruido).
- **Escenarios deterministas (E1).**
  - Repetir con semillas da la misma cifra, así que se corre una vez.
  - Se reporta la proporción con el intervalo de Wilson del 95 %, que no se sale de [0, 1] y se comporta bien cerca de 100 %.
- **Datos.**
  - El rol 5 fija las divisiones con la semilla 2026: `train` 70 %, `dev` 15 %, `test` 15 %, más `humano` (solo prueba).
  - Ningún escenario entrena con `dev`, `test` ni `humano`.
  - Los hiperparámetros se eligen en `dev`, y `test` se usa una sola vez, con el código congelado.
- **Código congelado.** Los números del informe salen del commit etiquetado `experimentos-v1`; se anota su hash en el informe.
- **Cómo se corre.** Desde la raíz del repositorio:
  ```
  PYTHONPATH=src python3 experimentos/runner.py todos --semillas 5 --figuras
  ```
  - Escribe los CSV crudos y de resumen en `experimentos/resultados/` y las figuras (PDF + PNG) en `experimentos/figuras/`.
  - `--fixtures` corre lo mismo sobre el mini corpus, como prueba de humo.
- **Contrato de un escenario.**
  - Archivo: `experimentos/eN_<nombre>.py`.
  - Debe exponer `correr(semilla: int, opciones: dict) -> list[dict]`, que devuelve filas planas.
  - Cada fila lleva la columna `"tabla"` con las columnas indicadas abajo.
  - Las columnas de grupo no pueden llamarse `metrica`, `n`, `media`, `desv`, `ic_inf` ni `ic_sup`: son las del resumen.
  - `opciones["fixtures"]` es `True` en la prueba de humo; con ese valor debe usar solo `tests/fixtures/`.
  - Si faltan datos o código de otro rol, lanza `FileNotFoundError`, `NotImplementedError` o `RuntimeError`. El runner lo informa como «pendiente» sin romper los demás escenarios.
  - `runner.py` ya registra las tablas y `figuras.py` ya dibuja las figuras: el dueño solo escribe `correr`.

---

## E1 · Órdenes limpias dentro de la gramática

**Pregunta.** ¿Qué tan bien traduce el sistema completo una orden bien escrita, y en qué etapa falla cuando falla?

**Hipótesis.**
- *H1a.* En `test` (sintético, dentro de la gramática), intención ≥ 95 %, árbol exacto ≥ 90 % y reglas iptables/ACL exactas ≥ 90 %.
- *H1b.* Las métricas forman una escalera decreciente: intención ≥ formas lógicas ≥ iptables ≈ ACL. Árbol exacto puede quedar por debajo de formas lógicas, porque dos árboles distintos pueden dar la misma forma lógica.
- *H1c.* En `humano` todo baja, sobre todo por órdenes sin análisis (fuera de cobertura). La caída sale de `sin_analisis` y no de errores de las etapas posteriores.

**Variables.**
- Independiente: conjunto (`test`, `humano`).
- Fijas:
  - `CONFIG_POR_OMISION` del pipeline (corrector activo, k = 5, regla por omisión `-A INPUT`);
  - modelos entrenados con `train`.

**Métricas** (`experimentos/metricas.py`, por orden y luego proporción):

| Columna | Acierto si |
|---|---|
| `intencion_ok` | la clase de NB/RL coincide con `intencion` |
| `arbol_ok` | `a_corchetes(mejor árbol)` es idéntico a `arbol` (vacío si la orden no tiene árbol de oro) |
| `formas_logicas_ok` | multiconjunto de formas lógicas igual al de oro |
| `iptables_ok`, `acl_ok` | lista de reglas idéntica y en el mismo orden |
| `sin_analisis` | el CYK no devolvió ningún árbol |

**Configuración.**
- Determinista: se corre una vez y se reporta el IC de Wilson.
- Una orden que lanza una excepción cuenta como fallo en todo; su mensaje queda en la columna `error`.

**Salidas.**
- `e1_ordenes.csv`: una fila por orden.
- `e1_ordenes_resumen.csv`.
- Figura `e1_niveles`: barras por nivel y conjunto, con bigotes de Wilson.
- Tabla del informe: las 5 órdenes de `humano` con fallo más ilustrativo y en qué etapa fallan.

**Lo revisa:** rol 6.

---

## E2 · Ruido tipográfico

**Pregunta.** ¿Cuánto se degrada el sistema con errores de tecleo y cuánto recupera el corrector de canal ruidoso? ¿Qué suavizado modela mejor el lenguaje de las órdenes?

**Hipótesis.**
- *H2a.* Sin corrector, la exactitud de la regla cae rápido con la tasa de ruido. Una sola palabra clave dañada («bloqea») deja la orden sin análisis.
- *H2b.* Con corrector se recupera la mayor parte con ruido bajo (5–10 %). La ventaja se reduce con 20 %, cuando hay varias ediciones por palabra y el candidato a distancia 1–2 deja de existir.
- *H2c.* Perplejidad en `test`: interpolación ≤ backoff < Laplace. Laplace reparte demasiada masa entre trigramas no vistos (§24.1).
- *H2d.* En `humano` la brecha entre suavizados crece, porque hay más n-gramas no vistos.

**Variables.**
- Independientes:
  - tasa de ruido ∈ {0, 5, 10, 15, 20} % de caracteres;
  - corrector ∈ {sí, no};
  - suavizado ∈ {laplace, backoff, interpolacion}.
- La semilla controla dónde y cómo se inyecta el ruido (sustitución, omisión, transposición) sobre `test`.
- Fijo: n = 3 para los n-gramas de palabras. Los pesos λ de la interpolación se eligen en `dev`.

**Contrato** (`experimentos/e2_ruido.py`, dueño: rol 3):

| Tabla | Columnas por fila | Factores | Métricas |
|---|---|---|---|
| `exactitud` | `tasa_ruido` (0–0.2), `corrector` ("si"/"no"), `semilla`, `n`, `exactitud_intencion`, `exactitud_regla` | `tasa_ruido`, `corrector` | `exactitud_intencion`, `exactitud_regla` |
| `perplejidad` | `suavizado`, `conjunto` ("test"/"humano"), `semilla`, `perplejidad` | `suavizado`, `conjunto` | `perplejidad` |

La perplejidad no depende de la semilla salvo que el modelo se entrene con una submuestra. Si es determinista, devuélvala solo con la semilla 0: el IC queda vacío y se reporta el valor.

**Salidas.**
- Figura `e2_ruido`: exactitud de la regla vs. tasa de ruido, con y sin corrector, con banda del IC.
- Figura `e2_perplejidad`: barras por suavizado y conjunto.

**Lo revisa:** rol 3.

---

## E3 · Ambigüedad estructural

**Pregunta.**
- ¿Las probabilidades aprendidas del *treebank* eligen la lectura correcta cuando la gramática da varias?
- ¿Qué tan abajo queda la correcta en los *k* mejores?

**Hipótesis.**
- *H3a.* PCFG aprendida (MLE con suavizado, §24.2): top-1 claramente mayor que con probabilidades uniformes. Con la uniforme, el top-1 queda cerca de 1/(número de árboles), porque los empates se rompen sin información.
- *H3b.* Con la aprendida, la lectura correcta está casi siempre entre las 2 primeras: el rango recíproco medio es cercano a 1.
- *H3c.* Los errores que quedan son adjunciones que el corpus no distingue («desde la red de invitados por el puerto 80»), es decir, dependen del léxico y no de la estructura. Esta es la limitación de independencia de contexto de la PCFG (§24.2.1).

**Variables.**
- Independiente: PCFG ∈ {aprendida, uniforme}.
- La semilla controla una remuestra *bootstrap* de `train` para estimar la PCFG aprendida. Así el IC refleja la variabilidad por los datos.
- Fijo: k = 10.
- Datos: el subconjunto `ambigua = true` de `test`.

**Contrato** (`experimentos/e3_ambiguedad.py`, dueño: rol 1):

| Tabla | Columnas por fila | Factores | Métricas |
|---|---|---|---|
| `rango` | `pcfg` ("aprendida"/"uniforme"), `semilla`, `id`, `n_arboles`, `rango` (1…k o vacío si no está en los k mejores), `top1` (bool), `en_k` (bool), `rango_reciproco` (1/rango o 0) | `pcfg` | `top1`, `en_k`, `rango_reciproco` |

El runner resume por semilla: primero promedia las órdenes dentro de cada semilla y luego calcula el IC entre semillas.

**Salidas.**
- Figura `e3_rango`: barras de top-1, en-k y rango recíproco medio por PCFG, con IC.
- Ejemplo trabajado para el informe y la sustentación: una orden ambigua con sus dos árboles y sus probabilidades, calculadas a mano.

**Lo revisa:** rol 1.

---

## E4 · Tamaño de entrenamiento y palabras desconocidas

Ya implementado por el rol 4 (`experimentos/e4_clasificacion_etiquetado.py`). Su *docstring* trae el protocolo completo; aquí va el resumen.

**Hipótesis.**
- *H4a.* Con poco `train` (10–25 %), Naive Bayes ≥ regresión logística; con todo `train`, la RL lo alcanza o lo supera (generativo vs. discriminativo, §24.1.6).
- *H4b.* En palabras desconocidas: etiqueta más frecuente < firma de la palabra < HMM + Viterbi. Lo que el HMM gana sobre la firma es el aporte del contexto, es decir, de las transiciones.

**Variables.**
- Fracción de `train` ∈ {10, 25, 50, 100} %, con submuestras anidadas por semilla.
- Condición ∈ {completo, retenido}: el retenido saca el 10 % del vocabulario de `train`.
- Evaluación sobre `dev`.

**Salidas.**
- Figura `e4_curvas`: curvas de aprendizaje con banda del IC.
- Figura `e4_hmm_desconocidas`: barras de HMM frente a las dos bases.
- Figura `e4_confusion`: matrices de confusión de NB y RL, idénticas entre semillas.

**Lo revisa:** rol 4.

---

## E5 · Escalabilidad del CYK

**Pregunta.** ¿El tiempo del CYK crece como O(n³·|G|) (§24.2.1)?

**Hipótesis.**
- *H5a.* Con la gramática fija, la pendiente de log(tiempo) contra log(n) está cerca de 3. Con n pequeño (≤ 10) puede salir menor, porque dominan los costos fijos: la tokenización y la creación de la tabla.
- *H5b.* Con n fijo, el tiempo crece aproximadamente lineal con el número de reglas binarias |G|: pendiente log-log ≈ 1.
- *H5c.* La poda a los k mejores multiplica el tiempo por un factor que depende de k, pero no cambia la pendiente en n.

**Variables.**
- n ∈ {4, 8, 12, 16, 24, 32} palabras. Las órdenes largas se generan encadenando complementos («desde…», «hacia…», «por…»).
- |G|: la gramática real más gramáticas ampliadas con 2×, 4× y 8× reglas binarias de relleno (no terminales nuevos que nunca derivan la oración, así no cambian el resultado).
- La semilla controla qué oraciones se generan.
- Cada medición es la mediana de 5 repeticiones con `time.perf_counter`, tras una corrida de calentamiento.

**Contrato** (`experimentos/e5_escalabilidad.py`, dueño: rol 1):

| Tabla | Columnas por fila | Factores | Métricas |
|---|---|---|---|
| `tiempos` | `longitud` (n), `reglas` (número de reglas binarias), `semilla`, `tiempo_ms` | `longitud`, `reglas` | `tiempo_ms` |

**Salidas.**
- Figura `e5_tiempos`: tiempo vs. n en escala log-log, una línea por tamaño de gramática.
  - Lleva una recta de referencia de pendiente 3.
  - La pendiente ajustada por mínimos cuadrados de cada línea va en la leyenda.
- La tabla del informe agrega la pendiente en |G|.
- Se anota la máquina, la versión de Python y que la medición es de un solo hilo.

**Lo revisa:** rol 1.

---

## Pendientes y quién los desbloquea (5-dic-2026)

| Escenario | Estado | Falta |
|---|---|---|
| E1 | runner + métricas + figura listos | `Pipeline.traducir` (rol 6); `test.jsonl` y `humano.jsonl` (rol 5) |
| E2 | protocolo + figuras listos | `e2_ruido.py`, `ModeloNGramas`, `Corrector` (rol 3) |
| E3 | **corre con `--fixtures`** (`e3_ambiguedad.py`, `reglas.pcfg`) | `train.jsonl` y `test.jsonl` con `ambigua` (generador del rol 5) |
| E4 | corre con `--fixtures`; `tokenizar` ya está | `train.jsonl` y `dev.jsonl` (generador del rol 5) |
| E5 | **corre completo** con `reglas.pcfg` | nada; congelar la máquina de medición |
