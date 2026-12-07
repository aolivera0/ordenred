# OrdenRed

Traductor probabilístico de órdenes en español a reglas de firewall (iptables y ACL de Cisco).
Proyecto de curso de *Modelos Estocásticos y Simulación en Computación y Comunicaciones* (UNAL),
basado en el capítulo 24 (*Natural Language Processing*) de Russell y Norvig, AIMA 4.ª ed. global.

- Informe: fuentes en [informe/](informe/); el PDF de la entrega es `OrdenRed_informe.pdf`. El diseño y los
  contratos entre módulos están en su sección 3, y los roles en «Integrantes y aportes».

## Requisitos

- Python 3.13
- `pip install -r requirements.txt` (NumPy y matplotlib)
- Para la GUI: `sudo apt install python3-tk`

## Pruebas

Desde esta carpeta:

```bash
python3 -m unittest -v
```

### Con Docker (mismo entorno Linux en cualquier sistema)

Requiere Docker con `docker compose`. La imagen trae Python 3.13 y las versiones exactas de
`requirements.txt`; el código se monta en vivo, así que solo hay que reconstruir si cambia `requirements.txt`.

```bash
docker compose build                     # una vez
docker compose run --rm ordenred         # corre todas las pruebas
docker compose run --rm ordenred python experimentos/e4_clasificacion_etiquetado.py --fixtures --salida experimentos/resultados   # cualquier otro comando
```

El contenedor se borra al terminar (`--rm`): solo sobrevive lo que se escribe dentro del repositorio montado
en `/app` (p. ej. `experimentos/resultados/`); lo que quede en `/tmp` del contenedor se pierde.

En Git Bash (Windows), anteponga `MSYS_NO_PATHCONV=1` a los comandos que pasan rutas absolutas del
contenedor (como `/tmp/e4`); si no, Git Bash las convierte en rutas de Windows y la salida termina dentro del repo.

En Linux, si su usuario no tiene el uid 1000, construya la imagen con su uid para que los archivos creados en
el montaje le pertenezcan: `docker compose build --build-arg UID=$(id -u)`.

## Experimentos e informe

```bash
PYTHONPATH=src python3 experimentos/runner.py --listar                        # estado de E1–E5
PYTHONPATH=src python3 experimentos/runner.py E4 --fixtures --semillas 2 --figuras   # prueba de humo
PYTHONPATH=src python3 experimentos/runner.py todos --semillas 5 --figuras    # corrida del informe
cd informe && latexmk -pdf main.tex                                           # PDF único
python3 informe/empaquetar.py                                                 # .zip de la entrega
```

Protocolos y contrato de cada escenario: [experimentos/PROTOCOLOS.md](experimentos/PROTOCOLOS.md).
Entrega: [informe/ENTREGA.md](informe/ENTREGA.md). Sustentación: [informe/sustentacion/](informe/sustentacion/README.md).

`tests/test_contratos.py` lista en `PENDIENTES` los métodos que aún son *stubs*. Al implementar uno,
**quítelo de la lista**: la prueba falla si un método implementado sigue listado.

## Uso

Todos los comandos se corren desde esta carpeta (en PowerShell: `$env:PYTHONPATH = "src"` en lugar de `PYTHONPATH=src`).

```bash
PYTHONPATH=src python3 -m ordenred.cli entrenar          # entrena NB, RL, HMM y la PCFG con datos/train.jsonl → modelos/
PYTHONPATH=src python3 -m ordenred.cli traducir "bloquea el ssh desde 10.0.0.0/8" --formato ambos --arbol
PYTHONPATH=src python3 -m ordenred.cli lote ordenes.txt --formato iptables
PYTHONPATH=src python3 -m ordenred.gui                    # ventana tkinter
```

Opciones de `traducir` y `lote`: `--formato iptables|acl|ambos`, `--k N`, `--sin-corrector`, `--clasificador nb|rl`,
`--sin-hmm`, `--numero-acl N`, `--modelos RUTA`; solo `traducir`: `--arbol`, `--tiempos`, `--json`.
Códigos de salida: 0 con reglas, 1 sin reglas, 2 opciones inválidas. Manual completo: informe, sección «Manuales».

Mientras algún módulo de otro rol siga siendo *stub*, la CLI y la GUI no fallan: lo dicen en «Advertencias»
(`etapa «tokenizar» omitida: tokenizar (rol 5) aún no implementado`). Para ver el flujo completo con lo que ya
existe (PCFG, CYK, NB, RL y HMM reales, con la mini gramática) y dobles de prueba para los roles 2, 3 y 5:

```bash
PYTHONPATH=src python3 -m tests.demo_fixtures traducir "bloquea el ssh desde 10.0.0.0/8" --arbol
PYTHONPATH=src python3 -m tests.demo_fixtures gui "permite el trafico hacia 192.168.1.10 por el puerto 80"
```

Desde código (lo que usan la CLI, la GUI y los experimentos, contrato C7):

```python
from ordenred.pipeline import Pipeline
r = Pipeline({"k": 5, "estricto": False}).traducir("bloquea el ssh desde 10.0.0.0/8")
r.iptables, r.acl, r.advertencias, r.tiempos_ms
```

`estricto=True` (por omisión) propaga los errores de las etapas, que es lo que espera `experimentos/runner.py`;
`componentes={...}` permite inyectar cualquier pieza (ver el docstring de `pipeline.py`).

Las pruebas de la GUI se saltan sin pantalla; en un servidor Linux: `xvfb-run python3 -m unittest`.
Los diagramas UML están en `diseno/` (`cd diseno && plantuml -tpng *.puml` los regenera).

## Estructura

| Ruta | Contenido | Dueño |
|---|---|---|
| `src/ordenred/tokenizador.py` | M1 · `Token`, `tokenizar` | Rol 5 |
| `src/ordenred/ngramas.py`, `corrector.py` | M2 · n-gramas, suavizado, canal ruidoso | Rol 3 |
| `src/ordenred/clasificadores.py` | M3 · Naive Bayes, regresión logística | Rol 4 |
| `src/ordenred/hmm.py` | M4 · HMM + Viterbi | Rol 4 |
| `src/ordenred/arbol.py`, `pcfg.py`, `cyk.py` | M5/M6 · árbol, PCFG, CYK | Rol 1 |
| `src/ordenred/semantica.py`, `objetos.py`, `generador_reglas.py` | M7/M8 · forma lógica, iptables, ACL | Rol 2 |
| `src/ordenred/corpus.py` | Carga y validación del corpus (C5) | Rol 5 |
| `src/ordenred/pipeline.py`, `entrenamiento.py` | Integración (C7) y entrenamiento de los modelos | Rol 6 |
| `src/ordenred/cli.py`, `gui.py`, `presentacion.py` | Interfaces (la lógica de presentación se prueba sin pantalla) | Rol 6 |
| `src/ordenred/gramatica/` | `reglas.pcfg` (rol 1), `objetos.json` (rol 2) | Roles 1 y 2 |
| `datos/` | Generador de corpus, ruido, `*.jsonl` | Rol 5 |
| `tests/fixtures/` | Mini gramática, mini corpus y resultados esperados del CYK | Roles 1 y 5 |
| `experimentos/` | Runner de E1–E5, resultados y figuras | Rol 7 |
| `diseno/` | Diagramas UML | Rol 6 |
| `informe/` | LaTeX del PDF único y guía de sustentación | Rol 7 |
| `modelos/` | Modelos entrenados (no se versionan) | — |

## Fixtures disponibles desde el primer día

- `tests/fixtures/mini.pcfg`: gramática de 29 reglas en el formato C2, con una ambigüedad de adjunción a propósito.
- `tests/fixtures/mini_corpus.jsonl`: 5 órdenes con árbol, etiquetas, formas lógicas y reglas de oro (C5).
- `tests/fixtures/mini_cyk_esperado.json`: número de árboles y sus probabilidades para cada orden del mini
  corpus, calculados por enumeración exhaustiva. Sirve para probar el CYK y los *k* mejores árboles
  (ojo: la segunda orden tiene empates).
- `tests/fixtures/mini_objetos.json`: servicios y redes con nombre.

## Reglas

Solo stdlib + NumPy (solo arreglos y aritmética) + matplotlib (solo figuras). Todo algoritmo del capítulo
se implementa desde cero y cita la sección del libro en su *docstring*.
