# Ejercicio 9 · Diagrama de componentes y secuencia de una traducción, de memoria

Prepara: rol 6. Tiempo objetivo: 5 minutos (2 para el diagrama de componentes, 3 para la secuencia).

## Enunciado

Sin mirar el código:

1. Dibuje el **diagrama de componentes** de OrdenRed: las interfaces, el `Pipeline`, las 7 etapas en orden y los tres grupos de archivos.
2. Dibuje la **secuencia** de `Pipeline.traducir("bloquea el ssh desde 10.0.0.0/8")`. En cada flecha escriba qué entra y qué sale.
3. Diga qué advertencias aparecen para esta orden y por qué.

Dato: con la mini gramática de prueba (`tests/fixtures/mini.pcfg`), la orden tiene 2 árboles.

## Solución a mano

### 1. Componentes (lo mínimo que debe aparecer)

```
  CLI (cli.py)   GUI (gui.py)   runner E1–E5
        \             |             /
         \            |            /      solo usan  traducir(texto) -> Resultado   (C7)
          v           v           v
                 +-----------+
                 | Pipeline  |-----> modelos/  (nb.json, rl.json, hmm.json, pcfg.pcfg)
                 +-----------+-----> gramatica/ (reglas.pcfg, objetos.json)
                       |
   1 Tokenizador (M1, rol 5)          -> tokens
   2 Corrector (M2, rol 3)            -> tokens corregidos, correcciones
   3 Clasificador NB / RL (M3, rol 4) -> intención y P(intención)
   4 HMM + Viterbi (M4, rol 4)        -> etiquetas de las palabras <UNK>
   5 PCFG + CYK (M5/M6, rol 1)        -> k mejores árboles
   6 Intérprete (M7, rol 2)           -> formas lógicas
   7 Generador de reglas (M8, rol 2)  -> iptables y ACL

  Entrenamiento (cli entrenar): datos/train.jsonl -> modelos/
```

Idea clave: las etapas **no se llaman entre sí**. Solo el `Pipeline` las conoce y junta todo en un `Resultado`.

### 2. Secuencia con la orden de ejemplo

| # | Pipeline llama a | Entra | Sale |
|---|---|---|---|
| 1 | `tokenizar` | `"bloquea el ssh desde 10.0.0.0/8"` | 5 tokens; el último es de tipo CIDR |
| 2 | `Corrector.corregir` | los 5 tokens | los mismos 5 tokens, sin correcciones (no hay errores) |
| — | (el Pipeline) | tokens | terminales: `bloquea el ssh desde <CIDR>` |
| 3 | `Clasificador.predecir` | terminales | BLOQUEAR, con P = 0,966 (Naive Bayes entrenado con `train`) |
| 4 | (el Pipeline) | terminales | ¿hay posiciones fuera del léxico? No, así que **no** se llama al HMM |
| 5 | `ParserCYK.analizar` | terminales, k = 3, tokens | 2 árboles, ordenados por log P |
| 6 | `Interprete.interpretar` | el mejor árbol | `BLOQUEAR, tcp, origen 10.0.0.0/8, puerto destino 22` |
| 7 | `a_iptables` y `a_acl_cisco` | la forma lógica | `iptables -A INPUT -s 10.0.0.0/8 -p tcp --dport 22 -j DROP` y `access-list 101 deny tcp 10.0.0.0 0.255.255.255 any eq 22` |

Cada paso guarda su tiempo en `tiempos_ms`.

### 3. Advertencias de esta orden

Solo una: **orden ambigua**. «desde 10.0.0.0/8» se puede pegar a dos sitios:

- **Árbol 1:** a la acción, `SV -> SV SP` (bloquear lo que venga desde esa red).
- **Árbol 2:** al sintagma «el ssh», `SN -> SN SP`.

Con la gramática inicial (`mini.pcfg`), la probabilidad de cada árbol es el producto de sus reglas.

Árbol 1:

- P1 = 1,0 · 0,4 · 0,6 · 0,5 · 0,6 · 0,6 · 0,3 · 0,5 · 0,4 · 1,0 · 0,15 · 0,5
- P1 = **0,0001944**
- Reglas, en orden: S→SV, SV→SV SP, SV→VACC SN, VACC→bloquea, SN→DET NUC, DET→el, NUC→SERV, SERV→ssh, SP→PORIG SN, PORIG→desde, SN→DIR, DIR→`<CIDR>`.

Árbol 2:

- P2 = 1,0 · 0,6 · 0,5 · 0,1 · 0,6 · 0,6 · 0,3 · 0,5 · 0,4 · 1,0 · 0,15 · 0,5
- P2 = **0,0000486**
- Cambia SV→SV SP (0,4) por SN→SN SP (0,1). Por eso P2 = P1 · 0,1 / 0,4 = P1 / 4.

Parte del mejor:

- P1 / (P1 + P2) = 0,0001944 / 0,000243 = **0,80**
- Con esta gramática la advertencia diría «concentra el 80.0 %». Con la gramática y la PCFG aprendida del sistema final el cociente es mucho mayor (ejercicio 7).

Las otras advertencias no salen, por tres razones:

- No hay palabras desconocidas.
- Sí hay árbol.
- La acción del árbol (BLOQUEAR) coincide con la del clasificador.

## Verificación

Los números a mano con `mini.pcfg` los comprueba una prueba:

```bash
python3 -m unittest tests.test_pipeline -v      # test_pcfg_inicial_reproduce_el_fixture_del_cyk: 0,0001944 y 4,86e-05
```

El sistema final (gramática `reglas.pcfg`, PCFG aprendida y modelos entrenados con `python3 -m ordenred.cli entrenar`) hace la misma secuencia con otros números:

```bash
PYTHONPATH=src python3 -m ordenred.cli traducir "bloquea el ssh desde 10.0.0.0/8" --tiempos
```

Salida real (6 de diciembre de 2026, tiempos de esa ejecución):

```text
Orden: bloquea el ssh desde 10.0.0.0/8
Tokens: bloquea  el  ssh  desde  10.0.0.0/8<CIDR>
Intención: BLOQUEAR  (P: BLOQUEAR 0.966, PERMITIR 0.011, RECHAZAR 0.011)
Árboles: 2; mejor log P = -15.6888 (P = 1.536e-07)
Forma lógica:
  Bloquear(x) ∧ Origen(x, 10.0.0.0/8) ∧ Puerto(x, 22) ∧ Proto(x, tcp)
iptables:
  iptables -A INPUT -s 10.0.0.0/8 -p tcp --dport 22 -j DROP
ACL Cisco:
  access-list 101 deny tcp 10.0.0.0 0.255.255.255 any eq 22
Advertencias:
  - orden ambigua: la gramática le da al menos 2 árboles; se usa el más probable, que concentra el 100.0 % de la probabilidad de los 2 mostrados
Tiempos (ms): tokenizar 0.09, corregir 0.02, clasificar 0.09, analizar 0.31, interpretar 0.19, generar 0.05
```

No aparece la etapa *etiquetar* porque no hay palabras fuera del léxico. El CYK (*analizar*) es la etapa más lenta y aun así tarda menos de medio milisegundo. Cuando hay una palabra mal escrita, *corregir* sube a unos 1–3 ms, porque busca candidatos en el vocabulario.

## Preguntas probables

- **¿Por qué la CLI, la GUI y los experimentos no llaman directamente al CYK?**
  - Porque solo dependen de C7 (`Pipeline` y `Resultado`).
  - Así cada rol pudo programar en paralelo contra los contratos, y un módulo se puede cambiar por dentro sin tocar las interfaces.
- **¿Qué pasa con una palabra que no está en la gramática, por ejemplo «proxy»?**
  - El corrector no encuentra candidatos cercanos y la deja igual.
  - El Pipeline ve que no está en el léxico de la PCFG y le pide al HMM una etiqueta para esa posición.
  - El HMM decodifica la oración completa con Viterbi, porque el contexto ayuda, y la etiqueta queda restringida a categorías que producen palabras.
  - En «bloquea el tráfico al proxy 10.0.0.5 …» sale NHOST, y el CYK pone ese preterminal con log P = 0 (P = 1). Se avisa con «palabras fuera del léxico etiquetadas por el HMM».
- **¿Por qué el CYK recibe los terminales y también los tokens?**
  - Los terminales (`<CIDR>`) son lo que ve la gramática.
  - Los tokens llevan la IP real (10.0.0.0/8), que el intérprete necesita para armar la regla.
- **Si el clasificador dice PERMITIR y el árbol BLOQUEAR, ¿qué regla sale?**
  - La del árbol, porque es la única que trae direcciones y puertos.
  - Se agrega la advertencia «intención y árbol no coinciden».
- **¿Qué pasa si un módulo falla?**
  - En la CLI y la GUI (modo no estricto) la etapa se omite y se avisa con el rol dueño.
  - En los experimentos (modo estricto) el error se propaga, para no medir resultados falsos.
