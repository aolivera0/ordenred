# Ejercicio 5 · Tabla de Viterbi 3 × 3

**Prepara:** Rol 4 (Mateo Herrera Muñoz); borrador del rol 7, para revisión · **Tiempo objetivo a mano:** 10 min  
**Módulo:** `src/ordenred/hmm.py` (M4, contrato C6; AIMA 4.ª ed., §24.1.6)

---

## 1. Enunciado

La orden `veta ssh desde` tiene una palabra que el léxico no conoce: `veta`. El HMM la observa por su **firma**, `<UNK-a>` (termina en «a»). Hay tres etiquetas: VACC (verbo de acción), SERV (servicio) y PORIG (preposición de origen). Para simplificar, el modelo no tiene estado FIN.

Probabilidades iniciales π:

| VACC | SERV | PORIG |
|---|---|---|
| 0,8 | 0,1 | 0,1 |

Transiciones A (fila = etiqueta anterior, columna = siguiente):

| desde \ hacia | VACC | SERV | PORIG |
|---|---|---|---|
| VACC | 0,1 | 0,8 | 0,1 |
| SERV | 0,1 | 0,2 | 0,7 |
| PORIG | 0,1 | 0,8 | 0,1 |

Emisiones B (solo las tres observaciones que hacen falta):

| | `<UNK-a>` | `ssh` | `desde` |
|---|---|---|---|
| VACC | 0,2 | 0,1 | 0,1 |
| SERV | 0,3 | 0,5 | 0,1 |
| PORIG | 0,1 | 0,1 | 0,7 |

1. Llene la tabla δ y los punteros ψ con el algoritmo de Viterbi.
2. Dé la secuencia de etiquetas más probable y su probabilidad.
3. Mirando solo la emisión, ¿qué etiqueta le daría a `veta`? ¿Por qué Viterbi no le da esa?

Recurrencia (sin logaritmos, para hacerlo a mano):

- δ₁(j) = π_j · B_j(w₁)
- δₖ(j) = max_i [δₖ₋₁(i) · A_ij] · B_j(wₖ), y ψₖ(j) = el i que da ese máximo

---

## 2. Solución a mano, paso a paso

### Paso 1 · `veta` (`<UNK-a>`)

- δ₁(VACC) = 0,8 · 0,2 = **0,16**
- δ₁(SERV) = 0,1 · 0,3 = **0,03**
- δ₁(PORIG) = 0,1 · 0,1 = **0,01**

### Paso 2 · `ssh`

Para cada etiqueta j se prueban las tres anteriores i:

- VACC: max(0,16·0,1; 0,03·0,1; 0,01·0,1) = max(0,016; 0,003; 0,001) = 0,016 (de VACC) → δ₂ = 0,016 · 0,1 = **0,0016**, ψ₂ = VACC
- SERV: max(0,16·0,8; 0,03·0,2; 0,01·0,8) = max(0,128; 0,006; 0,008) = 0,128 (de VACC) → δ₂ = 0,128 · 0,5 = **0,064**, ψ₂ = VACC
- PORIG: max(0,16·0,1; 0,03·0,7; 0,01·0,1) = max(0,016; 0,021; 0,001) = 0,021 (de SERV) → δ₂ = 0,021 · 0,1 = **0,0021**, ψ₂ = SERV

### Paso 3 · `desde`

- VACC: max(0,0016·0,1; 0,064·0,1; 0,0021·0,1) = 0,0064 (de SERV) → δ₃ = 0,0064 · 0,1 = **0,00064**, ψ₃ = SERV
- SERV: max(0,0016·0,8; 0,064·0,2; 0,0021·0,8) = max(0,00128; 0,0128; 0,00168) = 0,0128 (de SERV) → δ₃ = 0,0128 · 0,1 = **0,00128**, ψ₃ = SERV
- PORIG: max(0,0016·0,1; 0,064·0,7; 0,0021·0,1) = 0,0448 (de SERV) → δ₃ = 0,0448 · 0,7 = **0,03136**, ψ₃ = SERV

### Tabla completa

| δ (ψ) | VACC | SERV | PORIG |
|---|---|---|---|
| 1 · veta | 0,16 | 0,03 | 0,01 |
| 2 · ssh | 0,0016 (VACC) | 0,064 (VACC) | 0,0021 (SERV) |
| 3 · desde | 0,00064 (SERV) | 0,00128 (SERV) | **0,03136** (SERV) |

### Retroceso

- El máximo de la última fila es PORIG, con 0,03136.
- ψ₃(PORIG) = SERV, y ψ₂(SERV) = VACC.
- Secuencia: **VACC SERV PORIG**, con P(palabras, etiquetas) = **0,03136**.

### Pregunta 3

Por la emisión sola, `<UNK-a>` es más probable desde SERV (0,3) que desde VACC (0,2). Pero el contexto decide:
- π favorece empezar con un verbo (0,8 frente a 0,1).
- Después de VACC lo normal es un SERV (0,8), que encaja con `ssh`.

Con `veta` = SERV, la mejor secuencia es SERV SERV PORIG, con 0,1·0,3 · 0,2·0,5 · 0,7·0,7 = 0,00147: unas 21 veces menos que 0,03136. Esto es justo lo que mide E4: el HMM acierta las palabras desconocidas por el contexto, no por la firma.

---

## 3. Verificación con el código

Se cargan estas tablas en un `HMM` real y se llama a su `viterbi`:

```bash
PYTHONPATH=src python3 -c '
import numpy as np
from ordenred.hmm import HMM
h = HMM(usar_fin=False)
h.etiquetas = ["VACC", "SERV", "PORIG"]
h.indice_etiqueta = {t: k for k, t in enumerate(h.etiquetas)}
h.conocidas, h.firmas = {"ssh", "desde"}, {"<UNK-a>"}
h.vocabulario = ["<UNK-a>", "ssh", "desde", "<UNK>"]
h.indice_obs = {w: k for k, w in enumerate(h.vocabulario)}
h.log_pi = np.log([0.8, 0.1, 0.1])
h.log_A = np.log([[0.1, 0.8, 0.1], [0.1, 0.2, 0.7], [0.1, 0.8, 0.1]])
h.log_B = np.log([[0.2, 0.1, 0.1, 0.6], [0.3, 0.5, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1]])
h.log_fin = np.zeros(3)
h._entrenado = True
etiquetas, logp = h.viterbi(["veta", "ssh", "desde"])
print(etiquetas, round(float(np.exp(logp)), 5))
print(np.round(np.exp(h.delta), 5))
print(h.psi)
'
```

Salida real:

```text
['VACC', 'SERV', 'PORIG'] 0.03136
[[0.16    0.03    0.01   ]
 [0.0016  0.064   0.0021 ]
 [0.00064 0.00128 0.03136]]
[[0 0 0]
 [0 0 1]
 [1 1 1]]
```

En ψ, 0 = VACC y 1 = SERV (la fila 1 no se usa). La última columna de B es la masa del resto de las palabras, para que cada fila sume 1. Pruebas: `tests/test_hmm.py` (compara Viterbi con la enumeración de todas las secuencias).

---

## 4. Preguntas probables

1. **¿Cuántas operaciones ahorra Viterbi?**
   - Enumerar: 3³ = 27 secuencias, cada una con 5 multiplicaciones.
   - Viterbi: 3 × 3 = 9 candidatos por paso en 2 pasos, más 3 iniciales. En general O(n·T²) frente a O(Tⁿ). Con las 28 etiquetas reales y 10 palabras: 7 840 frente a 3·10¹⁴.
2. **¿Por qué el código usa logaritmos y no productos?**
   - Con 28 etiquetas y órdenes de 15 palabras, los productos bajan de 10⁻³⁰⁰ y se vuelven 0 en coma flotante.
   - En logaritmos el producto es una suma y el max no cambia, porque el logaritmo es creciente.
3. **¿Para qué sirve el estado FIN que sí tiene el modelo real?**
   - Suma log P(FIN | última etiqueta). Así, terminar en PORIG (una orden cortada) cuesta más que terminar en DIR, y las secuencias de distinta longitud compiten en igualdad.
4. **¿De dónde salen π, A y B en OrdenRed?**
   - Se cuentan en los árboles de oro de `train` (las etiquetas son los preterminales) con Laplace α = 1. Las palabras que aparecen una sola vez se cuentan como su firma, para que las firmas tengan emisiones.
