# Ejercicio 6 · Tabla CYK de una orden de 4 palabras

**Prepara:** Rol 1 (Sergio Nicolas Siabatto Cleves); borrador del rol 7, para revisión · **Tiempo objetivo a mano:** 12 min  
**Módulo:** `src/ordenred/cyk.py` y `pcfg.py` (M5, contratos C2 y C3; AIMA 4.ª ed., §24.2 y §24.3, fig. 24.5)

---

## 1. Enunciado

Gramática en forma normal de Chomsky (8 reglas), una versión reducida de la de OrdenRed:

| Regla | P |
|---|---|
| S → V SN | 0,6 |
| S → S SP | 0,4 |
| SN → SN SP | 0,2 |
| SN → "ssh" | 0,5 |
| SN → "\<CIDR\>" | 0,3 |
| SP → P SN | 1,0 |
| V → "bloquea" | 1,0 |
| P → "desde" | 1,0 |

Orden: `bloquea ssh desde 10.0.0.0/8`. El tokenizador entrega los terminales `bloquea ssh desde <CIDR>`.

1. Llene la tabla del CYK probabilístico: en cada celda [i, j] (palabras i a j), cada no terminal con su mejor probabilidad.
2. Dé el árbol más probable y su probabilidad.
3. ¿Cuántos árboles tiene la orden? ¿Qué parte de la probabilidad total se lleva el mejor?

---

## 2. Solución a mano, paso a paso

Palabras: 1 = bloquea, 2 = ssh, 3 = desde, 4 = `<CIDR>`. Cada celda combina una celda de la izquierda [i, k] con una de abajo [k+1, j], para cada corte k, y busca reglas A → B C.

### Longitud 1 (reglas léxicas)

- [1,1] bloquea: V = 1,0
- [2,2] ssh: SN = 0,5
- [3,3] desde: P = 1,0
- [4,4] `<CIDR>`: SN = 0,3

### Longitud 2

- [1,2] = [1,1] + [2,2] = V SN → **S** = 0,6 · 1,0 · 0,5 = **0,3**
- [2,3] = [2,2] + [3,3] = SN P → no hay regla → vacía
- [3,4] = [3,3] + [4,4] = P SN → **SP** = 1,0 · 1,0 · 0,3 = **0,3**

### Longitud 3

- [1,3]:
  - corte 1: V + [2,3] vacía → nada
  - corte 2: S + P → no hay regla S → S P
  - → vacía
- [2,4]:
  - corte 2: SN + SP ([3,4]) → **SN** = 0,2 · 0,5 · 0,3 = **0,03**
  - corte 3: [2,3] vacía → nada

### Longitud 4 (toda la orden)

- [1,4]:
  - corte 1: V ([1,1]) + SN ([2,4]) → S = 0,6 · 1,0 · 0,03 = **0,018**
  - corte 2: S ([1,2]) + SP ([3,4]) → S = 0,4 · 0,3 · 0,3 = **0,036**
  - corte 3: [1,3] vacía → nada
  - Mejor: **S = 0,036**, con el corte 2.

### Tabla

| | 1 · bloquea | 2 · ssh | 3 · desde | 4 · `<CIDR>` |
|---|---|---|---|---|
| desde 1 | V 1,0 | S 0,3 | — | **S 0,036** |
| desde 2 | | SN 0,5 | — | SN 0,03 |
| desde 3 | | | P 1,0 | SP 0,3 |
| desde 4 | | | | SN 0,3 |

(Fila i, columna j = celda [i, j].)

### Respuestas

- Mejor árbol, P = **0,036**:
  `(S (S (V bloquea) (SN ssh)) (SP (P desde) (SN <CIDR>)))`. El origen se adjunta a la acción: «bloquear ssh, lo que venga desde esa red».
- Hay **2 árboles**. El otro, P = 0,018: `(S (V bloquea) (SN (SN ssh) (SP (P desde) (SN <CIDR>))))`, el «ssh que viene desde esa red».
- El mejor se lleva 0,036 / (0,036 + 0,018) = **2/3** de la probabilidad. Los dos árboles usan las mismas reglas salvo una: el primero usa S → S SP (0,4) y el segundo SN → SN SP (0,2). Todo lo demás se cancela, así que el cociente es 0,4 / 0,2 = 2.

---

## 3. Verificación con el código

```bash
PYTHONPATH=src python3 -c '
import math
from ordenred.pcfg import PCFG
from ordenred.cyk import ParserCYK
g = PCFG()
for izq, der, p in [("S", ("V", "SN"), 0.6), ("S", ("S", "SP"), 0.4),
                    ("SN", ("SN", "SP"), 0.2), ("SN", ("\"ssh\"",), 0.5), ("SN", ("\"<CIDR>\"",), 0.3),
                    ("SP", ("P", "SN"), 1.0), ("V", ("\"bloquea\"",), 1.0), ("P", ("\"desde\"",), 1.0)]:
    g.agregar_regla(izq, der, p)
g.validar_consistencia()
for a in ParserCYK(g).analizar(["bloquea", "ssh", "desde", "<CIDR>"], k=3):
    print(round(math.exp(a.logprob), 6), a)
'
```

Salida real (con k = 3 solo aparecen 2 árboles, porque no hay más):

```text
0.036 (S (S (V bloquea) (SN ssh)) (SP (P desde) (SN <CIDR>)))
0.018 (S (V bloquea) (SN (SN ssh) (SP (P desde) (SN <CIDR>))))
```

Pruebas: `tests/test_cyk.py` (árboles y probabilidades de la mini gramática, *k* mejores, clausura unaria).

---

## 4. Preguntas probables

1. **¿Cuál es la complejidad del CYK?**
   - O(n³ · |G|): hay O(n²) celdas, cada una prueba O(n) cortes, y en cada corte se buscan las reglas binarias.
   - En E5 la pendiente medida fue de 1,8 a 2,3, no 3, porque la mayoría de las celdas quedan vacías (como [2,3] y [1,3] aquí) y el código solo recorre los no terminales presentes.
2. **¿Por qué exige forma normal de Chomsky?**
   - Con reglas binarias, cada constituyente se parte en dos en un solo corte, y la tabla triangular cubre todos los casos.
   - La gramática de OrdenRed tiene además reglas unarias (SN → SERV). Se manejan con la **clausura unaria** después de llenar cada celda.
3. **¿Qué cambia con los *k* mejores?**
   - Cada celda guarda las *k* mejores derivaciones de cada no terminal, no solo la mejor. Al combinar, se prueban todas las parejas y se queda con las *k* mejores. El costo se multiplica por un factor que depende de *k*, pero no cambia la potencia de n.
4. **¿Por qué el CYK trabaja con log-probabilidades?**
   - Un árbol real tiene más de 20 reglas, y en órdenes largas el producto llega a 10⁻¹⁰ o menos. Sumar logaritmos evita que se vuelva 0 en coma flotante, y el max no cambia porque el logaritmo es creciente.
