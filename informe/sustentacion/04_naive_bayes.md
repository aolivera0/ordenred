# Ejercicio 4 · Naive Bayes con tabla de conteos

**Prepara:** Rol 4 (Mateo Herrera Muñoz); borrador del rol 7, para revisión · **Tiempo objetivo a mano:** 5 min  
**Módulo:** `src/ordenred/clasificadores.py` (M3, contrato C6; AIMA 4.ª ed., §24.1.1 y §24.1.4)

---

## 1. Enunciado

Se entrena un Naive Bayes multinomial con suavizado de Laplace (α = 1) sobre cinco órdenes ya tokenizadas:

| # | Orden | Intención |
|---|---|---|
| 1 | `bloquea el ssh` | BLOQUEAR |
| 2 | `bloquea http` | BLOQUEAR |
| 3 | `permite el ssh` | PERMITIR |
| 4 | `permite el ping` | PERMITIR |
| 5 | `permite http` | PERMITIR |

1. Arme la tabla de conteos por clase y diga cuánto valen |V|, n_BLOQUEAR y n_PERMITIR.
2. Clasifique `bloquea el http` y dé P(intención | orden) para las dos clases.
3. ¿Qué pasa con `bloquea el telnet`, donde `telnet` no se vio en el entrenamiento?

Fórmulas (las del informe, ecuación de Naive Bayes):

- P(c | x) ∝ P(c) · Π P(wᵢ | c)
- P(c) = N_c / N
- P(w | c) = (n_{c,w} + α) / (n_c + α·|V|)

---

## 2. Solución a mano, paso a paso

### 1. Conteos

Vocabulario de entrenamiento: V = {bloquea, el, ssh, http, permite, ping}, así que **|V| = 6**.

| palabra | BLOQUEAR | PERMITIR |
|---|---|---|
| bloquea | 2 | 0 |
| permite | 0 | 3 |
| el | 1 | 2 |
| ssh | 1 | 1 |
| http | 1 | 1 |
| ping | 0 | 1 |
| **total n_c** | **5** | **8** |

Priores: P(BLOQUEAR) = 2/5 = 0,4 y P(PERMITIR) = 3/5 = 0,6.

Denominadores de Laplace:
- BLOQUEAR: n_c + |V| = 5 + 6 = 11
- PERMITIR: n_c + |V| = 8 + 6 = 14

### 2. Clasificar `bloquea el http`

BLOQUEAR:
- P(bloquea | B) = (2+1)/11 = 3/11
- P(el | B) = (1+1)/11 = 2/11
- P(http | B) = (1+1)/11 = 2/11
- Puntaje = 0,4 · (3·2·2)/11³ = 0,4 · 12/1331 = **0,003606** (log = −5,625)

PERMITIR:
- P(bloquea | P) = (0+1)/14 = 1/14
- P(el | P) = (2+1)/14 = 3/14
- P(http | P) = (1+1)/14 = 2/14
- Puntaje = 0,6 · (1·3·2)/14³ = 0,6 · 6/2744 = **0,001312** (log = −6,636)

Normalización:
- P(BLOQUEAR | x) = 0,003606 / (0,003606 + 0,001312) = **0,733**
- P(PERMITIR | x) = **0,267**

Gana **BLOQUEAR**. Fíjese en que la clase menos frecuente gana gracias a una sola palabra: `bloquea` vale 3/11 frente a 1/14, casi cuatro veces más.

### 3. `bloquea el telnet`

`telnet` no está en V, así que **se ignora**: no se multiplica nada por ella. Queda:
- BLOQUEAR: 0,4 · (3/11)(2/11) = 0,4 · 6/121 = 0,01983
- PERMITIR: 0,6 · (1/14)(3/14) = 0,6 · 3/196 = 0,00918
- P(BLOQUEAR | x) = 0,01983 / 0,02901 = **0,684**

Si en cambio se le diera P(telnet | c) = α/(n_c + α|V|) en las dos clases, el resultado cambiaría un poco (1/11 frente a 1/14 favorece a la clase con menos palabras). Ignorarla es lo que hace el código.

---

## 3. Verificación con el código

```bash
PYTHONPATH=src python3 -c '
from ordenred.clasificadores import NaiveBayes
X = [["bloquea", "el", "ssh"], ["bloquea", "http"], ["permite", "el", "ssh"], ["permite", "el", "ping"], ["permite", "http"]]
y = ["BLOQUEAR", "BLOQUEAR", "PERMITIR", "PERMITIR", "PERMITIR"]
nb = NaiveBayes(alfa=1.0)
nb.entrenar(X, y)
print(nb.puntajes_log(["bloquea", "el", "http"]))
print(nb.predecir(["bloquea", "el", "http"]))
print(nb.predecir(["bloquea", "el", "telnet"]))
'
```

Salida real:

```text
{'BLOQUEAR': -5.625069900481266, 'PERMITIR': -6.636238143383712}
('BLOQUEAR', {'BLOQUEAR': 0.7332487140089519, 'PERMITIR': 0.26675128599104814})
('BLOQUEAR', {'BLOQUEAR': 0.6835222319093287, 'PERMITIR': 0.3164777680906713})
```

Pruebas: `tests/test_clasificadores.py`.

---

## 4. Preguntas probables

1. **¿Qué pasaría sin suavizado (α = 0)?**
   - P(bloquea | PERMITIR) = 0/8 = 0, así que el producto de PERMITIR es exactamente 0 y la clase queda descartada por una sola palabra.
   - Peor: `bloquea y permite el ssh` tiene una palabra que nunca se vio con cada clase, así que las dos dan 0 y no se puede normalizar.
2. **¿Por qué se calcula con logaritmos?**
   - Una orden larga multiplica muchas probabilidades pequeñas y el producto se sale del rango de los números de coma flotante (da 0).
   - Con logaritmos se suma. Para volver a probabilidades se usa *log-sum-exp*: se resta el máximo antes de exponenciar.
3. **¿Qué clasifica con `el http`, sin verbo?**
   - BLOQUEAR: 0,4 · (2/11)(2/11) = 0,0132. PERMITIR: 0,6 · (3/14)(2/14) = 0,0184. Gana PERMITIR (0,581) por el prior y porque «el» aparece más con PERMITIR.
   - Muestra que, sin el verbo, el clasificador decide por evidencia débil. En OrdenRed la acción de la regla sale del verbo del árbol, no del clasificador.
4. **¿Qué supuesto es falso aquí y por qué igual funciona?**
   - La independencia de las palabras dada la clase: «puerto» y un número casi siempre van juntos, y Naive Bayes cuenta esa evidencia dos veces.
   - Por eso sus probabilidades son demasiado extremas, pero el argmax suele acertar. En E4 la regresión logística, que no supone independencia, le ganó con todos los tamaños de entrenamiento.
