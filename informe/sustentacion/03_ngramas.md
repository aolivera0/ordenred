# Ejercicio 2 · Bigramas, suavizado de Laplace e interpolación lineal

**Prepara:** Rol 3 (Juan Sebastián Umaña Camacho) · **Tiempo objetivo a mano:** 8 min  
**Módulo:** `src/ordenred/ngramas.py` (M2a, contrato C6; AIMA 4.ª ed., §24.1.2–§24.1.4)

---

## 1. Enunciado

Se entrena un modelo de lenguaje de **bigramas** ($n = 2$) sobre el siguiente corpus de cuatro órdenes en español (ya tokenizadas y sin umbral de corte para `<UNK>`):

1. `bloquea el ssh`
2. `bloquea el trafico`
3. `permite el http`
4. `permite el ssh`

Con marcas de inicio `<s>` y fin `</s>`, se quiere evaluar la orden `bloquea el http`:

1. Construya los conteos de unigramas y bigramas necesarios y determine el tamaño del vocabulario $|V|$ de símbolos predecibles (palabras vistas, `</s>` y `<UNK>`).
2. Calcule $P(\text{bloquea el http})$ y su perplejidad usando **suavizado de Laplace** (sumar 1).
3. Calcule $P(\text{bloquea el http})$ usando **interpolación lineal** con $\lambda_2 = 0{,}7$ y $\lambda_1 = 0{,}3$ (usando unigrama suavizado con $+1$ al no haberse observado `<UNK>` en entrenamiento).

---

## 2. Solución a mano, paso a paso

### 1. Conteos y vocabulario

Secuencias delimitadas:
- `<s> bloquea el ssh </s>`
- `<s> bloquea el trafico </s>`
- `<s> permite el http </s>`
- `<s> permite el ssh </s>`

Total de tokens predichos (sin contar `<s>`): $M = 4 \times 4 = 16$.  
Vocabulario predecible $V = \{\text{\texttt{</s>}}, \text{\texttt{<UNK>}}, \text{bloquea}, \text{el}, \text{http}, \text{permite}, \text{ssh}, \text{trafico}\} \implies |V| = 8$.

Conteos necesarios:
- Unigramas ($c(w)$): `bloquea`: 2, `el`: 4, `http`: 1, `</s>`: 4.
- Contextos ($c(h)$): `<s>`: 4, `bloquea`: 2, `el`: 4, `http`: 1.
- Bigramas ($c(h, w)$): `(<s>, bloquea)`: 2, `(bloquea, el)`: 2, `(el, http)`: 1, `(http, </s>)`: 1.

### 2. Suavizado de Laplace

Fórmula: $P_{\text{Laplace}}(w \mid h) = \dfrac{c(h, w) + 1}{c(h) + |V|}$ con $|V| = 8$:

- $P(\text{bloquea} \mid \text{\texttt{<s>}}) = \dfrac{2 + 1}{4 + 8} = \dfrac{3}{12} = 0{,}25$
- $P(\text{el} \mid \text{bloquea}) = \dfrac{2 + 1}{2 + 8} = \dfrac{3}{10} = 0{,}30$
- $P(\text{http} \mid \text{el}) = \dfrac{1 + 1}{4 + 8} = \dfrac{2}{12} = \dfrac{1}{6} \approx 0{,}1667$
- $P(\text{\texttt{</s>}} \mid \text{http}) = \dfrac{1 + 1}{1 + 8} = \dfrac{2}{9} \approx 0{,}2222$

Probabilidad de la secuencia (4 transiciones, incluyendo `</s>`):

$$P_{\text{Laplace}}(\text{bloquea el http}) = 0{,}25 \times 0{,}30 \times \frac{1}{6} \times \frac{2}{9} = \frac{1}{360} \approx 0{,}002778 \quad (\log P \approx -5{,}8861)$$

Perplejidad sobre los $N = 4$ símbolos predichos:

$$\text{PP}_{\text{Laplace}} = \left(P_{\text{Laplace}}\right)^{-1/4} = 360^{1/4} \approx 4{,}3559$$

### 3. Interpolación lineal ($\lambda_2 = 0{,}7$, $\lambda_1 = 0{,}3$)

Fórmula: $P_{\text{interp}}(w \mid h) = \lambda_2\,P_{\text{MLE}}(w \mid h) + \lambda_1\,P_1(w)$, donde $P_1(w) = \dfrac{c(w) + 1}{16 + 8} = \dfrac{c(w) + 1}{24}$:

- $\text{bloquea} \mid \text{\texttt{<s>}}$: $P_{\text{MLE}} = \frac{2}{4} = 0{,}5$, $P_1 = \frac{3}{24} = 0{,}125 \implies 0{,}7(0{,}5) + 0{,}3(0{,}125) = 0{,}3875$
- $\text{el} \mid \text{bloquea}$: $P_{\text{MLE}} = \frac{2}{2} = 1{,}0$, $P_1 = \frac{5}{24} \implies 0{,}7(1{,}0) + 0{,}3\left(\frac{5}{24}\right) = 0{,}7 + 0{,}0625 = 0{,}7625$
- $\text{http} \mid \text{el}$: $P_{\text{MLE}} = \frac{1}{4} = 0{,}25$, $P_1 = \frac{2}{24} = \frac{1}{12} \implies 0{,}7(0{,}25) + 0{,}3\left(\frac{1}{12}\right) = 0{,}175 + 0{,}025 = 0{,}2000$
- $\text{\texttt{</s>}} \mid \text{http}$: $P_{\text{MLE}} = \frac{1}{1} = 1{,}0$, $P_1 = \frac{5}{24} \implies 0{,}7(1{,}0) + 0{,}3\left(\frac{5}{24}\right) = 0{,}7625$

Probabilidad y perplejidad:

$$P_{\text{interp}}(\text{bloquea el http}) = 0{,}3875 \times 0{,}7625 \times 0{,}2000 \times 0{,}7625 \approx 0{,}045059 \quad (\log P \approx -3{,}0998)$$

$$\text{PP}_{\text{interp}} = (0{,}045059)^{-1/4} \approx 2{,}1705$$

La interpolación asigna $16{,}2\times$ más probabilidad que Laplace (y reduce la perplejidad a la mitad) porque no diluye la masa de contextos pequeños entre $|V| = 8$ palabras no vistas.

---

## 3. Verificación con el código

```bash
PYTHONPATH=src python3 -c '
import math
from ordenred.ngramas import ModeloNGramas

corpus = [
    ["bloquea", "el", "ssh"],
    ["bloquea", "el", "trafico"],
    ["permite", "el", "http"],
    ["permite", "el", "ssh"],
]
seq = ["bloquea", "el", "http"]

m_lap = ModeloNGramas(2, suavizado="laplace")
m_lap.entrenar(corpus)
print("Laplace:", round(math.exp(m_lap.logprob(seq)), 6), "PP:", round(m_lap.perplejidad([seq]), 4))

m_int = ModeloNGramas(2, suavizado="interpolacion")
m_int.entrenar(corpus)
m_int.lambdas = (0.3, 0.7)
print("Interp:", round(math.exp(m_int.logprob(seq)), 6), "PP:", round(m_int.perplejidad([seq]), 4))
'
```

Salida real obtenida:

```text
Laplace: 0.002778 PP: 4.3559
Interp: 0.045059 PP: 2.1705
```

---

## 4. Preguntas probables

1. **¿Por qué Laplace produce una perplejidad mucho más alta que la interpolación o el *backoff* en trigramas?**  
   Porque suma 1 a todas las $|V|$ posibles continuaciones de cada contexto $h$. Cuando $c(h)$ es pequeño frente a $|V|$ (como ocurre con trigramas en corpus reales), la fracción $\frac{|V|}{c(h) + |V|}$ de la masa probabilística se desperdicia en $n$-gramas nunca vistos.
2. **¿Cómo se eligen los pesos $\lambda_k$ de la interpolación lineal y por qué no se optimizan sobre `train`?**  
   Se buscan por rejilla en el símplex $\sum_{k=1}^n \lambda_k = 1$ minimizando la perplejidad (maximizando la log-verosimilitud) sobre el conjunto de validación `dev`. Si se ajustaran sobre `train`, el optimizador fijaría $\lambda_n = 1$ y $\lambda_{k<n} = 0$, anulando por completo el suavizado.
3. **¿Para qué sirve `<UNK>` y cómo se construye?**  
   Modela palabras fuera del vocabulario observado en entrenamiento (por ejemplo, convirtiendo a `<UNK>` las palabras con frecuencia menor que un umbral en `train` y asignando a `<UNK>` masa positiva en el nivel de unigramas) para evitar que una sola palabra nueva lleve la probabilidad total de la oración a $0$ ($\log P = -\infty$).
