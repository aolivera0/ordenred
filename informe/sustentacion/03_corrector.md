# Ejercicio 3 · Corrección ortográfica por canal ruidoso

**Prepara:** Rol 3 (Juan Sebastián Umaña Camacho) · **Tiempo objetivo a mano:** 5 min  
**Módulo:** `src/ordenred/corrector.py` (M2b, contrato C6; AIMA 4.ª ed., §24.1.2–§24.1.4)

---

## 1. Enunciado

Un usuario escribe la orden con un error tipográfico:

> `bloqea el ssh`

El vocabulario válido del corrector contiene `{bloquea, bloquear, borra, el, ssh, trafico, permite, http}`, entrenado con bigramas suavizados por Laplace sobre el mini corpus de 5 órdenes:

1. `bloquea el ssh`
2. `bloquea el trafico`
3. `bloquear el http`
4. `permite el ssh`
5. `borra el ssh`

Se usa el modelo de canal ruidoso $\hat{w} = \argmax_{w \in C} \bigl[\log P(w \mid \text{contexto}) + \log P(\text{bloqea} \mid w)\bigr]$, donde $C$ son los candidatos del vocabulario a distancia de Damerau-Levenshtein $\le 2$, y el canal asigna:
- coincidencia de carácter: $\log(0{,}95) = -0{,}0513$
- omisión de carácter: $\log(0{,}030) = -3{,}5066$

1. Determine la distancia de Damerau-Levenshtein entre `bloqea` y cada uno de los tres verbos `bloquea`, `bloquear` y `borra`, indicando cuáles entran en $C$.
2. Calcule la puntuación del canal ruidoso para los candidatos en $C$ (usando la ventana de bigramas `<s> w el` como contexto local) y elija $\hat{w}$.

---

## 2. Solución a mano, paso a paso

### 1. Candidatos a distancia de Damerau-Levenshtein $\le 2$

- `bloqea` vs `bloquea`: falta una `u` $\implies d = 1 \le 2$ (**entra en $C$**).
- `bloqea` vs `bloquear`: faltan `u` y `r` $\implies d = 2 \le 2$ (**entra en $C$**).
- `bloqea` vs `borra`: eliminar `l`, sustituir `q→r`, sustituir `e→r` (además longitud y caracteres distintos) $\implies d = 3 > 2$ (**descartada**).

### 2. Probabilidad del canal $\log P(\text{bloqea} \mid w)$

- Para $w_1 = \text{bloquea}$ (6 coincidencias + 1 omisión):
  $$\log P(\text{bloqea} \mid \text{bloquea}) = 6 \cdot (-0{,}0513) + (-3{,}5066) = -0{,}3078 - 3{,}5066 = -3{,}8143$$
- Para $w_2 = \text{bloquear}$ (6 coincidencias + 2 omisiones):
  $$\log P(\text{bloqea} \mid \text{bloquear}) = 6 \cdot (-0{,}0513) + 2 \cdot (-3{,}5066) = -0{,}3078 - 7{,}0131 = -7{,}3209$$

### 3. Probabilidad del contexto $\log P(\text{<s> } w \text{ el})$

Corpus de 5 órdenes, $|V| = 10$ símbolos predecibles (`<s>` no cuenta en $V$; sí `</s>`, `<UNK>` y las 8 palabras):
- Contexto `<s>`: $c(\text{\texttt{<s>}}) = 5$, denominador $5 + 10 = 15$.
  - $P(\text{bloquea} \mid \text{\texttt{<s>}}) = \frac{2+1}{15} = \frac{3}{15} = 0{,}2$
  - $P(\text{bloquear} \mid \text{\texttt{<s>}}) = \frac{1+1}{15} = \frac{2}{15} \approx 0{,}1333$
- Transición siguiente hacia `el`:
  - $c(\text{bloquea}) = 2$, $c(\text{bloquea}, \text{el}) = 2 \implies P(\text{el} \mid \text{bloquea}) = \frac{2+1}{2+10} = \frac{3}{12} = 0{,}25$
  - $c(\text{bloquear}) = 1$, $c(\text{bloquear}, \text{el}) = 1 \implies P(\text{el} \mid \text{bloquear}) = \frac{1+1}{1+10} = \frac{2}{11} \approx 0{,}1818$

Log-probabilidad de contexto local:
- `bloquea`: $\log(0{,}2) + \log(0{,}25) = -1{,}6094 - 1{,}3863 = -2{,}9957$
- `bloquear`: $\log(2/15) + \log(2/11) = -2{,}0149 - 1{,}7047 = -3{,}7197$

### 4. Decisión MAP

- $\text{score}(\text{bloquea}) = -2{,}9957 + (-3{,}8143) = \mathbf{-6{,}8100}$
- $\text{score}(\text{bloquear}) = -3{,}7197 + (-7{,}3209) = \mathbf{-11{,}0405}$

Como $-6{,}8100 > -11{,}0405$, el corrector elige **$\hat{w} = \text{bloquea}$**.

---

## 3. Verificación con el código

```bash
PYTHONPATH=src python3 -c '
from ordenred.ngramas import ModeloNGramas
from ordenred.corrector import Corrector, distancia_damerau_levenshtein, logprob_edicion
from ordenred.tokenizador import tokenizar

corpus = [
    ["bloquea", "el", "ssh"],
    ["bloquea", "el", "trafico"],
    ["bloquear", "el", "http"],
    ["permite", "el", "ssh"],
    ["borra", "el", "ssh"],
]
vocab = {w for s in corpus for w in s}
lm_p = ModeloNGramas(2, suavizado="laplace")
lm_p.entrenar(corpus)
lm_c = ModeloNGramas(2, suavizado="laplace", unidad="caracter")
lm_c.entrenar([list(w) for w in vocab])

corr = Corrector(vocab, lm_p, lm_c)
toks = tokenizar("bloqea el ssh")
corregidos, cambios = corr.corregir(toks)
print("cambios:", cambios)
for cand in ["bloquea", "bloquear"]:
    lp_ctx = corr._logprob_contexto([], toks, 0, cand)
    lp_err = logprob_edicion("bloqea", cand)
    print(cand, "dist=", distancia_damerau_levenshtein("bloqea", cand),
          "ctx=", round(lp_ctx, 4), "err=", round(lp_err, 4), "total=", round(lp_ctx + lp_err, 4))
'
```

Salida real obtenida:

```text
cambios: [('bloqea', 'bloquea', -6.810049937199276)]
bloquea dist= 1 ctx= -2.9957 err= -3.8143 total= -6.81
bloquear dist= 2 ctx= -3.7197 err= -7.3209 total= -11.0405
```

---

## 4. Preguntas probables

1. **¿Por qué se usa la distancia de Damerau-Levenshtein en vez de la de Levenshtein clásica?**  
   Porque en tecleo rápido uno de los errores más frecuentes es invertir dos letras adyacentes (*transposición*, como `blqouea` o `por` $\to$ `pro`). Levenshtein estándar la cuenta como 2 ediciones (omisión + inserción), mientras que Damerau-Levenshtein la modela como 1 sola operación con su propia probabilidad de canal.
2. **¿Qué ocurre si una palabra tiene 0 candidatos a distancia $\le 2$ en el vocabulario (por ejemplo `proxy`)?**  
   El corrector la puntúa con el modelo de $n$-gramas de caracteres y la deja intacta como palabra desconocida (`<UNK>`), en lugar de forzar una sustitución errónea. Así el HMM (etapa 4) puede inferir su categoría sintáctica por contexto.
3. **¿Puede el corrector cambiar el significado de la orden?**  
   Sí, y es su riesgo principal. Con el sistema entrenado, `veta ssh desde 10.0.0.0/8` se corrige a `deja ssh desde 10.0.0.0/8` (distancia 2, y `deja` es frecuente) y la orden sale como **PERMITIR**, lo contrario de lo que se quería. El canal ruidoso solo mira la forma de la palabra y el contexto, no el sentido. Por eso las correcciones se muestran siempre y el manual pide revisarlas antes de aplicar la regla.
4. **¿Por qué no se corrigen tokens `IP`, `CIDR`, `NUM`, `RANGO` ni `IFAZ`?**  
   Porque una dirección IP como `10.0.0.5` o un puerto `2222` no pertenecen a un diccionario cerrado; alterarlos introduciría reglas de firewall sobre máquinas o puertos equivocados.
