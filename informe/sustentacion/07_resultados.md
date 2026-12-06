# Ejercicio 10 · Intervalos de confianza y explicar una figura

Prepara: rol 7. Tiempo objetivo: 3 minutos por parte.

## Parte A · Intervalo t de cinco semillas

**Enunciado.** (Números de práctica, no son resultados del proyecto.) La exactitud de la intención con el 50 % de `train` salió, en las semillas 0–4:

| semilla | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| exactitud | 0,82 | 0,85 | 0,80 | 0,86 | 0,84 |

Dé la media y el intervalo de confianza del 95 %. Dato: t₀.₉₇₅,₄ = 2,776.

**Solución.**

1. Media:
   - x̄ = (0,82 + 0,85 + 0,80 + 0,86 + 0,84) / 5
   - x̄ = 4,17 / 5 = **0,834**
2. Desviaciones respecto a la media: −0,014; +0,016; −0,034; +0,026; +0,006.
3. Cuadrados:
   - 0,000196 + 0,000256 + 0,001156 + 0,000676 + 0,000036 = 0,00232
4. Varianza muestral (se divide entre n − 1 = 4):
   - s² = 0,00232 / 4 = 0,00058
   - s = 0,02408
5. Error estándar:
   - s/√n = 0,02408 / 2,236 = 0,01077
6. Semiancho:
   - 2,776 × 0,01077 = 0,0299
7. Intervalo:
   - IC 95 % = 0,834 ± 0,030 = **[0,804; 0,864]**

**Verificación.**

```bash
python3 -c "import sys; sys.path.insert(0,'experimentos'); import estadistica as e; print(e.intervalo_t([0.82,0.85,0.80,0.86,0.84]))"
```

Salida: media 0,834; ic_inf 0,8041; ic_sup 0,8639.

## Parte B · Intervalo de Wilson (E1)

**Enunciado.** (Números de práctica.) Un sistema acertó la regla en 45 de 50 órdenes. Dé el intervalo de Wilson del 95 % (z = 1,96).

**Solución.**

1. Proporción y términos que se repiten:
   - p̂ = 45/50 = 0,9
   - z² = 3,8416
   - z²/n = 0,07683
2. Denominador:
   - 1 + z²/n = 1,07683
3. Centro:
   - (p̂ + z²/2n) / den = (0,9 + 0,03842) / 1,07683 = 0,8715
4. Raíz:
   - √(p̂(1−p̂)/n + z²/4n²) = √(0,0018 + 0,000384) = √0,002184 = 0,04673
5. Semiancho:
   - z × 0,04673 / den = 1,96 × 0,04673 / 1,07683 = 0,0851
6. Intervalo:
   - IC 95 % = 0,8715 ± 0,0851 = **[0,786; 0,957]**

Note que **no** está centrado en 0,9: Wilson tira el centro hacia 0,5.

**Verificación.**
- Código: `e.intervalo_wilson(45, 50)` da (0,7864; 0,9565).
- Prueba: `tests/test_estadistica.py`.

## Parte C · Pendiente de E5 con dos puntos (datos reales)

**Enunciado.** En E5, con la gramática base (38 reglas binarias), el CYK tardó en promedio 0,204 ms con n = 8 palabras y 0,783 ms con n = 16 (5 semillas, `experimentos/resultados/e5_tiempos_resumen.csv`). ¿Qué exponente sugiere? ¿Es consistente con O(n³)?

**Solución.**
- Si t = c·nᵇ, entonces b = ln(t₂/t₁) / ln(n₂/n₁).
- b = ln(0,783/0,204) / ln(16/8) = ln 3,84 / ln 2 = 1,345 / 0,693 ≈ **1,94**.
- Con O(n³) puro, duplicar n multiplicaría el tiempo por 2³ = 8. Aquí se multiplicó por 3,84: crece **más despacio** que n³.
- Por qué: O(n³·|G|) es una cota de **peor caso**. Supone que cada celda tiene todos los no terminales. En una orden real la mayoría de los tramos no son constituyentes («ssh desde» no es nada), así que muchas celdas quedan vacías y el código solo recorre lo que hay.
- En el informe, el ajuste con todas las longitudes da pendientes de 1,81 a 2,32 según |G|. Entre n = 16 y 32 sale 2,29: la pendiente sube con n porque se llenan más celdas.

**Verificación.** `grep '^8,38\|^16,38' experimentos/resultados/e5_tiempos_resumen.csv` y la figura 16 del informe (E5).

## Parte D · Explicar una figura real

**Enunciado.** Explique en un minuto la figura de E4 (curvas de aprendizaje) y la de E3 (PCFG aprendida contra uniforme).

**Solución (guion).**
- **E4.** Eje x: fracción de `train` (10 % a 100 %, escala logarítmica); eje y: exactitud de la intención en `dev`, con IC *t* de 5 semillas. La regresión logística le gana a Naive Bayes con todos los tamaños: 95,2 % contra 88,3 % con el 10 %, y 99,5 % contra 98,9 % con todo. Se esperaba lo contrario con pocos datos (hipótesis H4a), pero no se cumplió: el vocabulario es pequeño (135 palabras) y ya con 350 órdenes cada palabra se vio varias veces, mientras que el supuesto de independencia de Naive Bayes es claramente falso en órdenes con plantillas.
- **E3.** Para las órdenes ambiguas de `test`: con la PCFG aprendida, la lectura correcta queda primera en el 100 %; con una PCFG uniforme, en el 84 %. Los 99 errores de la uniforme son todos la ambigüedad léxica de «de» (origen o pertenencia), no de adjunción. Advertencia honesta: el 100 % se debe en parte a que `train` y `test` siguen la misma convención del generador.

## Preguntas probables

- **¿Por qué t y no z?**
  - Con 5 semillas, σ es desconocida y se estima con s.
  - La media estandarizada con s sigue una t con n − 1 = 4 grados de libertad, que tiene colas más pesadas.
  - Usar 1,96 daría un intervalo demasiado estrecho: 2,776 / 1,96 ≈ 1,42 veces más angosto que el correcto.
- **¿Por qué E1 usa Wilson y no semillas?**
  - E1 es determinista: repetirlo con otra semilla da exactamente el mismo número.
  - La incertidumbre viene de qué órdenes cayeron en `test`, así que se trata como una proporción binomial.
  - Wilson no se sale de [0, 1] y no colapsa a ancho 0 cuando p̂ = 1, a diferencia del intervalo de Wald.
- **¿Qué significa el IC del 95 %?**
  - Si se repitiera el experimento muchas veces, el 95 % de los intervalos construidos así contendría la media verdadera.
  - **No** significa que haya un 95 % de probabilidad de que la media esté en *este* intervalo.
- **Figura E4: ¿no debería Naive Bayes ganar con poco entrenamiento?**
  - Es lo que dice la teoría (§24.1.6): el modelo generativo converge con menos datos. Esa fue la hipótesis H4a, y **no se cumplió**.
  - La ventaja de Naive Bayes aparece cuando hay pocos ejemplos por parámetro. Con un vocabulario cerrado de 135 palabras, 350 órdenes ya bastan para la regresión logística, que no supone independencia.
  - Una hipótesis rechazada también es un resultado: se reporta y se explica.
- **Figura E5: ¿por qué escala log-log?** Porque una ley de potencia t = c·nᵇ se vuelve una recta, log t = log c + b·log n, y su pendiente es el exponente b.
