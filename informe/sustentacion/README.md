# Guía de sustentación (papel y lápiz)

Dueño: rol 7. Uso interno del grupo, no va al profesor.

La sustentación es entre el 8 y el 12 de diciembre, **sin computador**. Cualquier integrante puede recibir
cualquier pregunta, así que **todos deben poder resolver todos los ejercicios**, no solo el suyo.

## Formato de cada ejercicio

Un archivo por ejercicio: `NN_tema.md`, donde `NN` es el número de rol de quien lo prepara.

Lleva estas cuatro partes:
1. **Enunciado:** cabe en media página, con números pequeños y sacado del propio sistema (su gramática, sus órdenes).
2. **Solución a mano, paso a paso:** con las cuentas intermedias, como se haría en el tablero.
3. **Verificación:**
   - el comando o la prueba de unittest que reproduce el resultado con el código;
   - si sirve, el resultado del código copiado tal cual.
4. **Preguntas probables:** 2–3, con respuestas cortas (complejidad, supuestos, qué pasa si…).

Tiempo objetivo: el de la tabla de abajo. Si no cabe en ese tiempo, los números son demasiado grandes.

## Ejercicios

| # | Ejercicio | Prepara | Archivo | Tiempo | Estado |
|---|---|---|---|---|---|
| 1 | Tokenizar una orden y marcar `<UNK>` | 5 | `05_tokenizacion.md` | 2 min | ✔ |
| 2 | Bigramas + Laplace + interpolación | 3 | `03_ngramas.md` | 8 min | ✔ |
| 3 | Corrección por canal ruidoso | 3 | `03_corrector.md` | 5 min | ✔ |
| 4 | Naive Bayes con tabla de conteos | 4 | `04_naive_bayes.md` | 5 min | ☐ |
| 5 | Tabla de Viterbi 3 × 3 | 4 | `04_viterbi.md` | 10 min | ☐ |
| 6 | Tabla CYK de 4 palabras | 1 | `01_cyk.md` | 12 min | ☐ |
| 7 | Dos árboles de una orden ambigua: cuál gana | 1 | `01_ambiguedad.md` | 5 min | ☐ |
| 8 | Árbol → forma lógica → iptables y ACL | 2 | `02_semantica.md` | 6 min | ☐ |
| 9 | Diagrama de componentes y secuencia, de memoria | 6 | `06_diseno.md` | 5 min | ✔ borrador |
| 10 | Intervalos de confianza y explicar una figura | 7 | `07_resultados.md` | 3–6 min | ✔ borrador |

Plazo: **sábado 5**. El rol 7 los une en un solo PDF imprimible.

## Simulacros

- **Simulacro 1 (sábado 5).** Cada integrante resuelve en papel un ejercicio al azar **que no es suyo**. El dueño del ejercicio corrige.
- **Simulacro 2 (domingo 6).** Dos ejercicios al azar por persona y una pregunta abierta del capítulo 24.
- **Víspera de la sustentación.** Repaso de los ejercicios que más fallaron (se anotan abajo).

El sorteo es reproducible: se anuncia la semilla antes de correrlo.

```bash
python3 informe/sustentacion/sorteo.py --semilla 20261205 --por-persona 1    # simulacro 1
python3 informe/sustentacion/sorteo.py --semilla 20261206 --por-persona 2    # simulacro 2
```

## Registro de los simulacros

| Simulacro | Integrante | Ejercicio | ¿Lo resolvió en el tiempo? | Qué falló |
|---|---|---|---|---|
| | | | | |
