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
| 4 | Naive Bayes con tabla de conteos | 4 | `04_naive_bayes.md` | 5 min | ✔ borrador del rol 7 |
| 5 | Tabla de Viterbi 3 × 3 | 4 | `04_viterbi.md` | 10 min | ✔ borrador del rol 7 |
| 6 | Tabla CYK de 4 palabras | 1 | `01_cyk.md` | 12 min | ✔ borrador del rol 7 |
| 7 | Dos árboles de una orden ambigua: cuál gana | 1 | `01_ambiguedad.md` | 5 min | ✔ borrador del rol 7 |
| 8 | Árbol → forma lógica → iptables y ACL | 2 | `02_semantica.md` | 6 min | ✔ borrador del rol 7 |
| 9 | Diagrama de componentes y secuencia, de memoria | 6 | `06_diseno.md` | 5 min | ✔ |
| 10 | Intervalos de confianza y explicar una figura | 7 | `07_resultados.md` | 3 min por parte | ✔ |

Plazo: **sábado 5**. El rol 7 los une en un solo PDF imprimible.

**Estado al 6 de diciembre.** Los ejercicios 4 a 8 los redactó el rol 7 porque no llegaron a tiempo. Su dueño
debe revisarlos y, sobre todo, practicarlos a mano: en la sustentación no hay computador. Los diez se
revisaron contra el sistema final:
- Cada bloque de verificación se corrió con los modelos entrenados con `datos/train.jsonl` (etiqueta
  `experimentos-v1`) y la salida coincide con la copiada en el ejercicio.
- Los comandos usan `python3`, porque en Debian y Ubuntu no existe `python`.
- Los ejercicios 9 y 10 tenían números de la configuración de prueba o anteriores a los resultados finales;
  ya están actualizados.

Orden sugerido para estudiar: 6 → 7 → 5 → 4 → 8 (los de más peso), luego 1, 2, 3, 9 y 10.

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
