# Ejercicio 1 · Tokenización, entidades de red y `<UNK>`

**Prepara:** Rol 5 (Alejandro Argüello Muñoz) · **Tiempo objetivo a mano:** 2 min  
**Módulo:** `src/ordenred/tokenizador.py` (M1, contrato C1; AIMA 4.ª ed., §24.1.1 y §24.1.4)

---

## 1. Enunciado

Dada la siguiente orden en español:

> `¡Bloqueá el tráfico al proxy 10.0.0.5 desde 192.168.50.0/24 por el puerto 8080 en Gi0/1!`

Sabiendo que el léxico de `gramatica/reglas.pcfg` contiene las palabras habituales del dominio (`bloquea`, `el`, `trafico`, `a`, `desde`, `por`, `puerto`, `en`) y los terminales especiales (`<IP>`, `<CIDR>`, `<NUM>`, `<RANGO>`, `<IFAZ>`), pero **no** contiene la palabra `proxy`:

1. Obtenga la lista completa de tokens `(texto, forma, tipo, terminal)` que produce `tokenizar`.
2. Indique qué posición queda fuera del léxico (`<UNK>`) y qué módulo del *pipeline* le asigna su etiqueta preterminal antes de entrar al CYK.

---

## 2. Solución a mano, paso a paso

1. **Separación y limpieza de puntuación externa:** se eliminan `¡` y `!` en los bordes, sin romper `.`, `/` ni `:` internos en direcciones o interfaces.
2. **Normalización:** todo pasa a minúsculas y se quitan tildes (`Bloqueá` → `bloquea`, `tráfico` → `trafico`, `Gi0/1` → `gi0/1`).
3. **Separación de contracciones del español:** `al` se expande en dos tokens: `a` y `el` (igual que `del` → `de` + `el`).
4. **Clasificación de tipo (precedencia `CIDR > IP > RANGO > IFAZ > NUM > PALABRA`) y `terminal`:**
   - `192.168.50.0/24`: 4 octetos en `0..255` + prefijo `/24` en `0..32` → `CIDR` → `<CIDR>`.
   - `10.0.0.5`: 4 octetos en `0..255` → `IP` → `<IP>`.
   - `8080`: solo dígitos → `NUM` → `<NUM>`.
   - `Gi0/1`: patrón de interfaz Cisco → `IFAZ` → `<IFAZ>`.
   - El resto → `PALABRA` (su terminal es su propia `forma`).

| # | `texto` | `forma` | `tipo` | `terminal` | ¿En léxico? |
|---|---|---|---|---|---|
| 0 | `Bloqueá` | `bloquea` | `PALABRA` | `bloquea` | Sí |
| 1 | `el` | `el` | `PALABRA` | `el` | Sí |
| 2 | `tráfico` | `trafico` | `PALABRA` | `trafico` | Sí |
| 3 | `a` | `a` | `PALABRA` | `a` | Sí (de `al`) |
| 4 | `el` | `el` | `PALABRA` | `el` | Sí (de `al`) |
| 5 | `proxy` | `proxy` | `PALABRA` | `proxy` | **No → `<UNK>`** |
| 6 | `10.0.0.5` | `10.0.0.5` | `IP` | `<IP>` | Sí |
| 7 | `desde` | `desde` | `PALABRA` | `desde` | Sí |
| 8 | `192.168.50.0/24` | `192.168.50.0/24` | `CIDR` | `<CIDR>` | Sí |
| 9 | `por` | `por` | `PALABRA` | `por` | Sí |
| 10 | `el` | `el` | `PALABRA` | `el` | Sí |
| 11 | `puerto` | `puerto` | `PALABRA` | `puerto` | Sí |
| 12 | `8080` | `8080` | `NUM` | `<NUM>` | Sí |
| 13 | `en` | `en` | `PALABRA` | `en` | Sí |
| 14 | `Gi0/1` | `gi0/1` | `IFAZ` | `<IFAZ>` | Sí |

5. **Posición `<UNK>`:** la posición **5 (`proxy`)** queda fuera del léxico. En la etapa 4 del *pipeline*, el **HMM con algoritmo de Viterbi (M4)** propone su categoría preterminal más probable según el contexto (`el ___ <IP>`) y la entrega en `etiquetas_unk = {5: "NHOST"}` al analizador CYK (M5). Con los modelos entrenados, el *pipeline* completo da `Etiquetas del HMM: proxy -> NHOST` y la regla `iptables -A INPUT -s 192.168.50.0/24 -d 10.0.0.5 -p tcp --dport 8080 -i gi0/1 -j DROP` (verifíquelo con `python3 -m ordenred.cli traducir "..."`).

---

## 3. Verificación con el código

```bash
PYTHONPATH=src python3 -c '
from ordenred.pcfg import PCFG
from ordenred.tokenizador import tokenizar
orden = "¡Bloqueá el tráfico al proxy 10.0.0.5 desde 192.168.50.0/24 por el puerto 8080 en Gi0/1!"
lexico = {r.der[0].strip("\"") for r in PCFG.desde_archivo("src/ordenred/gramatica/reglas.pcfg").reglas if r.es_lexica}
for i, t in enumerate(tokenizar(orden)):
    print(f"{i:2d}  texto={t.texto:16s} forma={t.forma:16s} tipo={t.tipo:7s} terminal={t.terminal:16s} -> {t.terminal if t.terminal in lexico else "<UNK>"}")
'
```

Salida real obtenida:

```text
 0  texto=Bloqueá          forma=bloquea          tipo=PALABRA terminal=bloquea          -> bloquea
 1  texto=el               forma=el               tipo=PALABRA terminal=el               -> el
 2  texto=tráfico          forma=trafico          tipo=PALABRA terminal=trafico          -> trafico
 3  texto=a                forma=a                tipo=PALABRA terminal=a                -> a
 4  texto=el               forma=el               tipo=PALABRA terminal=el               -> el
 5  texto=proxy            forma=proxy            tipo=PALABRA terminal=proxy            -> <UNK>
 6  texto=10.0.0.5         forma=10.0.0.5         tipo=IP      terminal=<IP>             -> <IP>
 7  texto=desde            forma=desde            tipo=PALABRA terminal=desde            -> desde
 8  texto=192.168.50.0/24  forma=192.168.50.0/24  tipo=CIDR    terminal=<CIDR>           -> <CIDR>
 9  texto=por              forma=por              tipo=PALABRA terminal=por              -> por
10  texto=el               forma=el               tipo=PALABRA terminal=el               -> el
11  texto=puerto           forma=puerto           tipo=PALABRA terminal=puerto           -> puerto
12  texto=8080             forma=8080             tipo=NUM     terminal=<NUM>            -> <NUM>
13  texto=en               forma=en               tipo=PALABRA terminal=en               -> en
14  texto=Gi0/1            forma=gi0/1            tipo=IFAZ    terminal=<IFAZ>           -> <IFAZ>
```

---

## 4. Preguntas probables

1. **¿Por qué se reemplazan las direcciones IP, CIDR y puertos por `<IP>`, `<CIDR>` y `<NUM>` antes del HMM y del CYK?**  
   Porque las direcciones IPv4 posibles son $2^{32}$ y los puertos $65\,536$: si se pusieran literales en la gramática o en los modelos estadísticos habría explosión del vocabulario y dispersión de datos (*data sparsity*). Con terminales de clase, la gramática solo necesita `DIR -> "<IP>"`, mientras cada objeto `Token` conserva el valor original en `texto`/`forma` para que el intérprete semántico (M7) y el generador de reglas (M8) recuperen la IP o el puerto exacto.

2. **¿Qué hace `tokenizar` con entradas mal formadas como `10.0.0.256` o `10.0.0.0/33`?**  
   Las expresiones regulares validan estrictamente cada octeto en `0..255` y el prefijo CIDR en `0..32` (y rangos con $0 \le a \le b \le 65\,535$). Por eso `10.0.0.256` y `10.0.0.0/33` **no** se clasifican como `IP` ni `CIDR`: caen en `PALABRA`, no aparecen en el léxico y se tratan como `<UNK>` en lugar de generar reglas inválidas.

3. **¿Cómo se generó el corpus sintético (`datos/generador_corpus.py`) y por qué no es circular?**  
   El generador muestrea **primero** la `FormaLogica` objetivo (acción, servicio/protocolo, direcciones, puertos, tasa o redirección) y **después** construye simultáneamente la frase en español y su árbol de oro usando las reglas de `reglas.pcfg`. Nunca llama al intérprete semántico (`semantica.py`, rol 2) para etiquetar el corpus, lo que permite evaluar al intérprete de forma independiente sobre el 100 % de los árboles generados (y verificar que coincide al 100 % en los 5 000 registros).
