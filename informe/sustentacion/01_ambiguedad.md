# Ejercicio 7 · Dos árboles de una orden ambigua: cuál gana

**Prepara:** Rol 1 (Sergio Nicolas Siabatto Cleves); borrador del rol 7, para revisión · **Tiempo objetivo a mano:** 5 min  
**Módulo:** `src/ordenred/pcfg.py` y `cyk.py` (M5 y M6; AIMA 4.ª ed., §24.2 y §24.3.2). En el informe: §1.4.4 y E3 (§6.4).

---

## 1. Enunciado

La orden `bloquea el ssh desde 10.0.0.0/8` tiene dos árboles en la gramática de OrdenRed:

```
T1 = (S (SV (SV (VACC bloquea) (SN (DET el) (NUC (SERV ssh))))
            (SP (PORIG desde) (SN (DIR 10.0.0.0/8)))))

T2 = (S (SV (VACC bloquea)
            (SN (SN (DET el) (NUC (SERV ssh)))
                (SP (PORIG desde) (SN (DIR 10.0.0.0/8))))))
```

Datos (probabilidades de `reglas.pcfg` y de la PCFG aprendida en `modelos/pcfg.pcfg`):

| Regla | Gramática inicial | PCFG aprendida |
|---|---|---|
| SV → SV SP | 0,4 | 0,594 |
| SN → SN SP | 0,12 | 0,000108 |

1. Diga en palabras qué significa cada árbol.
2. Sin multiplicar todas las reglas, calcule P(T1) / P(T2) con cada gramática y diga cuál gana.
3. ¿Qué parte de la probabilidad de los dos árboles se lleva el ganador en cada caso?
4. ¿Cambia la regla de iptables según el árbol?

---

## 2. Solución a mano, paso a paso

### 1. Lecturas

- **T1:** «desde 10.0.0.0/8» modifica al verbo: se bloquea el ssh que viene desde esa red.
- **T2:** «desde 10.0.0.0/8» modifica al sustantivo: se bloquea «el ssh desde esa red», como si fuera un objeto.

### 2. Cociente

P(T) es el producto de las probabilidades de todas sus reglas. Los dos árboles tienen las mismas reglas salvo una:
- los dos usan S → SV, SV → VACC SN, SN → DET NUC, SP → PORIG SN, SN → DIR y las mismas reglas léxicas;
- T1 usa además **SV → SV SP**, y T2 usa **SN → SN SP**.

Todo lo común se cancela:

- P(T1) / P(T2) = P(SV → SV SP) / P(SN → SN SP)
- Gramática inicial: 0,4 / 0,12 = **3,33** → gana T1.
- PCFG aprendida: 0,594 / 0,000108 ≈ **5 500** → gana T1, por mucho más.

En logaritmos: ln 3,33 = 1,20 y ln 5 500 = 8,62.

### 3. Parte del ganador

Si r = P(T1)/P(T2), el ganador se lleva r / (r + 1):
- Inicial: 3,33 / 4,33 = **0,769** (76,9 %).
- Aprendida: 5 500 / 5 501 = **0,9998** (la advertencia del sistema lo redondea a 100,0 %).

### 4. Regla

**No cambia.** En los dos árboles «desde» es PORIG y le da a la dirección el papel de origen. En T1 ese origen se une al SV y en T2 al SN, pero al final la unificación junta todo en la misma forma lógica:

- Bloquear(x) ∧ Origen(x, 10.0.0.0/8) ∧ Puerto(x, 22) ∧ Proto(x, tcp)
- `iptables -A INPUT -s 10.0.0.0/8 -p tcp --dport 22 -j DROP`

Por eso la advertencia «orden ambigua» aquí es inofensiva. La ambigüedad que sí cambia la regla es la de «de», que puede ser origen (PORIG) o pertenencia (PREP, «la red de invitados»). Es la que hizo fallar a la PCFG uniforme en E3.

---

## 3. Verificación con el código

```bash
PYTHONPATH=src python3 -c '
from ordenred.pipeline import Pipeline
for aprendida in (False, True):
    r = Pipeline({"usar_pcfg_aprendida": aprendida, "estricto": False}).traducir("bloquea el ssh desde 10.0.0.0/8")
    print("aprendida" if aprendida else "inicial", [round(a.logprob, 4) for a in r.arboles], r.iptables)
    print("  ", r.advertencias[-1])
'
```

Requiere los modelos entrenados (`python3 -m ordenred.cli entrenar`). Salida real:

```text
inicial [-15.5774, -16.7814] ['iptables -A INPUT -s 10.0.0.0/8 -p tcp --dport 22 -j DROP']
   orden ambigua: la gramática le da al menos 2 árboles; se usa el más probable, que concentra el 76.9 % de la probabilidad de los 2 mostrados
aprendida [-15.6888, -24.3048] ['iptables -A INPUT -s 10.0.0.0/8 -p tcp --dport 22 -j DROP']
   orden ambigua: la gramática le da al menos 2 árboles; se usa el más probable, que concentra el 100.0 % de la probabilidad de los 2 mostrados
```

Diferencias de log P: 16,7814 − 15,5774 = 1,204 = ln 3,33, y 24,3048 − 15,6888 = 8,616 = ln 5 500.

---

## 4. Preguntas probables

1. **¿Por qué SN → SN SP vale casi 0 en la PCFG aprendida?**
   - El generador del corpus siempre adjunta los complementos al verbo, así que la regla nunca aparece en los árboles de oro.
   - Solo conserva la masa del suavizado de Laplace: (0 + 1) / (c(SN) + |R_SN|). Sin suavizado sería 0 y T2 desaparecería.
2. **¿Qué es la ceguera léxica de la PCFG?**
   - La decisión depende solo de las dos reglas, no de las palabras: cualquier complemento («en eth0», «por el puerto 22») se adjunta al verbo por el mismo factor de 5 500.
   - Una PCFG lexicalizada condicionaría cada regla a la palabra núcleo y podría preferir adjunciones distintas según la palabra.
3. **¿Qué mostró E3?**
   - Con la PCFG aprendida, la lectura de oro quedó primera en el 100 % de las órdenes ambiguas; con una PCFG uniforme, en el 84 %.
   - Los errores de la uniforme fueron todos léxicos («de» como PORIG o PREP), no de adjunción.
4. **Si las dos lecturas dan la misma regla, ¿para qué sirven las probabilidades?**
   - Para las ambigüedades que sí cambian la regla, como la de «de» o la coordinación («permite http y ssh desde X»: ¿el origen vale para los dos?).
