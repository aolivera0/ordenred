# Ejercicio 8 · Árbol → forma lógica → iptables y ACL

**Prepara:** Rol 2 (Jose Sebastian Alarcon Bravo); borrador del rol 7, para revisión · **Tiempo objetivo a mano:** 6 min  
**Módulo:** `src/ordenred/semantica.py`, `objetos.py` y `generador_reglas.py` (M7 y M8, contrato C4; AIMA 4.ª ed., §24.4, §24.4.1 y §24.4.2). En el informe: §1.5.

---

## 1. Enunciado

### Parte A

El CYK devuelve este árbol para `bloquea ssh y telnet desde 172.16.0.0/20`:

```
(S (SV (SV (VACC bloquea)
           (SN (SN (SERV ssh))
               (SNC (CONJ y) (SN (SERV telnet)))))
       (SP (PORIG desde) (SN (DIR 172.16.0.0/20)))))
```

Tabla de objetos: ssh → (tcp, 22), telnet → (tcp, 23).

1. Componga el significado de abajo hacia arriba y escriba la(s) forma(s) lógica(s).
2. Escriba las reglas de iptables (cadena INPUT) y de ACL extendida 101 de Cisco.
3. Calcule a mano la máscara *wildcard* de /20.

### Parte B

Para `permite el ping por el puerto 80`, el árbol es
`(S (SV (SV (VACC permite) (SN (DET el) (NUC (SERV ping)))) (SP (PPUERTO por) (SN (DET el) (NUC (NPUERTO puerto) (NUMERO 80))))))`, con ping → (icmp, sin puerto).

¿Qué responde el intérprete y en qué paso?

---

## 2. Solución a mano, paso a paso

### Parte A · Composición

**Hojas** (semántica léxica, cada categoría dice cómo leer la palabra):
- VACC `bloquea` → {acción: BLOQUEAR}
- SERV `ssh` → {protocolo: tcp, puerto destino: 22}
- CONJ `y` → {} (no aporta)
- SERV `telnet` → {protocolo: tcp, puerto destino: 23}
- PORIG `desde` → papel: origen
- DIR `172.16.0.0/20` → {dirección: 172.16.0.0/20}, todavía sin papel

**Nodos**, de abajo hacia arriba:

1. SNC → CONJ SN: «y» no aporta → [{tcp, 23}]
2. SN → SN SNC: **coordinación**. No se unifica: se suman las alternativas → [{tcp, 22}, {tcp, 23}]
3. SV → VACC SN: la acción se une a cada alternativa → [{BLOQUEAR, tcp, 22}, {BLOQUEAR, tcp, 23}]
4. SP → PORIG SN: la preposición le da papel a la dirección → {origen: 172.16.0.0/20}
5. SV → SV SP: el complemento se une a **cada** alternativa:
   - {BLOQUEAR, tcp, 22, origen 172.16.0.0/20}
   - {BLOQUEAR, tcp, 23, origen 172.16.0.0/20}
6. S → SV: igual. Al cerrar se aplican los valores por omisión: sin cadena → INPUT; sin destino → cualquiera.

**Formas lógicas** (dos, por la coordinación):
- Bloquear(x) ∧ Origen(x, 172.16.0.0/20) ∧ Puerto(x, 22) ∧ Proto(x, tcp)
- Bloquear(x) ∧ Origen(x, 172.16.0.0/20) ∧ Puerto(x, 23) ∧ Proto(x, tcp)

### Parte A · Máscara *wildcard* de /20

- Máscara de red /20: 20 unos y 12 ceros → 11111111.11111111.11110000.00000000 = 255.255.240.0
- *Wildcard* = complemento a uno = 255.255.255.255 − 255.255.240.0 = **0.0.15.255**
- Fórmula: 2^(32−20) − 1 = 4 095 = 15·256 + 255, es decir, 0.0.15.255.

### Parte A · Reglas

BLOQUEAR → `-j DROP` en iptables y `deny` en la ACL. Un extremo sin restricción es `any`; una red es «red *wildcard*».

```
iptables -A INPUT -s 172.16.0.0/20 -p tcp --dport 22 -j DROP
iptables -A INPUT -s 172.16.0.0/20 -p tcp --dport 23 -j DROP

access-list 101 deny tcp 172.16.0.0 0.0.15.255 any eq 22
access-list 101 deny tcp 172.16.0.0 0.0.15.255 any eq 23
```

En la ACL el orden es: protocolo, origen, destino y luego el puerto de destino (`eq`).

### Parte B · Contradicción

1. SERV `ping` → {protocolo: icmp}, sin puerto.
2. NUC → NPUERTO NUMERO → {puerto: 80}, todavía sin papel. SP → PPUERTO SN → {puerto destino: 80}.
3. SV → SV SP une {PERMITIR, icmp} con {puerto destino 80}. Son campos distintos, así que la unificación **no** falla.
4. Al **cerrar** la forma lógica, el intérprete comprueba que icmp no lleve puerto y lanza:
   `ValueError: contradicción: icmp (ping) no admite puerto`.

La orden no produce reglas. El sistema lo informa como advertencia en lugar de inventar una regla incoherente.

---

## 3. Verificación con el código

```bash
PYTHONPATH=src python3 -c '
from ordenred.arbol import desde_corchetes
from ordenred.generador_reglas import a_acl_cisco, a_iptables
from ordenred.objetos import TablaObjetos
from ordenred.semantica import Interprete
from ordenred.tokenizador import tokenizar
interprete = Interprete(TablaObjetos.desde_archivo("src/ordenred/gramatica/objetos.json"))
orden = "bloquea ssh y telnet desde 172.16.0.0/20"
arbol = desde_corchetes("(S (SV (SV (VACC bloquea) (SN (SN (SERV ssh)) (SNC (CONJ y) (SN (SERV telnet))))) (SP (PORIG desde) (SN (DIR 172.16.0.0/20)))))", tokenizar(orden))
fls = interprete.interpretar(arbol)
for fl in fls:
    print(fl.a_logica())
print(a_iptables(fls))
print(a_acl_cisco(fls))
orden = "permite el ping por el puerto 80"
arbol = desde_corchetes("(S (SV (SV (VACC permite) (SN (DET el) (NUC (SERV ping)))) (SP (PPUERTO por) (SN (DET el) (NUC (NPUERTO puerto) (NUMERO 80))))))", tokenizar(orden))
try:
    interprete.interpretar(arbol)
except ValueError as error:
    print("ValueError:", error)
'
```

Salida real:

```text
Bloquear(x) ∧ Origen(x, 172.16.0.0/20) ∧ Puerto(x, 22) ∧ Proto(x, tcp)
Bloquear(x) ∧ Origen(x, 172.16.0.0/20) ∧ Puerto(x, 23) ∧ Proto(x, tcp)
['iptables -A INPUT -s 172.16.0.0/20 -p tcp --dport 22 -j DROP', 'iptables -A INPUT -s 172.16.0.0/20 -p tcp --dport 23 -j DROP']
['access-list 101 deny tcp 172.16.0.0 0.0.15.255 any eq 22', 'access-list 101 deny tcp 172.16.0.0 0.0.15.255 any eq 23']
ValueError: contradicción: icmp (ping) no admite puerto
```

El *pipeline* completo (`python3 -m ordenred.cli traducir "bloquea ssh y telnet desde 172.16.0.0/20" --arbol`) da ese mismo árbol y esas mismas reglas. Pruebas: `tests/test_semantica.py` y `tests/test_generador_reglas.py`.

---

## 4. Preguntas probables

1. **¿Cuándo falla la unificación propiamente dicha?**
   - Cuando dos hijos traen el mismo campo con valores distintos. Por ejemplo, `permite el trafico udp por el puerto ssh`: «udp» da protocolo udp y «ssh» da tcp, y sale `contradicción de protocolo: udp y ssh (tcp)`.
2. **¿Por qué la coordinación no se unifica?**
   - Porque unificar {tcp, 22} con {tcp, 23} sería una contradicción de puerto. «ssh y telnet» significa dos reglas, no una regla con dos puertos. Por eso el intérprete devuelve una lista de formas lógicas.
3. **¿Cómo queda una IP suelta en la ACL? ¿Y RECHAZAR?**
   - Una IP sin prefijo se escribe `host 10.0.0.5`. Un /32 escrito como CIDR sale `10.0.0.5 0.0.0.0`, que es equivalente.
   - RECHAZAR es `-j REJECT` en iptables (avisa al origen), pero en IOS solo existe `deny`.
4. **¿Por qué la ACL no lleva la interfaz?**
   - En IOS una ACL se define aparte y luego se aplica a una interfaz con `ip access-group 101 in`. La entrada de la ACL no tiene campo de interfaz.
5. **¿Qué tiene de «semántica» la gramática de OrdenRed (§24.4.2)?**
   - Sus categorías ya dicen qué hacer con la palabra: SERV se busca en la tabla de servicios, DIR es una dirección, PORIG marca un origen. En una gramática puramente sintáctica todas serían sustantivos y preposiciones.
