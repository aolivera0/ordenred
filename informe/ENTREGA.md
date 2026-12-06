# Entrega final (lunes 7-dic-2026)

Dueño: rol 7.
La envía **un solo integrante**, como respuesta al correo del profesor.

## 1. Datos de los integrantes (recoger el viernes 4)

Cada integrante:
- llena **su fila** con el nombre exactamente como aparece en el SIA;
- llena la frase de su rol, que va en la portada del PDF.

No suba documentos de identidad al repositorio. Esta tabla se llena en una copia local o en el chat del grupo; aquí solo se marca quién ya entregó.

| Rol | Integrante | Nombre SIA | Documento | Código | Correo UNAL | Frase del rol | ¿Entregó? |
|---|---|---|---|---|---|---|---|
| 1 | Sergio Nicolas Siabatto Cleves | | | | | | ☐ |
| 2 | Jose Sebastian Alarcon Bravo | | | | | | ☐ |
| 3 | Juan Sebastián Umaña Camacho | | | | | | ☐ |
| 4 | Mateo Herrera Muñoz | | | | | | ☐ |
| 5 | Alejandro Argüello Muñoz | | | | | | ☐ |
| 6 | Edwin Felipe Pinilla Peralta | | | | | | ☐ |
| 7 | Angel Humberto Olivera Pinzón | | | | | | ☐ |

## 2. Lista de verificación antes de enviar

**PDF y contenido**
- [x] `informe/main.tex` compila con `\pendientesfalse`: la compilación falla si queda algún `\pendiente`.
- [ ] `latexmk -pdf main.tex` compila sin advertencias.
- [ ] El PDF cubre los literales a–f:
  - marco teórico;
  - problema;
  - diseño UML;
  - código;
  - manuales de usuario y técnico;
  - al menos 3 escenarios.
- [ ] El resumen tiene como máximo 250 palabras.
- [ ] La portada trae los 7 integrantes con su rol (sin códigos de estudiante) y la frase de aporte de cada uno, revisada por su dueño.
- [ ] Las figuras están regeneradas con el código congelado:
  ```
  PYTHONPATH=src python3 experimentos/runner.py todos --semillas 5 --figuras
  ```
- [x] El hash de `experimentos-v1` (`173785414297`) está anotado en §4.1 y §6.1.

**Código y paquete**
- [ ] `python3 -m unittest` pasa en limpio (también con `docker compose run --rm ordenred`).
- [ ] `python3 informe/empaquetar.py` genera `OrdenRed_entrega.zip`.
- [ ] Se descomprime el `.zip` en otra carpeta y, siguiendo el manual de usuario, corren las pruebas y la CLI.

**Correo**
- [ ] El correo se envía como respuesta al hilo del profesor, con el PDF y el `.zip` adjuntos.
- [ ] Se pide en el mismo correo la autorización pendiente: grupo de 7 integrantes y uso de NumPy/matplotlib.

## 3. Borrador del correo

> **Asunto:** RE: [asunto original del profesor] — Entrega proyecto final: OrdenRed
>
> Profesor Jorge Eduardo Ortiz Triviño, cordial saludo.
>
> Adjuntamos la entrega del proyecto final de Modelos Estocásticos y Simulación en Computación y Comunicaciones:
>
> - **Informe (PDF único):** `OrdenRed_informe.pdf`. Contiene:
>   - marco teórico;
>   - descripción y justificación del problema;
>   - diseño en UML;
>   - descripción del código fuente;
>   - manuales de usuario y técnico;
>   - cinco escenarios de prueba con su análisis.
> - **Código, datos y resultados:** `OrdenRed_entrega.zip`. Las instrucciones de instalación están en el `README.md` y en el manual de usuario.
>
> **El proyecto.** OrdenRed traduce órdenes en español a reglas de iptables y ACL extendidas de Cisco. Usa las técnicas del capítulo 24 de Russell y Norvig (4.ª ed. global):
> - n-gramas con suavizado y corrector de canal ruidoso;
> - Naive Bayes y regresión logística;
> - HMM con Viterbi;
> - PCFG estimada desde un *treebank* y CYK probabilístico;
> - gramática aumentada para la semántica.
>
> Todas se implementaron desde cero en Python. NumPy se usa solo para arreglos y aritmética, y matplotlib solo para las figuras.
>
> [Párrafo sobre las solicitudes pendientes: grupo de 7 integrantes; uso de NumPy y matplotlib; uso de IA, si aplica. Lo redacta el grupo.]
>
> **Integrantes**
>
> | Nombre | Código | Correo |
> |---|---|---|
> | … | … | … |
> | (7 filas, de la tabla de la §1) | | |
>
> Quedamos atentos a la fecha y hora de la sustentación.
>
> Atentamente,
> [Nombre de quien envía], en nombre del grupo
