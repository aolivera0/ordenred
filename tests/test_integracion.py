"""Pruebas de integración de punta a punta (texto -> reglas). Dueño: rol 5.

Entrena los modelos reales (NB, RL, HMM, PCFG M6) sobre `datos/train.jsonl` en un
directorio temporal y traduce 30 órdenes representativas de `datos/test.jsonl`
(cubriendo las 7 intenciones, redes con nombre, puertos, rangos, interfaces,
cadenas y coordinación) a través de `Pipeline.traducir` (contrato C7).

Mientras M2 (corrector, rol 3) siga en stub, se ejecuta con `usar_corrector=False`;
el resto de las etapas (M1, M3, M4, M5, M6, M7, M8) son 100 % reales.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ordenred.corpus import cargar_jsonl
from ordenred.entrenamiento import entrenar_modelos
from ordenred.pipeline import Pipeline
from ordenred.semantica import ACCIONES, FormaLogica
from tests import RAIZ

DATOS = RAIZ / "datos"
TRAIN = DATOS / "train.jsonl"
TEST = DATOS / "test.jsonl"
GRAMATICA = RAIZ / "src" / "ordenred" / "gramatica" / "reglas.pcfg"
OBJETOS = RAIZ / "src" / "ordenred" / "gramatica" / "objetos.json"


def _seleccionar_30_ordenes(registros: list[dict]) -> list[dict]:
    """Elige 30 órdenes deterministas de `test.jsonl` cubriendo las 7 acciones y coordinación."""
    elegidas: list[dict] = []
    usados: set[str] = set()

    # Al menos 3 órdenes por cada una de las 7 intenciones (21)
    for accion in ACCIONES:
        tomadas = 0
        for r in registros:
            if r["intencion"] == accion and r["id"] not in usados:
                elegidas.append(r)
                usados.add(r["id"])
                tomadas += 1
                if tomadas == 3:
                    break

    # Al menos 3 órdenes con coordinación (múltiples formas lógicas)
    tomadas_coord = 0
    for r in registros:
        if len(r["formas_logicas"]) > 1 and r["id"] not in usados:
            elegidas.append(r)
            usados.add(r["id"])
            tomadas_coord += 1
            if tomadas_coord == 3:
                break

    # Completar hasta 30 con las primeras restantes
    for r in registros:
        if len(elegidas) >= 30:
            break
        if r["id"] not in usados:
            elegidas.append(r)
            usados.add(r["id"])

    return elegidas[:30]


@unittest.skipUnless(
    TRAIN.is_file() and TEST.is_file() and GRAMATICA.is_file() and OBJETOS.is_file(),
    "faltan datos/train.jsonl, datos/test.jsonl, reglas.pcfg u objetos.json",
)
class TestIntegracionPuntaAPunta(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir_modelos = Path(cls._tmp.name)
        resumen = entrenar_modelos(
            ruta_train=TRAIN,
            dir_modelos=cls.dir_modelos,
            ruta_gramatica=GRAMATICA,
            epocas_rl=150,
        )
        if resumen["errores"]:
            raise RuntimeError(f"falló el entrenamiento de modelos: {resumen['errores']}")

        cls.pipeline = Pipeline(
            {
                "ruta_gramatica": str(GRAMATICA),
                "ruta_objetos": str(OBJETOS),
                "dir_modelos": str(cls.dir_modelos),
                "usar_corrector": False,
                "clasificador": "nb",
                "usar_hmm": True,
                "usar_pcfg_aprendida": True,
                "k": 3,
                "estricto": True,
            }
        )
        cls.muestra = _seleccionar_30_ordenes(cargar_jsonl(TEST))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_muestra_tiene_30_ordenes_y_cubre_las_7_acciones(self):
        self.assertEqual(len(self.muestra), 30)
        self.assertEqual({r["intencion"] for r in self.muestra}, set(ACCIONES))

    def test_30_ordenes_de_punta_a_punta(self):
        aciertos_intencion = 0
        aciertos_regla = 0

        for r in self.muestra:
            with self.subTest(id=r["id"], orden=r["orden"]):
                res = self.pipeline.traducir(r["orden"])
                self.assertEqual([t.forma for t in res.tokens], r["tokens"])
                self.assertTrue(res.arboles, f"CYK no devolvió árboles para {r['orden']!r}")
                self.assertTrue(res.formas_logicas, f"sin formas lógicas para {r['orden']!r}")
                self.assertTrue(res.iptables, f"sin reglas iptables para {r['orden']!r}")
                self.assertTrue(res.acl, f"sin reglas ACL para {r['orden']!r}")
                for etapa in ("tokenizar", "clasificar", "analizar", "interpretar", "generar"):
                    self.assertIn(etapa, res.tiempos_ms)
                    self.assertGreaterEqual(res.tiempos_ms[etapa], 0.0)

                if res.intencion == r["intencion"]:
                    aciertos_intencion += 1
                esperadas = [FormaLogica.desde_dict(d) for d in r["formas_logicas"]]
                if res.formas_logicas == esperadas and res.iptables == r["iptables"] and res.acl == r["acl"]:
                    aciertos_regla += 1

        # Umbrales altos de calidad en órdenes limpias dentro de la gramática
        self.assertGreaterEqual(aciertos_intencion, 29, f"intención: {aciertos_intencion}/30")
        self.assertGreaterEqual(aciertos_regla, 27, f"reglas exactas: {aciertos_regla}/30")

    def test_orden_con_palabra_desconocida_usa_hmm(self):
        # Palabra desconocida en posición de verbo o sustantivo: el HMM propone etiqueta sin fallar
        res = self.pipeline.traducir("bloquea el trafico desde 10.0.0.5")
        self.assertEqual(res.intencion, "BLOQUEAR")
        self.assertEqual(res.iptables, ["iptables -A INPUT -s 10.0.0.5 -j DROP"])
        self.assertEqual(res.acl, ["access-list 101 deny ip host 10.0.0.5 any"])


if __name__ == "__main__":
    unittest.main()
