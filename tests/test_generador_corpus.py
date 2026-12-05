"""Pruebas unitarias para datos/generador_corpus.py (generación y división 70/15/15). Dueño: rol 5."""
from __future__ import annotations

import unittest

from datos.generador_corpus import dividir, generar
from ordenred.arbol import desde_corchetes, reglas
from ordenred.corpus import validar_registro
from ordenred.objetos import TablaObjetos
from ordenred.pcfg import PCFG
from ordenred.semantica import ACCIONES, FormaLogica, Interprete
from ordenred.tokenizador import tokenizar
from tests import RAIZ

GRAMATICA = str(RAIZ / "src" / "ordenred" / "gramatica" / "reglas.pcfg")
OBJETOS = str(RAIZ / "src" / "ordenred" / "gramatica" / "objetos.json")


class TestGenerarCorpus(unittest.TestCase):
    def test_vacio_y_negativo(self):
        self.assertEqual(generar(0, 2026, GRAMATICA, OBJETOS), [])
        with self.assertRaises(ValueError):
            generar(-1, 2026, GRAMATICA, OBJETOS)

    def test_reproducible_con_semilla(self):
        a = generar(40, 2026, GRAMATICA, OBJETOS)
        b = generar(40, 2026, GRAMATICA, OBJETOS)
        c = generar(40, 999, GRAMATICA, OBJETOS)
        self.assertEqual(a, b)
        self.assertNotEqual([r["orden"] for r in a], [r["orden"] for r in c])

    def test_cumple_c5_gramatica_interprete_y_cubre_las_7_acciones(self):
        regs = generar(250, 2026, GRAMATICA, OBJETOS)
        self.assertEqual(len(regs), 250)

        pcfg = PCFG.desde_archivo(GRAMATICA)
        reglas_validas = {(r.izq, r.der) for r in pcfg.reglas}
        interp = Interprete(TablaObjetos.desde_archivo(OBJETOS))

        intenciones_vistas: set[str] = set()
        hay_ambigua = False
        hay_no_ambigua = False
        hay_coordinacion = False

        for r in regs:
            self.assertEqual(validar_registro(r), [], f"Registro inválido: {r['id']}")
            toks = tokenizar(r["orden"])
            self.assertEqual([t.forma for t in toks], r["tokens"])
            arbol = desde_corchetes(r["arbol"], toks)
            for reg_a in reglas(arbol):
                self.assertIn(reg_a, reglas_validas, f"Regla fuera de PCFG en {r['orden']!r}")
            esperadas = [FormaLogica.desde_dict(d) for d in r["formas_logicas"]]
            self.assertEqual(interp.interpretar(arbol), esperadas, f"Semántica difiere en {r['orden']!r}")
            intenciones_vistas.add(r["intencion"])
            hay_ambigua = hay_ambigua or r["ambigua"]
            hay_no_ambigua = hay_no_ambigua or (not r["ambigua"])
            hay_coordinacion = hay_coordinacion or (len(esperadas) > 1)

        self.assertEqual(intenciones_vistas, set(ACCIONES))
        self.assertTrue(hay_ambigua)
        self.assertTrue(hay_no_ambigua)
        self.assertTrue(hay_coordinacion)


class TestDividirCorpus(unittest.TestCase):
    def test_vacio(self):
        self.assertEqual(dividir([]), ([], [], []))

    def test_proporciones_estratificadas_y_sin_fugas(self):
        registros = [
            {"id": f"r-{i:04d}", "intencion": "BLOQUEAR" if i < 100 else "PERMITIR"}
            for i in range(200)
        ]
        copia = list(registros)
        train, dev, test = dividir(registros, semilla=2026)

        # No muta entrada
        self.assertEqual(registros, copia)
        # Conserva todos los elementos sin duplicados
        ids_train = {r["id"] for r in train}
        ids_dev = {r["id"] for r in dev}
        ids_test = {r["id"] for r in test}
        self.assertEqual(len(train), 140)
        self.assertEqual(len(dev), 30)
        self.assertEqual(len(test), 30)
        self.assertFalse(ids_train & ids_dev)
        self.assertFalse(ids_train & ids_test)
        self.assertFalse(ids_dev & ids_test)
        self.assertEqual(len(ids_train | ids_dev | ids_test), 200)

        # Estratificación exacta (70/15/15 por intención)
        for intencion in ("BLOQUEAR", "PERMITIR"):
            self.assertEqual(sum(r["intencion"] == intencion for r in train), 70)
            self.assertEqual(sum(r["intencion"] == intencion for r in dev), 15)
            self.assertEqual(sum(r["intencion"] == intencion for r in test), 15)

    def test_reproducible_con_semilla(self):
        registros = [{"id": f"r-{i}", "intencion": "BLOQUEAR"} for i in range(50)]
        a = dividir(registros, semilla=2026)
        b = dividir(registros, semilla=2026)
        c = dividir(registros, semilla=999)
        self.assertEqual(a, b)
        self.assertNotEqual([r["id"] for r in a[0]], [r["id"] for r in c[0]])


if __name__ == "__main__":
    unittest.main()
