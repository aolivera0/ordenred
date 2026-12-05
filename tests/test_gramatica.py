"""Pruebas de la gramática de producción src/ordenred/gramatica/reglas.pcfg (C1, C2). Dueño: rol 1.

Analizan órdenes reales con el tokenizador real: la gramática solo sirve si acepta los terminales que
produce `tokenizar` ("<IP>", "<CIDR>", "<NUM>", "<RANGO>", "<IFAZ>" y las formas sin tildes).
"""
import unittest

from tests import FIXTURES, RAIZ
from ordenred.arbol import a_corchetes
from ordenred.corpus import cargar_jsonl
from ordenred.cyk import ParserCYK
from ordenred.hmm import preterminales_de_palabra
from ordenred.pcfg import PCFG
from ordenred.tokenizador import TIPOS, tokenizar

GRAMATICA = RAIZ / "src" / "ordenred" / "gramatica" / "reglas.pcfg"

# Una o más órdenes por acción de semantica.ACCIONES, escritas como las escribiría un usuario
ORDENES = {
    "PERMITIR": ["permite el trafico hacia 192.168.1.10 por el puerto 80", "Acepta el ping desde cualquiera",
                 "abre los puertos 1000-2000 para el servidor web",
                 "permite el trafico tcp entrante por la interfaz eth0"],
    "BLOQUEAR": ["bloquea el ssh desde la red de invitados", "Bloquea el tráfico desde 10.0.0.0/8",
                 "Quiero bloquear todo el tráfico UDP hacia 8.8.8.8", "deniega icmp desde cualquier origen",
                 "bloquea el SSH hacia el servidor web en eth0"],
    "RECHAZAR": ["rechaza las conexiones de 10.0.0.5 por el puerto 22"],
    "LIMITAR": ["limita el ssh a 10 conexiones por minuto"],
    "REDIRIGIR": ["redirige el puerto 80 al puerto 8080", "redirige el tráfico web hacia 10.0.0.5"],
    "ELIMINAR": ["elimina la regla 3", "borra todas las reglas"],
    "LISTAR": ["lista las reglas", "muestra las reglas de la cadena input"],
}

# Ambigüedades buscadas a propósito (DIVISION_DE_TRABAJO.md §2) para E3
AMBIGUAS = {
    "coordinación": "permite http y ssh desde la red de invitados",
    "adjunción": "bloquea el acceso al servidor de la red de invitados",
    "puerto de origen o de destino": "rechaza las conexiones de 10.0.0.5 por el puerto 22",
}


class TestGramatica(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = PCFG.desde_archivo(GRAMATICA)  # valida formato, sumas, símbolos definidos y S
        cls.parser = ParserCYK(cls.g)

    def analizar(self, orden, k=10):
        tokens = tokenizar(orden)
        return self.parser.analizar([t.terminal for t in tokens], k=k, tokens=tokens)

    def test_terminales_especiales_del_tokenizador(self):
        for tipo in TIPOS:
            if tipo != "PALABRA":
                lexicos = {r.terminal_lexico for r in self.g.reglas if r.es_lexica}
                self.assertIn(f"<{tipo}>", lexicos, f"falta una regla léxica para <{tipo}>")

    def test_sin_direcciones_ni_numeros_literales(self):
        # Un terminal literal como "10.0.0.1" o "80" nunca coincide con la salida del tokenizador
        for r in self.g.reglas:
            if r.es_lexica and not r.terminal_lexico.startswith("<"):
                tokens = tokenizar(r.terminal_lexico)
                self.assertEqual([t.tipo for t in tokens], ["PALABRA"], r.terminal_lexico)
                self.assertEqual(tokens[0].terminal, r.terminal_lexico, "debe estar normalizado (C1)")

    def test_ordenes_de_las_siete_acciones(self):
        for accion, ordenes in ORDENES.items():
            for orden in ordenes:
                with self.subTest(accion=accion, orden=orden):
                    self.assertGreater(len(self.analizar(orden)), 0)

    def test_ambiguedades_buscadas(self):
        for tipo, orden in AMBIGUAS.items():
            with self.subTest(tipo=tipo):
                arboles = self.analizar(orden)
                self.assertGreaterEqual(len(arboles), 2)
                self.assertEqual(len({a_corchetes(a) for a in arboles}), len(arboles))  # distintos

    def test_orden_sin_ambiguedad(self):
        self.assertEqual(len(self.analizar("bloquea ssh")), 1)
        self.assertEqual(len(self.analizar("elimina la regla 3")), 1)

    def test_fuera_de_la_gramatica(self):
        self.assertEqual(self.analizar("hola que tal"), [])

    def test_amplia_la_mini_gramatica(self):
        # Los árboles de oro del mini corpus son árboles de esta gramática (mismas etiquetas para el HMM)
        for r in cargar_jsonl(FIXTURES / "mini_corpus.jsonl"):
            with self.subTest(id=r["id"]):
                self.assertIn(r["arbol"], [a_corchetes(a) for a in self.analizar(r["orden"])])
        mini = PCFG.desde_archivo(FIXTURES / "mini.pcfg")
        faltan = {(r.izq, r.der) for r in mini.reglas} - {(r.izq, r.der) for r in self.g.reglas}
        self.assertEqual(faltan, set())

    def test_etiquetas_del_hmm(self):
        etiquetas = {e for r in cargar_jsonl(FIXTURES / "mini_corpus.jsonl") for e in r["etiquetas"]}
        preterminales = {r.izq for r in self.g.reglas if r.es_lexica}
        self.assertLessEqual(etiquetas, preterminales)
        # Las categorías que solo producen terminales especiales no deben etiquetar palabras desconocidas
        self.assertTrue({"DIR", "NUMERO", "RANGO", "IFAZ"}.isdisjoint(preterminales_de_palabra(self.g)))

    def test_tamano(self):
        estructurales = [r for r in self.g.reglas if not r.es_lexica]
        palabras = {r.terminal_lexico for r in self.g.reglas if r.es_lexica and not r.terminal_lexico.startswith("<")}
        self.assertGreaterEqual(len(estructurales), 40)
        self.assertGreaterEqual(len(palabras), 120)


if __name__ == "__main__":
    unittest.main()
