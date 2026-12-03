"""Pruebas de la lógica de presentación que comparten la CLI y la GUI (sin pantalla). Dueño: rol 6."""
import math
import unittest

from tests import tokens_fixture

from ordenred.arbol import desde_corchetes
from ordenred.presentacion import (
    a_pixeles,
    arbol_ascii,
    barras_intencion,
    disponer_arbol,
    formato_prob,
    segmentos_correcciones,
    texto_formas_logicas,
)
from ordenred.semantica import FormaLogica
from ordenred.tokenizador import Token

ARBOL = "(S (SV (VACC bloquea) (SN (SERV ssh))))"


class TestPresentacion(unittest.TestCase):
    def setUp(self):
        self.arbol = desde_corchetes(ARBOL, tokens_fixture(["bloquea", "ssh"]))
        self.arbol.logprob = math.log(0.0225)

    def test_arbol_ascii(self):
        self.assertEqual(
            arbol_ascii(self.arbol),
            ["S", "`-- SV", "    |-- VACC: bloquea", "    `-- SN", "        `-- SERV: ssh"],
        )

    def test_disponer_arbol(self):
        nodos = disponer_arbol(self.arbol)
        por_texto = {n.texto: n for n in nodos}
        self.assertEqual(nodos[0].texto, "S")
        self.assertIsNone(nodos[0].padre)
        self.assertEqual((por_texto["bloquea"].x, por_texto["ssh"].x), (0.0, 1.0))
        self.assertEqual(por_texto["bloquea"].y, por_texto["ssh"].y)  # palabras en la última fila
        self.assertEqual(por_texto["SV"].x, 0.5)  # centrado sobre sus hijos
        self.assertEqual(por_texto["S"].detalle, "P = 0.0225")
        self.assertTrue(all(n.y > nodos[n.padre].y for n in nodos if n.padre is not None))
        pos, (ancho, alto) = a_pixeles(nodos, ancho_columna=100, alto_fila=50, margen=10)
        self.assertEqual(pos[0], (60.0, 10))
        self.assertEqual((ancho, alto), (120, 220))

    def test_barras(self):
        self.assertEqual(
            barras_intencion({"PERMITIR": 0.25, "BLOQUEAR": 0.75}, largo_max=100),
            [("BLOQUEAR", 0.75, 75), ("PERMITIR", 0.25, 25)],
        )

    def test_segmentos_correcciones(self):
        tokens = [Token("bloquea", "bloquea", "PALABRA"), Token("el", "el", "PALABRA"), Token("ssh", "ssh", "PALABRA")]
        self.assertEqual(
            segmentos_correcciones(tokens, [("bloqea", "bloquea", -1.0), ("sh", "ssh", -2.0)]),
            [("bloquea", "bloqea"), ("el", None), ("ssh", "sh")],
        )

    def test_formas_logicas_con_a_logica_pendiente(self):
        lineas = texto_formas_logicas([FormaLogica("BLOQUEAR", "tcp", puerto_destino=(22, 22))])
        self.assertIn('"accion": "BLOQUEAR"', lineas[0])  # a_logica (rol 2) aún es stub: cae en a_dict

    def test_formato_prob(self):
        self.assertEqual(formato_prob(-math.inf), "0")
        self.assertEqual(formato_prob(math.log(0.5)), "0.5")
        self.assertEqual(formato_prob(math.log(1.5116544e-06)), "1.512e-06")


if __name__ == "__main__":
    unittest.main()
