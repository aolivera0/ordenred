"""Pruebas de la CLI. Dueño: rol 6. Usan los dobles de tests/dobles.py para los roles 2, 3 y 5."""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tests import FIXTURES
from tests.demo_fixtures import fabrica
from tests.dobles import modelos_fixtures, tokenizar_doble

from ordenred import cli


class TestCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir_modelos = modelos_fixtures()
        cls.fabrica = staticmethod(fabrica(cls.dir_modelos))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir_modelos, ignore_errors=True)

    def correr(self, *argv, **kw):
        out = io.StringIO()
        codigo = cli.main(list(argv), fabrica_pipeline=self.fabrica, salida=out, **kw)
        return codigo, out.getvalue()

    def test_argumentos(self):
        a = cli.construir_parser().parse_args(
            ["traducir", "x", "--formato", "acl", "--k", "2", "--sin-corrector", "--clasificador", "rl", "--arbol"]
        )
        self.assertEqual((a.formato, a.k, a.sin_corrector, a.clasificador, a.arbol), ("acl", 2, True, "rl", True))
        cfg = cli.config_desde_args(a)
        self.assertEqual((cfg["k"], cfg["usar_corrector"], cfg["clasificador"], cfg["estricto"]), (2, False, "rl", False))

    def test_traducir_ambos(self):
        codigo, texto = self.correr("traducir", "bloquea el ssh desde 10.0.0.0/8")
        self.assertEqual(codigo, 0)
        self.assertIn("iptables -A INPUT -s 10.0.0.0/8 -p tcp --dport 22 -j DROP", texto)
        self.assertIn("access-list 101 deny tcp 10.0.0.0 0.255.255.255 any eq 22", texto)
        self.assertIn("Intención: BLOQUEAR", texto)

    def test_formato_y_arbol(self):
        codigo, texto = self.correr("traducir", "bloquea ssh", "--formato", "acl", "--arbol")
        self.assertEqual(codigo, 0)
        self.assertNotIn("iptables -A", texto)
        self.assertIn("access-list 101 deny tcp any any eq 22", texto)
        self.assertIn("|-- VACC: bloquea", texto)
        self.assertIn("`-- SERV: ssh", texto)

    def test_k_y_json(self):
        codigo, texto = self.correr("traducir", "permite el trafico hacia 192.168.1.10 por el puerto 80", "--k", "4", "--json")
        datos = json.loads(texto)
        self.assertEqual(codigo, 0)
        self.assertEqual(len(datos["arboles"]), 4)
        self.assertEqual(datos["iptables"], ["iptables -A INPUT -d 192.168.1.10 -p tcp --dport 80 -j ACCEPT"])

    def test_sin_analisis_sale_con_1(self):
        codigo, texto = self.correr("traducir", "desde bloquea")
        self.assertEqual(codigo, 1)
        self.assertIn("sin análisis", texto)

    def test_k_invalido_sale_con_2(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            codigo, _ = self.correr("traducir", "bloquea ssh", "--k", "0")
        self.assertIn("--k", err.getvalue())
        self.assertEqual(codigo, 2)

    def test_lote(self):
        d = tempfile.mkdtemp()
        try:
            ruta = Path(d) / "ordenes.txt"
            ruta.write_text("# comentario\nbloquea ssh\n\npermite http desde 172.16.0.0/16\ndesde bloquea\n", encoding="utf-8")
            codigo, texto = self.correr("lote", str(ruta), "--formato", "iptables")
            self.assertEqual(codigo, 1)  # una de las tres no tiene análisis
            self.assertIn("iptables -A INPUT -p tcp --dport 22 -j DROP", texto)
            self.assertIn("iptables -A INPUT -s 172.16.0.0/16 -p tcp --dport 80 -j ACCEPT", texto)
            self.assertIn("2 de 3 órdenes con reglas.", texto)
        finally:
            shutil.rmtree(d)

    def test_entrenar(self):
        d = tempfile.mkdtemp()
        try:
            codigo, texto = self.correr("entrenar", "--corpus", str(FIXTURES / "mini_corpus.jsonl"),
                                        "--gramatica", str(FIXTURES / "mini.pcfg"), "--modelos", d,
                                        tokenizar=tokenizar_doble)
            self.assertEqual(codigo, 0, texto)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["hmm.json", "nb.json", "pcfg.pcfg", "rl.json"])
            self.assertIn("Modelos guardados: 4 de 4.", texto)
        finally:
            shutil.rmtree(d)

    def test_cli_real_informa_lo_pendiente(self):
        # Carpeta de modelos vacía: si se usara modelos/ y alguien ya corrió `entrenar`, no faltaría nada.
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as vacia:
            codigo = cli.main(["traducir", "bloquea ssh", "--modelos", vacia], salida=out)
        texto = out.getvalue()
        self.assertEqual(codigo, 0)
        self.assertIn("bloquea", texto)
        self.assertIn("iptables -A INPUT -p tcp --dport 22 -j DROP", texto)
        self.assertTrue("rol 3" in texto or "rol 4" in texto)


if __name__ == "__main__":
    unittest.main()
