"""Prueba de humo de la GUI. Dueño: rol 6. Se salta sin tkinter o sin pantalla (en Linux: xvfb-run)."""
import os
import shutil
import sys
import unittest

try:
    import tkinter
except ImportError:  # python3-tk no instalado
    tkinter = None


@unittest.skipIf(tkinter is None, "tkinter no está instalado (sudo apt install python3-tk)")
@unittest.skipIf(sys.platform.startswith("linux") and not os.environ.get("DISPLAY"), "sin pantalla (use xvfb-run)")
class TestGUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.demo_fixtures import fabrica
        from tests.dobles import modelos_fixtures

        cls.dir_modelos = modelos_fixtures()
        cls.fabrica = staticmethod(fabrica(cls.dir_modelos))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir_modelos, ignore_errors=True)

    def setUp(self):
        from ordenred.gui import AplicacionOrdenRed

        self.raiz = tkinter.Tk()
        self.app = AplicacionOrdenRed(self.raiz, self.fabrica)

    def tearDown(self):
        self.raiz.destroy()

    def test_traducir_llena_todos_los_paneles(self):
        self.app.var_orden.set("permite el trafico hacia 192.168.1.10 por el puerto 80")
        self.app.traducir()
        self.raiz.update()
        self.assertEqual(len(self.app.pestanas.tabs()), 3)  # k = 3 por omisión
        self.assertIn("-j ACCEPT", self.app.txt_ipt.get("1.0", "end"))
        self.assertIn("permit tcp any host 192.168.1.10 eq 80", self.app.txt_acl.get("1.0", "end"))
        self.assertIn("orden ambigua", self.app.txt_adv.get("1.0", "end"))
        self.assertTrue(self.app.cv_barras.find_all())

    def test_copiar(self):
        self.app.var_orden.set("bloquea ssh")
        self.app.traducir()
        self.app.copiar(self.app.txt_ipt)
        self.assertEqual(self.raiz.clipboard_get(), "iptables -A INPUT -p tcp --dport 22 -j DROP")

    def test_sin_analisis_muestra_pestana_vacia(self):
        self.app.var_orden.set("desde bloquea")
        self.app.traducir()
        self.assertEqual(len(self.app.pestanas.tabs()), 1)
        self.assertIn("sin análisis", self.app.txt_adv.get("1.0", "end"))


if __name__ == "__main__":
    unittest.main()
