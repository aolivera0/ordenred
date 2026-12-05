"""Pruebas de la tabla de servicios y redes (rol 2)."""
import json
import re
import tempfile
import unittest
from pathlib import Path

from tests import FIXTURES, RAIZ
from ordenred.objetos import TablaObjetos

OBJETOS = RAIZ / "src" / "ordenred" / "gramatica" / "objetos.json"
GRAMATICA = RAIZ / "src" / "ordenred" / "gramatica" / "reglas.pcfg"


def _lexico(categoria: str) -> set[str]:
    patron = re.compile(rf'^{categoria}\s+->\s+"([^"]+)"')
    palabras = set()
    for linea in GRAMATICA.read_text(encoding="utf-8").splitlines():
        linea = linea.split("#")[0].strip()
        coincidencia = patron.match(linea)
        if coincidencia:
            palabras.add(coincidencia.group(1))
    return palabras


class TestTablaObjetos(unittest.TestCase):
    def test_tabla_vacia(self):
        tabla = TablaObjetos()
        self.assertIsNone(tabla.servicio("ssh"))
        self.assertIsNone(tabla.red("invitados"))
        self.assertIsNone(tabla.servicio(None))
        self.assertIsNone(tabla.red(None))

    def test_fixture_mini(self):
        tabla = TablaObjetos.desde_archivo(str(FIXTURES / "mini_objetos.json"))
        self.assertEqual(tabla.servicio("ssh"), ("tcp", 22))
        self.assertEqual(tabla.servicio("HTTP"), ("tcp", 80))
        self.assertEqual(tabla.servicio("ping"), ("icmp", None))
        self.assertIsNone(tabla.servicio("smtp"))
        self.assertEqual(tabla.red("invitados"), "192.168.50.0/24")
        self.assertEqual(tabla.red("  Servidor Web "), "10.0.0.10")
        self.assertIsNone(tabla.red("narnia"))

    def test_el_json_del_proyecto_cubre_el_lexico_y_el_fixture(self):
        tabla = TablaObjetos.desde_archivo(str(OBJETOS))
        mini = TablaObjetos.desde_archivo(str(FIXTURES / "mini_objetos.json"))
        for nombre in ("ssh", "http", "ping"):
            self.assertEqual(tabla.servicio(nombre), mini.servicio(nombre), nombre)
        for nombre in ("invitados", "servidor web"):
            self.assertEqual(tabla.red(nombre), mini.red(nombre), nombre)
        for nombre in _lexico("SERV"):
            self.assertIsNotNone(tabla.servicio(nombre), nombre)
        for nombre in _lexico("NOMBRE"):
            self.assertIsNotNone(tabla.red(nombre), nombre)
        # «web» es un servicio y, aparte, el nombre de una red. No son la misma entrada.
        self.assertEqual(tabla.servicio("web"), ("tcp", 80))
        self.assertEqual(tabla.red("web"), "10.0.0.0/24")
        self.assertEqual(tabla.red("servidor web"), "10.0.0.10")
        self.assertNotEqual(set(_lexico("SERV")), set())
        self.assertNotEqual(set(_lexico("NOMBRE")), set())

    def test_direcciones_validas_en_los_bordes(self):
        tabla = TablaObjetos(
            redes={
                "todo": "0.0.0.0/0",
                "host": "255.255.255.255/32",
                "sola": "10.0.0.1",
            }
        )
        self.assertEqual(tabla.red("todo"), "0.0.0.0/0")
        self.assertEqual(tabla.red("host"), "255.255.255.255/32")
        self.assertEqual(tabla.red("sola"), "10.0.0.1")

    def test_rechaza_direcciones_y_servicios_malos(self):
        malos = [
            {"redes": {"x": "10.0.0.256"}},
            {"redes": {"x": "10.0.0"}},
            {"redes": {"x": "10.0.0.1/33"}},
            {"redes": {"x": "10.0.0.1/8/8"}},
            {"redes": {"x": "no-es-ip"}},
            {"redes": {"x": ""}},
            {"redes": {"": "10.0.0.1"}},
            {"servicios": {"x": ["sctp", 1]}},
            {"servicios": {"x": ["tcp"]}},
            {"servicios": {"x": ["icmp", 8]}},
            {"servicios": {"x": ["tcp", 70000]}},
            {"servicios": {"x": ["tcp", True]}},
            {"servicios": {"x": ["tcp", -1]}},
        ]
        for datos in malos:
            with self.subTest(datos=datos):
                with self.assertRaises(ValueError):
                    TablaObjetos(**datos)

    def test_archivo_mal_formado(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "objetos.json"
            ruta.write_text("{", encoding="utf-8")
            with self.assertRaises(ValueError):
                TablaObjetos.desde_archivo(str(ruta))
            ruta.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                TablaObjetos.desde_archivo(str(ruta))
            ruta.write_text(json.dumps({"servicios": {}, "redes": {}, "extra": 1}), encoding="utf-8")
            with self.assertRaises(ValueError):
                TablaObjetos.desde_archivo(str(ruta))
            ruta.write_text(json.dumps({"servicios": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                TablaObjetos.desde_archivo(str(ruta))
        with self.assertRaises(ValueError):
            TablaObjetos.desde_archivo(str(RAIZ / "no-existe-objetos.json"))


if __name__ == "__main__":
    unittest.main()
