"""Suite de tests para los tres métodos numéricos.

Cubre: correctitud matemática, manejo de errores, convergencia
y casos borde para Bisección, Falsa Posición y Punto Fijo.
"""

import math
import pytest

from proyecto_metodos_numericos.metodos.biseccion import biseccion, BisectionError
from proyecto_metodos_numericos.metodos.falsa_posicion import falsa_posicion, FalsaPosicionError
from proyecto_metodos_numericos.metodos.punto_fijo import (
    punto_fijo,
    PuntoFijoError,
    verificar_condicion_convergencia,
    derivada_numerica,
)
from proyecto_metodos_numericos.funciones.definiciones import (
    T_loadfactor,
    example_polynomial,
    g_crecimiento,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Funciones auxiliares para tests
# ═══════════════════════════════════════════════════════════════════════════════

def f_cuadratica(x: float) -> float:
    """x² - 2 = 0  =>  raíz = √2 ≈ 1.41421356."""
    return x * x - 2.0


def f_cubica(x: float) -> float:
    """x³ - x - 2 = 0  =>  raíz ≈ 1.52138."""
    return x**3 - x - 2.0


def f_sin(x: float) -> float:
    """sin(x) = 0  =>  raíz en π ≈ 3.14159 en [2, 4]."""
    return math.sin(x)


# ═══════════════════════════════════════════════════════════════════════════════
# Tests — Bisección
# ═══════════════════════════════════════════════════════════════════════════════

class TestBiseccion:
    """Tests del método de bisección."""

    def test_raiz_cuadrada_de_2(self):
        """Raíz de x²-2 en [1, 2] debe ser √2."""
        res = biseccion(f_cuadratica, 1.0, 2.0, tol=1e-10, max_iter=100)
        assert res["converged"] is True
        assert abs(res["root"] - math.sqrt(2)) < 1e-8

    def test_funcion_ejercicio_1_guia(self):
        """Raíz de T'(λ) en [0.5, 2.5] para el Ejercicio 1 (mínimo de T(λ))."""
        res = biseccion(T_loadfactor, 0.5, 2.5, tol=1e-6, max_iter=100)
        # Solo verificamos que encontró una raíz válida
        assert res["root"] is not None
        assert abs(T_loadfactor(res["root"])) < 1e-4

    def test_iteraciones_decrecen_intervalo(self):
        """El intervalo [a, b] debe encogerse en cada iteración."""
        res = biseccion(f_cuadratica, 1.0, 2.0, tol=1e-6)
        iters = res["iterations"]
        for i in range(1, len(iters)):
            ancho_anterior = abs(iters[i - 1].b - iters[i - 1].a)
            ancho_actual = abs(iters[i].b - iters[i].a)
            assert ancho_actual <= ancho_anterior + 1e-14

    def test_error_sin_cambio_de_signo(self):
        """Debe lanzar BisectionError si no hay cambio de signo."""
        with pytest.raises(BisectionError):
            biseccion(f_cuadratica, 2.0, 3.0)

    def test_error_a_mayor_b(self):
        """Debe lanzar BisectionError si a >= b."""
        with pytest.raises(BisectionError):
            biseccion(f_cuadratica, 2.0, 1.0)

    def test_error_tolerancia_negativa(self):
        """Debe lanzar BisectionError con tolerancia negativa."""
        with pytest.raises(BisectionError):
            biseccion(f_cuadratica, 1.0, 2.0, tol=-1e-6)

    def test_errores_absolutos_positivos(self):
        """Los errores absolutos (salvo el primero) deben ser positivos."""
        res = biseccion(f_cuadratica, 1.0, 2.0, tol=1e-8)
        iters = res["iterations"]
        for rec in iters[1:]:  # Primera iteración tiene inf
            assert rec.abs_error >= 0

    def test_raiz_en_pi(self):
        """sin(x) tiene raíz en π dentro de [2, 4]."""
        res = biseccion(f_sin, 2.0, 4.0, tol=1e-9)
        assert abs(res["root"] - math.pi) < 1e-7

    def test_estructura_resultado(self):
        """El resultado debe contener todas las claves requeridas."""
        res = biseccion(f_cuadratica, 1.0, 2.0)
        claves = {"root", "iterations", "converged", "n_iter", "time", "message"}
        assert claves.issubset(res.keys())

    def test_tiempo_positivo(self):
        """El tiempo de ejecución debe ser no negativo."""
        res = biseccion(f_cuadratica, 1.0, 2.0)
        assert res["time"] >= 0


# ═══════════════════════════════════════════════════════════════════════════════
# Tests — Falsa Posición
# ═══════════════════════════════════════════════════════════════════════════════

class TestFalsaPosicion:
    """Tests del método de falsa posición (Regula Falsi)."""

    def test_raiz_cuadrada_de_2(self):
        """Raíz de x²-2 en [1, 2] debe aproximarse a √2."""
        res = falsa_posicion(f_cuadratica, 1.0, 2.0, tol=1e-10, max_iter=200)
        assert abs(res["root"] - math.sqrt(2)) < 1e-8

    def test_funcion_ejercicio_2_guia(self):
        """Ejercicio 2: raíz de E(x) = x³-6x²+11x-6.5 en [2, 4]."""
        res = falsa_posicion(example_polynomial, 2.0, 4.0, tol=1e-7, max_iter=200)
        assert abs(example_polynomial(res["root"])) < 1e-5

    def test_comparacion_con_biseccion(self):
        """Falsa Posición y Bisección deben encontrar la misma raíz."""
        tol = 1e-8
        res_fp = falsa_posicion(f_cuadratica, 1.0, 2.0, tol=tol, max_iter=200)
        res_bi = biseccion(f_cuadratica, 1.0, 2.0, tol=tol, max_iter=200)
        assert abs(res_fp["root"] - res_bi["root"]) < 1e-6

    def test_error_sin_cambio_de_signo(self):
        """Debe lanzar FalsaPosicionError si no hay cambio de signo."""
        with pytest.raises(FalsaPosicionError):
            falsa_posicion(f_cuadratica, 2.0, 3.0)

    def test_error_a_mayor_b(self):
        """Debe lanzar FalsaPosicionError si a >= b."""
        with pytest.raises(FalsaPosicionError):
            falsa_posicion(f_cuadratica, 2.0, 1.0)

    def test_formula_correcta(self):
        """La fórmula de regula falsi debe usarse (no el punto medio)."""
        a, b = 1.0, 2.0
        fa, fb = f_cuadratica(a), f_cuadratica(b)
        c_esperado = b - fb * (b - a) / (fb - fa)
        res = falsa_posicion(f_cuadratica, a, b, tol=1e-10, max_iter=1)
        primera_iter = res["iterations"][0]
        assert abs(primera_iter.c - c_esperado) < 1e-12

    def test_estructura_resultado(self):
        """El resultado debe contener todas las claves requeridas."""
        res = falsa_posicion(f_cuadratica, 1.0, 2.0)
        claves = {"root", "iterations", "converged", "n_iter", "time", "message"}
        assert claves.issubset(res.keys())

    def test_raiz_cubica(self):
        """Raíz de x³-x-2 en [1, 2]."""
        res = falsa_posicion(f_cubica, 1.0, 2.0, tol=1e-9, max_iter=300)
        assert abs(res["root"] - 1.5213797068045676) < 1e-6


# ═══════════════════════════════════════════════════════════════════════════════
# Tests — Punto Fijo
# ═══════════════════════════════════════════════════════════════════════════════

class TestPuntoFijo:
    """Tests del método de punto fijo."""

    def test_convergencia_g_crecimiento_x0_1(self):
        """g(x) = 0.5cos(x)+1.5 debe converger desde x0=1.0."""
        raiz, historial, convergido, mensaje, elapsed = punto_fijo(
            g_crecimiento, 1.0, tol=1e-8, max_iter=100
        )
        assert convergido is True
        assert abs(g_crecimiento(raiz) - raiz) < 1e-7

    def test_convergencia_multiples_x0(self):
        """La función debe converger desde los 4 valores iniciales de la guía."""
        for x0 in [0.5, 1.0, 1.5, 2.0]:
            raiz, _, convergido, _, _ = punto_fijo(
                g_crecimiento, x0, tol=1e-8, max_iter=100
            )
            assert convergido, f"No convergió desde x0={x0}"
            assert abs(g_crecimiento(raiz) - raiz) < 1e-7

    def test_condicion_convergencia_g_crecimiento(self):
        """|g'(x)| = 0.5|sin(x)| ≤ 0.5 < 1 debe cumplirse en todo punto."""
        for x in [0.5, 1.0, 1.5, 2.0]:
            cumple, gp = verificar_condicion_convergencia(g_crecimiento, x)
            assert cumple, f"Condición no se cumple en x={x}, |g'|={gp}"
            assert gp < 1.0

    def test_derivada_numerica(self):
        """Derivada numérica de g(x)=0.5cos(x) debe ser aprox -0.5sin(x)."""
        x = 1.0
        gp_num = derivada_numerica(g_crecimiento, x)
        gp_analitica = -0.5 * math.sin(x)
        assert abs(gp_num - gp_analitica) < 1e-6

    def test_historial_columnas(self):
        """Cada registro del historial debe tener las columnas requeridas por la guía."""
        _, historial, _, _, _ = punto_fijo(g_crecimiento, 1.0, tol=1e-6)
        for rec in historial:
            assert "iter" in rec
            assert "x_n" in rec
            assert "g_xn" in rec
            assert "error_abs" in rec
            assert "error_rel" in rec

    def test_error_decrece(self):
        """El error absoluto debe ser decreciente en general (convergencia)."""
        _, historial, convergido, _, _ = punto_fijo(
            g_crecimiento, 1.0, tol=1e-10, max_iter=50
        )
        assert convergido
        errores = [rec["error_abs"] for rec in historial]
        # Al menos el último error debe ser menor que el segundo
        assert errores[-1] < errores[1]

    def test_error_x0_invalido(self):
        """x0 = inf debe lanzar PuntoFijoError."""
        with pytest.raises(PuntoFijoError):
            punto_fijo(g_crecimiento, float("inf"))

    def test_error_tolerancia_negativa(self):
        """tol negativa debe lanzar PuntoFijoError."""
        with pytest.raises(PuntoFijoError):
            punto_fijo(g_crecimiento, 1.0, tol=-1e-8)

    def test_retorno_tuple(self):
        """El retorno debe ser una tupla de 5 elementos."""
        resultado = punto_fijo(g_crecimiento, 1.0)
        assert isinstance(resultado, tuple)
        assert len(resultado) == 5

    def test_punto_fijo_simple(self):
        """g(x) = cos(x) tiene punto fijo en x ≈ 0.739085."""
        raiz, _, convergido, _, _ = punto_fijo(math.cos, 0.5, tol=1e-9, max_iter=200)
        assert convergido
        assert abs(raiz - 0.7390851332151607) < 1e-7


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
