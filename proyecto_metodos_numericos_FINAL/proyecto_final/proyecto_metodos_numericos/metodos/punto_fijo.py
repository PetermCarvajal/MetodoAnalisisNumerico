"""Método de Punto Fijo para resolución de ecuaciones no lineales.

Transforma f(x) = 0 en x = g(x). Se itera x_{n+1} = g(x_n) hasta convergencia.
Condición suficiente: |g'(x)| < 1 en un entorno de la raíz.

Ejercicio 3 de la guía: Crecimiento de Base de Datos.
Ecuación: x = 0.5*cos(x) + 1.5  =>  g(x) = 0.5*cos(x) + 1.5
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Tuple


class PuntoFijoError(Exception):
    """Excepción para errores en el método de Punto Fijo."""
    pass


def derivada_numerica(
    g: Callable[[float], float],
    x: float,
    h: float = 1e-6,
) -> float:
    """Calcula la derivada numérica de g en x usando diferencias centradas.

    Fórmula: g'(x) ≈ (g(x+h) - g(x-h)) / (2h)

    Args:
        g: Función g(x).
        x: Punto de evaluación.
        h: Paso para la diferencia finita (por defecto 1e-6).

    Returns:
        Aproximación de g'(x).
    """
    return (g(x + h) - g(x - h)) / (2.0 * h)


def verificar_condicion_convergencia(
    g: Callable[[float], float],
    x0: float,
) -> Tuple[bool, float]:
    """Verifica la condición suficiente de convergencia: |g'(x0)| < 1.

    Args:
        g: Función de iteración g(x).
        x0: Punto inicial donde verificar.

    Returns:
        Tupla (cumple_condicion, valor_absoluto_derivada).
    """
    gp = abs(derivada_numerica(g, x0))
    return gp < 1.0, gp


def punto_fijo(
    g: Callable[[float], float],
    x0: float,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> Tuple[float, List[Dict[str, Any]], bool, str, float]:
    """Ejecuta la iteración de Punto Fijo: x_{n+1} = g(x_n).

    Historial de columnas por iteración:
        - iter      : número de iteración (int)
        - x_n       : valor x_n antes de aplicar g
        - g_xn      : g(x_n) = x_{n+1}
        - error_abs : |x_n - g(x_n)|
        - error_rel : |x_n - g(x_n)| / |g(x_n)|  (o error_abs si g(x_n)==0)

    Args:
        g: Función de iteración g(x). Debe cumplir x = g(x) en la raíz.
        x0: Valor inicial.
        tol: Tolerancia para el criterio de parada (error absoluto).
        max_iter: Máximo de iteraciones permitidas.

    Returns:
        Tupla (raiz, historial, convergió, mensaje, tiempo_segundos).

    Raises:
        PuntoFijoError: Si la entrada es inválida o se detecta divergencia.
    """
    # ── Validaciones ───────────────────────────────────────────────────
    if not callable(g):
        raise PuntoFijoError("El argumento 'g' debe ser callable.")
    if not math.isfinite(x0):
        raise PuntoFijoError(f"x0 debe ser un número finito. Recibido: {x0}.")
    if tol <= 0:
        raise PuntoFijoError(f"La tolerancia debe ser positiva. Recibido: {tol}.")
    if max_iter < 1:
        raise PuntoFijoError(
            f"El número máximo de iteraciones debe ser al menos 1. Recibido: {max_iter}."
        )

    # Verificar condición de convergencia (solo informativo aquí; la GUI advierte)
    cumple, gp_val = verificar_condicion_convergencia(g, x0)

    historial: List[Dict[str, Any]] = []
    t_inicio = time.perf_counter()
    x_actual = x0
    converged = False
    message = f"No convergió en {max_iter} iteraciones."

    for n in range(1, max_iter + 1):
        # Evaluar g con manejo de errores
        try:
            gx = float(g(x_actual))
        except Exception as exc:
            raise PuntoFijoError(
                f"Error al evaluar g({x_actual:.6f}) en iteración {n}: {exc}"
            ) from exc

        if not math.isfinite(gx):
            raise PuntoFijoError(
                f"Divergencia detectada en iteración {n}: g(x) = {gx}."
            )

        # Calcular errores
        error_abs = abs(x_actual - gx)
        error_rel = error_abs / abs(gx) if gx != 0.0 else error_abs

        historial.append(
            {
                "iter": n,
                "x_n": x_actual,
                "g_xn": gx,
                "error_abs": error_abs,
                "error_rel": error_rel,
            }
        )

        # ── Criterio de parada ─────────────────────────────────────────
        if error_abs < tol:
            converged = True
            message = "Convergencia exitosa."
            if not cumple:
                message += (
                    f" (Nota: |g'(x0)| = {gp_val:.4f} ≥ 1, "
                    "pero el método convergió de todas formas.)"
                )
            t_fin = time.perf_counter()
            return gx, historial, converged, message, t_fin - t_inicio

        # Detección de divergencia
        if abs(gx) > 1e10:
            raise PuntoFijoError(
                f"Divergencia detectada en iteración {n}: |x| = {abs(gx):.3e}."
            )

        x_actual = gx

    t_fin = time.perf_counter()
    ultimo_error = historial[-1]["error_abs"] if historial else float("inf")
    message = (
        f"No convergió en {max_iter} iteraciones. "
        f"Último error: {ultimo_error:.3e}."
    )
    return x_actual, historial, False, message, t_fin - t_inicio
