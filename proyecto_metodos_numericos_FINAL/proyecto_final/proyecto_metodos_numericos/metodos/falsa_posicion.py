"""Método de Falsa Posición (Regula Falsi) para resolución de ecuaciones no lineales.

Mejora del método de bisección: en lugar del punto medio, usa la intersección
de la secante que une (a, f(a)) y (b, f(b)) con el eje x.

Fórmula: c = b - f(b)*(b - a) / (f(b) - f(a))

Ejercicio 2 de la guía: Balanceo de Carga en sistema distribuido.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional

from proyecto_metodos_numericos.metodos.biseccion import (
    BisectionError,
    IterationRecord,
    _build_result,
    biseccion,
)


class FalsaPosicionError(Exception):
    """Excepción para errores en el método de Falsa Posición."""
    pass


def falsa_posicion(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-7,
    max_iter: int = 200,
) -> Dict[str, Any]:
    """Encuentra una raíz de f en [a, b] usando el método de Falsa Posición.

    Algoritmo:
        1. Calcular c = b - f(b)*(b-a)/(f(b)-f(a))  (intersección de la secante con y=0)
        2. Si f(c) == 0, c es raíz exacta.
        3. Si f(a)*f(c) < 0, raíz en [a, c]; hacer b = c.
        4. En caso contrario, raíz en [c, b]; hacer a = c.
        5. Repetir hasta convergencia.

    Args:
        f: Función continua f(x).
        a: Extremo izquierdo del intervalo.
        b: Extremo derecho del intervalo.
        tol: Tolerancia para el criterio de parada.
        max_iter: Número máximo de iteraciones.

    Returns:
        Diccionario con las mismas claves que ``biseccion``:
            - 'root', 'iterations', 'converged', 'n_iter', 'time', 'message'.

    Raises:
        FalsaPosicionError: Si los parámetros son inválidos o hay división por cero.
    """
    # ── Validaciones ───────────────────────────────────────────────────
    if not callable(f):
        raise FalsaPosicionError("El argumento 'f' debe ser callable.")
    if not (math.isfinite(a) and math.isfinite(b)):
        raise FalsaPosicionError("Los extremos 'a' y 'b' deben ser números finitos.")
    if a >= b:
        raise FalsaPosicionError(f"Se requiere a < b. Recibido: a={a}, b={b}.")
    if tol <= 0:
        raise FalsaPosicionError(f"La tolerancia debe ser positiva. Recibido: {tol}.")
    if max_iter < 1:
        raise FalsaPosicionError(
            f"El número máximo de iteraciones debe ser al menos 1. Recibido: {max_iter}."
        )

    t_inicio = time.perf_counter()

    fa = float(f(a))
    fb = float(f(b))

    # ── Casos especiales: raíz exacta en los extremos ──────────────────
    if abs(fa) < 1e-15:
        return _build_result(a, [], True, 0, time.perf_counter() - t_inicio,
                             "f(a) = 0. Raíz exacta en el extremo izquierdo.")
    if abs(fb) < 1e-15:
        return _build_result(b, [], True, 0, time.perf_counter() - t_inicio,
                             "f(b) = 0. Raíz exacta en el extremo derecho.")

    if fa * fb > 0:
        raise FalsaPosicionError(
            f"No hay cambio de signo en [{a}, {b}]: f(a)={fa:.6g}, f(b)={fb:.6g}."
        )

    iteraciones: List[IterationRecord] = []
    c_prev: Optional[float] = None
    c: float = a
    converged = False
    message = f"No convergió en {max_iter} iteraciones."

    for n in range(1, max_iter + 1):
        denom = fb - fa
        if denom == 0.0:
            raise FalsaPosicionError(
                f"División por cero en iteración {n}: f(b)-f(a) = 0."
            )

        # Fórmula de Regula Falsi
        c = b - fb * (b - a) / denom
        fc = float(f(c))

        # Errores
        if c_prev is None:
            abs_err = float("inf")
            rel_err = float("inf")
        else:
            abs_err = abs(c - c_prev)
            rel_err = abs_err / abs(c) if c != 0.0 else float("inf")

        iteraciones.append(
            IterationRecord(n=n, a=a, b=b, c=c, fc=fc,
                            abs_error=abs_err, rel_error=rel_err)
        )

        # ── Criterios de parada ────────────────────────────────────────
        if abs(fc) < 1e-15:
            converged = True
            message = "Convergencia: f(c) = 0 (raíz exacta)."
            break
        if c_prev is not None and abs_err < tol:
            converged = True
            message = "Convergencia por error absoluto < tolerancia."
            break

        # ── Selección del subintervalo ─────────────────────────────────
        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

        c_prev = c

    tiempo_total = time.perf_counter() - t_inicio
    return _build_result(c, iteraciones, converged, len(iteraciones),
                         tiempo_total, message)


def comparar_con_biseccion(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-7,
    max_iter: int = 200,
) -> Dict[str, Any]:
    """Ejecuta ambos métodos y retorna resultados comparativos.

    Args:
        f: Función a resolver.
        a: Extremo izquierdo.
        b: Extremo derecho.
        tol: Tolerancia.
        max_iter: Máximo de iteraciones.

    Returns:
        Diccionario con claves 'falsa_posicion' y 'biseccion', cada uno
        conteniendo el resultado estándar de cada método.
    """
    resultado_fp = falsa_posicion(f, a, b, tol=tol, max_iter=max_iter)
    resultado_bi = biseccion(f, a, b, tol=tol, max_iter=max_iter)
    return {
        "falsa_posicion": resultado_fp,
        "biseccion": resultado_bi,
    }
