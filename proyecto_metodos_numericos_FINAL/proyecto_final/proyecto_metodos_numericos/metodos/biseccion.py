"""Método de Bisección para resolución de ecuaciones no lineales.

Basado en el Teorema del Valor Intermedio: si f(a)*f(b) < 0, existe
al menos una raíz en el intervalo [a, b].

Ejercicio 1 de la guía: Optimización de Hash Table.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass
class IterationRecord:
    """Registro de una iteración del método de bisección.

    Attributes:
        n: Número de iteración.
        a: Extremo izquierdo del subintervalo.
        b: Extremo derecho del subintervalo.
        c: Punto medio (aproximación actual).
        fc: Valor de la función en c.
        abs_error: Error absoluto |c - c_prev|.
        rel_error: Error relativo |c - c_prev| / |c|.
    """

    n: int
    a: float
    b: float
    c: float
    fc: float
    abs_error: float
    rel_error: float


class BisectionError(Exception):
    """Excepción para errores en el proceso de bisección."""
    pass


def biseccion(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> Dict[str, Any]:
    """Encuentra una raíz de f en [a, b] usando el método de la bisección.

    Algoritmo:
        1. Calcular c = (a + b) / 2
        2. Si f(c) == 0, c es la raíz exacta.
        3. Si f(a)*f(c) < 0, la raíz está en [a, c]; hacer b = c.
        4. Si f(c)*f(b) < 0, la raíz está en [c, b]; hacer a = c.
        5. Repetir hasta que el error absoluto < tol o se alcance max_iter.

    Args:
        f: Función continua f(x).
        a: Extremo izquierdo del intervalo.
        b: Extremo derecho del intervalo.
        tol: Tolerancia para el criterio de parada (error absoluto).
        max_iter: Número máximo de iteraciones permitidas.

    Returns:
        Diccionario con claves:
            - 'root'      : Aproximación de la raíz (float).
            - 'iterations': Lista de IterationRecord.
            - 'converged' : bool indicando si convergió.
            - 'n_iter'    : Número de iteraciones realizadas.
            - 'time'      : Tiempo de ejecución en segundos.
            - 'message'   : Descripción del estado final.

    Raises:
        BisectionError: Si los parámetros de entrada son inválidos.
    """
    # ── Validaciones de entrada ────────────────────────────────────────
    if not callable(f):
        raise BisectionError("El argumento 'f' debe ser una función callable.")
    if not (math.isfinite(a) and math.isfinite(b)):
        raise BisectionError("Los extremos 'a' y 'b' deben ser números finitos.")
    if a >= b:
        raise BisectionError(f"Se requiere a < b. Recibido: a={a}, b={b}.")
    if tol <= 0:
        raise BisectionError(f"La tolerancia debe ser positiva. Recibido: {tol}.")
    if max_iter < 1:
        raise BisectionError(
            f"El número máximo de iteraciones debe ser al menos 1. Recibido: {max_iter}."
        )

    t_inicio = time.perf_counter()

    fa = float(f(a))
    fb = float(f(b))

    # ── Casos especiales: raíz exacta en los extremos ─────────────────
    if abs(fa) < 1e-15:
        return _build_result(a, [], True, 0, time.perf_counter() - t_inicio,
                             "f(a) = 0. Raíz exacta en el extremo izquierdo.")
    if abs(fb) < 1e-15:
        return _build_result(b, [], True, 0, time.perf_counter() - t_inicio,
                             "f(b) = 0. Raíz exacta en el extremo derecho.")

    # ── Validación de cambio de signo ──────────────────────────────────
    if fa * fb > 0:
        raise BisectionError(
            f"No hay cambio de signo en [{a}, {b}]: f(a)={fa:.6g}, f(b)={fb:.6g}."
        )

    iteraciones: List[IterationRecord] = []
    c_prev: Optional[float] = None
    c: float = a
    converged = False
    message = f"No convergió en {max_iter} iteraciones."

    for n in range(1, max_iter + 1):
        # Punto medio — fórmula numéricamente estable
        c = a + (b - a) / 2.0
        fc = float(f(c))

        # Errores absoluto y relativo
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
        # Criterio adicional: longitud del intervalo
        if (b - a) / 2.0 < tol:
            converged = True
            message = "Convergencia por longitud de intervalo < tolerancia."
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


def _build_result(
    root: float,
    iterations: List[IterationRecord],
    converged: bool,
    n_iter: int,
    elapsed: float,
    message: str,
) -> Dict[str, Any]:
    """Construye el diccionario de resultado estándar.

    Args:
        root: Raíz aproximada.
        iterations: Lista de registros de iteraciones.
        converged: Indicador de convergencia.
        n_iter: Número de iteraciones.
        elapsed: Tiempo de ejecución en segundos.
        message: Mensaje de estado.

    Returns:
        Diccionario con claves estandarizadas.
    """
    return {
        "root": root,
        "iterations": iterations,
        "converged": converged,
        "n_iter": n_iter,
        "time": elapsed,
        "message": message,
    }
