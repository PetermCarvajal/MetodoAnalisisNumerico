"""Funciones de validación reutilizables para métodos numéricos."""

import math
from typing import Callable


def validar_intervalo_signo(
    f: Callable[[float], float],
    a: float,
    b: float,
) -> None:
    """Valida que f(a) y f(b) tengan signos opuestos (cambio de signo).

    Args:
        f: Función a evaluar.
        a: Extremo izquierdo del intervalo.
        b: Extremo derecho del intervalo.

    Raises:
        ValueError: Si no hay cambio de signo o si la evaluación produce NaN.
    """
    fa = float(f(a))
    fb = float(f(b))

    if math.isnan(fa) or math.isnan(fb):
        raise ValueError(
            f"La evaluación de la función produjo NaN en los extremos: "
            f"f({a}) = {fa}, f({b}) = {fb}."
        )
    if fa * fb > 0:
        raise ValueError(
            f"No hay cambio de signo en [{a}, {b}]: "
            f"f(a) = {fa:.6g}, f(b) = {fb:.6g}. "
            "Ambos valores tienen el mismo signo."
        )


def validar_parametros_numericos(
    tol: float,
    max_iter: int,
) -> None:
    """Valida que la tolerancia y el número máximo de iteraciones sean válidos.

    Args:
        tol: Tolerancia de convergencia.
        max_iter: Número máximo de iteraciones.

    Raises:
        ValueError: Si alguno de los parámetros es inválido.
    """
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError(
            f"La tolerancia debe ser un número positivo finito. Recibido: {tol}."
        )
    if max_iter < 1:
        raise ValueError(
            f"El número máximo de iteraciones debe ser al menos 1. Recibido: {max_iter}."
        )
