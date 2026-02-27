"""Definiciones de funciones para los ejercicios de la guía académica.

Cada función corresponde a un ejercicio específico de la guía:
    - Ejercicio 1 (Bisección):      T_loadfactor
    - Ejercicio 2 (Falsa Posición): example_polynomial
    - Ejercicio 3 (Punto Fijo):     g_crecimiento
"""

import math
from typing import Callable, Dict


def T_loadfactor(lmbda: float) -> float:
    """Derivada del modelo de tiempo de búsqueda: T'(λ) = 1.6λ - 3.2 + 1/(λ+1).

    Para optimizar el hash table se minimiza T(λ) = 2.5 + 0.8λ² - 3.2λ + ln(λ+1),
    lo que equivale a encontrar la raíz de su derivada T'(λ) = 0.

    Ejercicio 1 - Bisección: Optimización de Hash Table.
    Intervalo sugerido: [0.5, 2.5]. La raíz está cerca de λ ≈ 1.757.

    Args:
        lmbda: Factor de carga (load factor). Debe ser mayor a -1.

    Returns:
        Valor de T'(λ).
    """
    if lmbda <= -1:
        return float("nan")
    return 1.6 * lmbda - 3.2 + 1.0 / (lmbda + 1)


def example_polynomial(x: float) -> float:
    """Modelo de eficiencia del sistema distribuido: E(x) = x³ - 6x² + 11x - 6.5.

    Ejercicio 2 - Falsa Posición: Balanceo de Carga.

    Args:
        x: Número de workers activos.

    Returns:
        Valor de E(x).
    """
    return x**3 - 6.0 * x**2 + 11.0 * x - 6.5


def g_crecimiento(x: float) -> float:
    """Función de iteración para el modelo de crecimiento de BD: g(x) = 0.5·cos(x) + 1.5.

    Ejercicio 3 - Punto Fijo: Crecimiento de Base de Datos.
    Condición de convergencia: |g'(x)| = 0.5·|sin(x)| ≤ 0.5 < 1 → siempre converge.

    Args:
        x: Meses desde el inicio.

    Returns:
        Valor de g(x).
    """
    return 0.5 * math.cos(x) + 1.5


def functions_dict() -> Dict[str, Callable[[float], float]]:
    """Retorna el mapa {nombre_display: función} usado por la interfaz.

    Returns:
        Diccionario con las tres funciones de la guía.
    """
    return {
        "T'(λ) - Ej.1 Bisección: 1.6λ - 3.2 + 1/(λ+1) [min. Hash Table]": T_loadfactor,
        "E(x) - Ej.2 Falsa Posición: x³ - 6x² + 11x - 6.5": example_polynomial,
        "g(x) - Ej.3 Punto Fijo: 0.5·cos(x) + 1.5": g_crecimiento,
    }
