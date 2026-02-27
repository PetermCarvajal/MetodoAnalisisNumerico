"""Módulos de métodos numéricos."""
from .biseccion import biseccion, BisectionError, IterationRecord
from .falsa_posicion import falsa_posicion, FalsaPosicionError
from .punto_fijo import punto_fijo, PuntoFijoError, verificar_condicion_convergencia
