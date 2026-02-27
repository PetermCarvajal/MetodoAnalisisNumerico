"""Interfaz gráfica principal para los tres métodos numéricos.

Implementa los requisitos completos de la guía académica:
    - Ejercicio 1: Bisección — Optimización de Hash Table
    - Ejercicio 2: Falsa Posición — Balanceo de Carga (con comparación vs bisección)
    - Ejercicio 3: Punto Fijo — Crecimiento de Base de Datos (con cobweb plot)

Panel de entrada, tabla de resultados (Treeview), dos gráficas embebidas
y panel de resultados finales con raíz, iteraciones, error, tiempo y estado.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox

from proyecto_metodos_numericos.metodos.biseccion import biseccion, BisectionError
from proyecto_metodos_numericos.metodos.falsa_posicion import falsa_posicion, FalsaPosicionError
from proyecto_metodos_numericos.metodos.punto_fijo import (
    punto_fijo,
    PuntoFijoError,
    verificar_condicion_convergencia,
)
from proyecto_metodos_numericos.funciones.definiciones import (
    functions_dict,
    g_crecimiento,
)
from proyecto_metodos_numericos.utils.validaciones import validar_intervalo_signo


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers de formato
# ═══════════════════════════════════════════════════════════════════════════════

def format_value(x: float) -> str:
    """Formatea un float con ≥8 decimales; notación científica para valores pequeños.

    Args:
        x: Valor a formatear.

    Returns:
        Cadena formateada.
    """
    try:
        if x == float("inf") or x == float("-inf"):
            return str(x)
        if abs(x) < 1e-4 and x != 0.0:
            return f"{x:.8e}"
        return f"{x:.8f}"
    except Exception:
        return str(x)


# ═══════════════════════════════════════════════════════════════════════════════
# Columnas de la tabla según método
# ═══════════════════════════════════════════════════════════════════════════════

_COLS_BISECCION: Tuple = (
    ("n", "n", 50),
    ("a", "a", 130),
    ("b", "b", 130),
    ("c", "c", 130),
    ("fc", "f(c)", 130),
    ("abs_err", "Error Absoluto", 140),
    ("rel_err", "Error Relativo", 140),
)

_COLS_PUNTO_FIJO: Tuple = (
    ("n", "n", 50),
    ("x_n", "x_n", 130),
    ("g_xn", "g(x_n)", 130),
    ("error_abs", "|x_n − g(x_n)|", 160),
    ("error_rel", "Error Relativo", 140),
)


# ═══════════════════════════════════════════════════════════════════════════════
# Ventana principal
# ═══════════════════════════════════════════════════════════════════════════════

class GuiPrincipal(tk.Tk):
    """Ventana principal de la aplicación de Métodos Numéricos.

    Soporta Bisección, Falsa Posición y Punto Fijo con:
        - Panel de parámetros adaptativo según el método.
        - Tabla de iteraciones (Treeview) con scrollbar.
        - Dos gráficas matplotlib embebidas.
        - Panel de resultados finales.
        - Comparación Falsa Posición vs Bisección.
        - Comparación de convergencia multi-x0 en Punto Fijo.
        - Cobweb plot para Punto Fijo.
    """

    _X0_COMPARACION: List[float] = [0.5, 1.0, 1.5, 2.0]
    _COLORES_COMPARACION: List[str] = ["#e74c3c", "#2980b9", "#27ae60", "#f39c12"]

    def __init__(self) -> None:
        super().__init__()
        self.title("Métodos Numéricos — Ecuaciones No Lineales")
        self.geometry("1350x820")
        self.resizable(True, True)
        self._resultado_biseccion_comparacion: Optional[Dict[str, Any]] = None
        self._crear_widgets()

    # ──────────────────────────────────────────────────────────────────
    # Construcción de widgets
    # ──────────────────────────────────────────────────────────────────

    def _crear_widgets(self) -> None:
        """Construye todos los widgets de la interfaz."""

        # ── Panel izquierdo — parámetros ──────────────────────────────
        frm_izq = ttk.Frame(self, padding=8)
        frm_izq.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(frm_izq, text="Método:", font=("Arial", 10, "bold")).pack(anchor=tk.W)
        self.cb_metodo = ttk.Combobox(
            frm_izq,
            values=["Bisección", "Falsa Posición", "Punto Fijo"],
            state="readonly",
            width=28,
        )
        self.cb_metodo.current(0)
        self.cb_metodo.pack(fill=tk.X, pady=4)
        self.cb_metodo.bind("<<ComboboxSelected>>", self._actualizar_campos)

        ttk.Label(frm_izq, text="Función:", font=("Arial", 10, "bold")).pack(
            anchor=tk.W, pady=(8, 0)
        )
        self.cb_funcion = ttk.Combobox(
            frm_izq,
            values=list(functions_dict().keys()),
            state="readonly",
            width=28,
        )
        self.cb_funcion.current(0)
        self.cb_funcion.pack(fill=tk.X, pady=4)

        # ── Campos Bisección / Falsa Posición ──────────────────────────
        self.lbl_a = ttk.Label(frm_izq, text="a (extremo izquierdo):")
        self.lbl_a.pack(anchor=tk.W, pady=(8, 0))
        self.ent_a = ttk.Entry(frm_izq, width=30)
        self.ent_a.insert(0, "0.5")
        self.ent_a.pack(fill=tk.X, pady=2)

        self.lbl_b = ttk.Label(frm_izq, text="b (extremo derecho):")
        self.lbl_b.pack(anchor=tk.W, pady=(4, 0))
        self.ent_b = ttk.Entry(frm_izq, width=30)
        self.ent_b.insert(0, "2.5")
        self.ent_b.pack(fill=tk.X, pady=2)

        # ── Campos Punto Fijo ──────────────────────────────────────────
        self.lbl_x0 = ttk.Label(frm_izq, text="x₀ (valor inicial):")
        self.ent_x0 = ttk.Entry(frm_izq, width=30)
        self.ent_x0.insert(0, "1.0")

        self.lbl_cmp_x0 = ttk.Label(frm_izq, text="Comparar convergencia multi-x₀:")
        self.var_cmp_x0 = tk.BooleanVar(value=True)
        self.chk_cmp_x0 = ttk.Checkbutton(
            frm_izq,
            text="x₀ ∈ {0.5, 1.0, 1.5, 2.0}",
            variable=self.var_cmp_x0,
        )

        # ── Parámetros comunes ─────────────────────────────────────────
        ttk.Label(frm_izq, text="Tolerancia:", font=("Arial", 10, "bold")).pack(
            anchor=tk.W, pady=(10, 0)
        )
        self.ent_tol = ttk.Entry(frm_izq, width=30)
        self.ent_tol.insert(0, "1e-6")
        self.ent_tol.pack(fill=tk.X, pady=2)

        ttk.Label(frm_izq, text="Máx. Iteraciones:", font=("Arial", 10, "bold")).pack(
            anchor=tk.W, pady=(4, 0)
        )
        self.ent_max = ttk.Entry(frm_izq, width=30)
        self.ent_max.insert(0, "100")
        self.ent_max.pack(fill=tk.X, pady=2)

        # ── Comparar Falsa Posición con Bisección ──────────────────────
        self.var_comparar = tk.BooleanVar(value=False)
        self.chk_comparar = ttk.Checkbutton(
            frm_izq,
            text="Comparar con Bisección",
            variable=self.var_comparar,
        )
        self.chk_comparar.pack(fill=tk.X, pady=(8, 0))

        # ── Botones Calcular / Limpiar ─────────────────────────────────
        frm_botones = ttk.Frame(frm_izq)
        frm_botones.pack(fill=tk.X, pady=(12, 0))
        self.btn_calcular = ttk.Button(
            frm_botones, text="▶ Calcular", command=self._on_calcular
        )
        self.btn_calcular.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        self.btn_limpiar = ttk.Button(
            frm_botones, text="✕ Limpiar", command=self._on_limpiar
        )
        self.btn_limpiar.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        # ── Separador ─────────────────────────────────────────────────
        ttk.Separator(frm_izq, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)

        # ── Panel resultados finales ───────────────────────────────────
        frm_resultados = ttk.LabelFrame(frm_izq, text="Resultados Finales", padding=6)
        frm_resultados.pack(fill=tk.X)
        self.lbl_raiz = ttk.Label(frm_resultados, text="Raíz:  —", wraplength=200)
        self.lbl_raiz.pack(anchor=tk.W)
        self.lbl_iters = ttk.Label(frm_resultados, text="Iteraciones:  —")
        self.lbl_iters.pack(anchor=tk.W)
        self.lbl_error = ttk.Label(frm_resultados, text="Error final:  —")
        self.lbl_error.pack(anchor=tk.W)
        self.lbl_tiempo = ttk.Label(frm_resultados, text="Tiempo:  —")
        self.lbl_tiempo.pack(anchor=tk.W)
        self.lbl_estado = ttk.Label(
            frm_resultados, text="Estado:  —", wraplength=200, foreground="#555"
        )
        self.lbl_estado.pack(anchor=tk.W)

        # ── Panel derecho — tabla + gráficas ──────────────────────────
        frm_der = ttk.Frame(self, padding=4)
        frm_der.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Tabla principal
        frm_tabla = ttk.LabelFrame(frm_der, text="Tabla de Iteraciones", padding=4)
        frm_tabla.pack(fill=tk.X, pady=(0, 6))

        self.scrollbar_tabla = ttk.Scrollbar(frm_tabla, orient=tk.VERTICAL)
        self.tree = ttk.Treeview(
            frm_tabla,
            columns=[c[0] for c in _COLS_BISECCION],
            show="headings",
            height=9,
            yscrollcommand=self.scrollbar_tabla.set,
        )
        self.scrollbar_tabla.config(command=self.tree.yview)
        self._configurar_columnas_tree(_COLS_BISECCION)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.scrollbar_tabla.pack(side=tk.RIGHT, fill=tk.Y)

        # Tabla comparativa (visible solo cuando se compara Falsa Posición)
        self.frm_tabla_cmp = ttk.LabelFrame(frm_der, text="Tabla Comparativa — Bisección", padding=4)
        self.scrollbar_cmp = ttk.Scrollbar(self.frm_tabla_cmp, orient=tk.VERTICAL)
        self.tree_cmp = ttk.Treeview(
            self.frm_tabla_cmp,
            columns=[c[0] for c in _COLS_BISECCION],
            show="headings",
            height=6,
            yscrollcommand=self.scrollbar_cmp.set,
        )
        self.scrollbar_cmp.config(command=self.tree_cmp.yview)
        self._configurar_columnas_tree(_COLS_BISECCION, tree=self.tree_cmp)
        self.tree_cmp.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.scrollbar_cmp.pack(side=tk.RIGHT, fill=tk.Y)
        # (la tabla comparativa se muestra/oculta dinámicamente)

        # Gráficas
        self._fig = Figure(figsize=(9, 4.2), tight_layout=True)
        self.ax_func = self._fig.add_subplot(121)
        self.ax_err = self._fig.add_subplot(122)
        self.canvas = FigureCanvasTkAgg(self._fig, master=frm_der)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ──────────────────────────────────────────────────────────────────
    # Helpers de UI
    # ──────────────────────────────────────────────────────────────────

    def _configurar_columnas_tree(
        self,
        cols: Tuple,
        tree: Optional[ttk.Treeview] = None,
    ) -> None:
        """Configura las columnas de un Treeview.

        Args:
            cols: Tupla de (id, texto, ancho) para cada columna.
            tree: Treeview a configurar (por defecto self.tree).
        """
        t = tree if tree is not None else self.tree
        col_ids = [c[0] for c in cols]
        t.config(columns=col_ids)
        for cid, text, width in cols:
            t.heading(cid, text=text)
            t.column(cid, anchor=tk.E, width=width, minwidth=50)

    def _actualizar_campos(self, event: Optional[Any] = None) -> None:
        """Muestra/oculta campos según el método seleccionado."""
        metodo = self.cb_metodo.get()

        if metodo == "Punto Fijo":
            # Ocultar campos de intervalo y comparación de FP
            self.lbl_a.pack_forget()
            self.ent_a.pack_forget()
            self.lbl_b.pack_forget()
            self.ent_b.pack_forget()
            self.chk_comparar.pack_forget()
            # Mostrar campos de Punto Fijo
            self.lbl_x0.pack(anchor=tk.W, pady=(8, 0))
            self.ent_x0.pack(fill=tk.X, pady=2)
            self.lbl_cmp_x0.pack(anchor=tk.W, pady=(6, 0))
            self.chk_cmp_x0.pack(fill=tk.X)
            # Ajustar tolerancia sugerida
            self.ent_tol.delete(0, tk.END)
            self.ent_tol.insert(0, "1e-8")
            # Reconfigurar tabla
            self._limpiar_tree()
            self._configurar_columnas_tree(_COLS_PUNTO_FIJO)
            # Ocultar tabla comparativa
            self.frm_tabla_cmp.pack_forget()

        else:
            # Ocultar campos de Punto Fijo
            self.lbl_x0.pack_forget()
            self.ent_x0.pack_forget()
            self.lbl_cmp_x0.pack_forget()
            self.chk_cmp_x0.pack_forget()
            # Mostrar campos de intervalo
            self.lbl_a.pack(anchor=tk.W, pady=(8, 0))
            self.ent_a.pack(fill=tk.X, pady=2)
            self.lbl_b.pack(anchor=tk.W, pady=(4, 0))
            self.ent_b.pack(fill=tk.X, pady=2)
            self.chk_comparar.pack(fill=tk.X, pady=(8, 0))
            # Ajustar tolerancias sugeridas
            tol_default = "1e-6" if metodo == "Bisección" else "1e-7"
            self.ent_tol.delete(0, tk.END)
            self.ent_tol.insert(0, tol_default)
            # Reconfigurar tabla
            self._limpiar_tree()
            self._configurar_columnas_tree(_COLS_BISECCION)

    def _limpiar_tree(self) -> None:
        """Elimina todas las filas del Treeview principal."""
        for item in self.tree.get_children():
            self.tree.delete(item)

    def _limpiar_tree_cmp(self) -> None:
        """Elimina todas las filas del Treeview comparativo."""
        for item in self.tree_cmp.get_children():
            self.tree_cmp.delete(item)

    def _on_limpiar(self) -> None:
        """Limpia tabla, gráficas y panel de resultados."""
        self._limpiar_tree()
        self._limpiar_tree_cmp()
        self.frm_tabla_cmp.pack_forget()
        self.ax_func.cla()
        self.ax_err.cla()
        self.canvas.draw()
        self.lbl_raiz.config(text="Raíz:  —")
        self.lbl_iters.config(text="Iteraciones:  —")
        self.lbl_error.config(text="Error final:  —")
        self.lbl_tiempo.config(text="Tiempo:  —")
        self.lbl_estado.config(text="Estado:  —")

    def _actualizar_panel_resultados(
        self,
        raiz: float,
        n_iter: int,
        error_final: float,
        tiempo: float,
        mensaje: str,
        convergido: bool,
    ) -> None:
        """Actualiza las etiquetas del panel de resultados finales.

        Args:
            raiz: Raíz encontrada.
            n_iter: Número de iteraciones.
            error_final: Error en la última iteración.
            tiempo: Tiempo de ejecución en segundos.
            mensaje: Mensaje de estado.
            convergido: Indica si el método convergió.
        """
        self.lbl_raiz.config(text=f"Raíz:  {format_value(raiz)}")
        self.lbl_iters.config(text=f"Iteraciones:  {n_iter}")
        self.lbl_error.config(text=f"Error final:  {format_value(error_final)}")
        self.lbl_tiempo.config(text=f"Tiempo:  {tiempo:.8f} s")
        color = "#1a7a1a" if convergido else "#cc2200"
        self.lbl_estado.config(text=f"Estado:  {mensaje}", foreground=color)

    # ──────────────────────────────────────────────────────────────────
    # Lógica de cálculo
    # ──────────────────────────────────────────────────────────────────

    def _on_calcular(self) -> None:
        """Lanza el cálculo en un hilo separado para no bloquear la UI."""
        self.btn_calcular.config(state=tk.DISABLED, text="Calculando…")
        threading.Thread(target=self._hilo_calculo, daemon=True).start()

    def _hilo_calculo(self) -> None:
        """Hilo de cálculo principal. Despacha al método correspondiente."""
        try:
            func_map = functions_dict()
            nombre_func = self.cb_funcion.get()
            f = func_map[nombre_func]
            metodo = self.cb_metodo.get()

            tol = float(self.ent_tol.get())
            max_iter = int(self.ent_max.get())

            if metodo == "Bisección":
                a = float(self.ent_a.get())
                b = float(self.ent_b.get())
                validar_intervalo_signo(f, a, b)
                resultado = biseccion(f, a, b, tol=tol, max_iter=max_iter)
                self.after(0, self._mostrar_biseccion, resultado, f, a, b)

            elif metodo == "Falsa Posición":
                a = float(self.ent_a.get())
                b = float(self.ent_b.get())
                validar_intervalo_signo(f, a, b)
                resultado_fp = falsa_posicion(f, a, b, tol=tol, max_iter=max_iter)
                resultado_bi = None
                if self.var_comparar.get():
                    resultado_bi = biseccion(f, a, b, tol=tol, max_iter=max_iter)
                self.after(
                    0, self._mostrar_falsa_posicion, resultado_fp, resultado_bi, f, a, b
                )

            elif metodo == "Punto Fijo":
                x0 = float(self.ent_x0.get())
                self.after(0, self._mostrar_punto_fijo, x0, tol, max_iter)

        except (ValueError, BisectionError, FalsaPosicionError, PuntoFijoError) as exc:
            self.after(0, messagebox.showerror, "Error de validación", str(exc))
        except Exception as exc:
            self.after(
                0,
                messagebox.showerror,
                "Error inesperado",
                f"{type(exc).__name__}: {exc}",
            )
        finally:
            self.after(0, self._restaurar_boton_calcular)

    def _restaurar_boton_calcular(self) -> None:
        """Rehabilita el botón Calcular."""
        self.btn_calcular.config(state=tk.NORMAL, text="▶ Calcular")

    # ──────────────────────────────────────────────────────────────────
    # Visualización — Bisección
    # ──────────────────────────────────────────────────────────────────

    def _mostrar_biseccion(
        self,
        resultado: Dict[str, Any],
        f: Callable[[float], float],
        a: float,
        b: float,
    ) -> None:
        """Actualiza tabla y gráficas para el método de Bisección.

        Args:
            resultado: Diccionario de resultado de biseccion().
            f: Función resuelta.
            a: Extremo izquierdo original.
            b: Extremo derecho original.
        """
        self._limpiar_tree()
        self._configurar_columnas_tree(_COLS_BISECCION)
        self.frm_tabla_cmp.pack_forget()

        iters = resultado["iterations"]
        for rec in iters:
            self.tree.insert(
                "",
                "end",
                values=(
                    rec.n,
                    format_value(rec.a),
                    format_value(rec.b),
                    format_value(rec.c),
                    format_value(rec.fc),
                    format_value(rec.abs_error),
                    format_value(rec.rel_error),
                ),
            )

        self._graficar_funcion_iteraciones(
            f, a, b, iters,
            titulo=f"Bisección — f(x) e iteraciones\nRaíz ≈ {resultado['root']:.8f}",
            label_metodo="Bisección",
            color_iter="#e74c3c",
        )
        self._graficar_error_convergencia(
            iters,
            titulo="Convergencia del Error\n(Bisección)",
            colores=["#e74c3c"],
            labels=["Bisección"],
        )
        self.canvas.draw()

        error_final = iters[-1].abs_error if iters else 0.0
        self._actualizar_panel_resultados(
            resultado["root"], resultado["n_iter"], error_final,
            resultado["time"], resultado["message"], resultado["converged"],
        )

    # ──────────────────────────────────────────────────────────────────
    # Visualización — Falsa Posición
    # ──────────────────────────────────────────────────────────────────

    def _mostrar_falsa_posicion(
        self,
        resultado_fp: Dict[str, Any],
        resultado_bi: Optional[Dict[str, Any]],
        f: Callable[[float], float],
        a: float,
        b: float,
    ) -> None:
        """Actualiza tabla y gráficas para Falsa Posición.

        Si resultado_bi no es None, también muestra la tabla comparativa
        y superpone la convergencia de ambos métodos.

        Args:
            resultado_fp: Resultado de falsa_posicion().
            resultado_bi: Resultado de biseccion() (puede ser None).
            f: Función resuelta.
            a: Extremo izquierdo original.
            b: Extremo derecho original.
        """
        self._limpiar_tree()
        self._configurar_columnas_tree(_COLS_BISECCION)

        iters_fp = resultado_fp["iterations"]
        for rec in iters_fp:
            self.tree.insert(
                "",
                "end",
                values=(
                    rec.n,
                    format_value(rec.a),
                    format_value(rec.b),
                    format_value(rec.c),
                    format_value(rec.fc),
                    format_value(rec.abs_error),
                    format_value(rec.rel_error),
                ),
            )

        # Tabla comparativa (Bisección)
        if resultado_bi is not None:
            self._limpiar_tree_cmp()
            iters_bi = resultado_bi["iterations"]
            for rec in iters_bi:
                self.tree_cmp.insert(
                    "",
                    "end",
                    values=(
                        rec.n,
                        format_value(rec.a),
                        format_value(rec.b),
                        format_value(rec.c),
                        format_value(rec.fc),
                        format_value(rec.abs_error),
                        format_value(rec.rel_error),
                    ),
                )
            self.frm_tabla_cmp.pack(fill=tk.X, pady=(0, 6))

        # Gráfica función
        self._graficar_funcion_iteraciones(
            f, a, b, iters_fp,
            titulo=(
                f"Falsa Posición — f(x) e iteraciones\n"
                f"Raíz ≈ {resultado_fp['root']:.8f}"
            ),
            label_metodo="Falsa Posición",
            color_iter="#2980b9",
            iters_secundarias=resultado_bi["iterations"] if resultado_bi else None,
            label_secundaria="Bisección",
            color_secundaria="#e74c3c",
        )

        # Gráfica convergencia
        series_err = [iters_fp]
        colores_err = ["#2980b9"]
        labels_err = [
            f"Falsa Posición ({resultado_fp['n_iter']} iter.)"
        ]
        if resultado_bi is not None:
            series_err.append(resultado_bi["iterations"])
            colores_err.append("#e74c3c")
            labels_err.append(f"Bisección ({resultado_bi['n_iter']} iter.)")

        self._graficar_error_convergencia(
            series_err[0],
            titulo="Convergencia del Error\n(Falsa Posición vs Bisección)",
            colores=colores_err,
            labels=labels_err,
            series_adicionales=series_err[1:] if len(series_err) > 1 else None,
        )
        self.canvas.draw()

        error_final = iters_fp[-1].abs_error if iters_fp else 0.0
        self._actualizar_panel_resultados(
            resultado_fp["root"], resultado_fp["n_iter"], error_final,
            resultado_fp["time"], resultado_fp["message"], resultado_fp["converged"],
        )

    # ──────────────────────────────────────────────────────────────────
    # Visualización — Punto Fijo
    # ──────────────────────────────────────────────────────────────────

    def _mostrar_punto_fijo(
        self,
        x0: float,
        tol: float,
        max_iter: int,
    ) -> None:
        """Ejecuta Punto Fijo y actualiza tabla, cobweb plot y gráfica de error.

        También verifica la condición de convergencia |g'(x0)| < 1 y, si no
        se cumple, emite una advertencia antes de continuar.

        Args:
            x0: Valor inicial principal.
            tol: Tolerancia de convergencia.
            max_iter: Máximo de iteraciones.
        """
        # Verificar condición de convergencia
        cumple, gp_val = verificar_condicion_convergencia(g_crecimiento, x0)
        if not cumple:
            messagebox.showwarning(
                "Advertencia de convergencia",
                f"|g'(x₀)| = {gp_val:.4f} ≥ 1 en x₀ = {x0}.\n"
                "La condición suficiente de convergencia no se cumple.\n"
                "El método podría divergir.",
            )

        raiz, historial, convergido, mensaje, elapsed = punto_fijo(
            g_crecimiento, x0, tol=tol, max_iter=max_iter
        )

        # ── Tabla ──────────────────────────────────────────────────────
        self._limpiar_tree()
        self._configurar_columnas_tree(_COLS_PUNTO_FIJO)
        self.frm_tabla_cmp.pack_forget()

        for rec in historial:
            self.tree.insert(
                "",
                "end",
                values=(
                    rec["iter"],
                    format_value(rec["x_n"]),
                    format_value(rec["g_xn"]),
                    format_value(rec["error_abs"]),
                    format_value(rec["error_rel"]),
                ),
            )

        # ── Gráfica 1: cobweb plot ─────────────────────────────────────
        self.ax_func.cla()
        x_rng = np.linspace(0.0, 3.0, 600)
        g_rng = np.array([g_crecimiento(float(xi)) for xi in x_rng])

        self.ax_func.plot(x_rng, x_rng, "k--", linewidth=1.2, label="y = x")
        self.ax_func.plot(
            x_rng, g_rng, color="#2980b9", linewidth=1.8, label="y = g(x)"
        )
        self.ax_func.axhline(0, color="gray", linewidth=0.5)

        # Cobweb: (x_n, x_n) → (x_n, g(x_n)) → (g(x_n), g(x_n))
        x_cur = x0
        cobweb_xs: List[float] = [x_cur]
        cobweb_ys: List[float] = [x_cur]
        for rec in historial:
            gx = rec["g_xn"]
            cobweb_xs += [x_cur, x_cur, gx]
            cobweb_ys += [x_cur, gx, gx]
            x_cur = gx

        self.ax_func.plot(
            cobweb_xs, cobweb_ys, color="#e74c3c", linewidth=0.9,
            alpha=0.8, label="Cobweb"
        )
        self.ax_func.scatter(
            [x0], [x0], color="#27ae60", zorder=6, s=70, label=f"x₀={x0}"
        )
        self.ax_func.scatter(
            [raiz], [raiz], color="#e74c3c", marker="*", zorder=7, s=150,
            label=f"Raíz≈{raiz:.6f}"
        )
        self.ax_func.set_xlim(0.0, 3.0)
        self.ax_func.set_ylim(0.0, 3.0)
        self.ax_func.set_title(
            f"Cobweb Plot — Punto Fijo\nRaíz ≈ {raiz:.8f}", fontsize=9
        )
        self.ax_func.set_xlabel("x")
        self.ax_func.set_ylabel("y")
        self.ax_func.legend(fontsize=7)
        self.ax_func.grid(True, alpha=0.3)

        # ── Gráfica 2: convergencia del error (multi-x0 si se activa) ──
        self.ax_err.cla()

        if self.var_cmp_x0.get():
            for idx, x0_cmp in enumerate(self._X0_COMPARACION):
                try:
                    _, hist_cmp, _, _, _ = punto_fijo(
                        g_crecimiento, x0_cmp, tol=tol, max_iter=max_iter
                    )
                    errs_cmp = [
                        r["error_abs"] for r in hist_cmp if r["error_abs"] > 0
                    ]
                    if errs_cmp:
                        self.ax_err.semilogy(
                            range(1, len(errs_cmp) + 1),
                            errs_cmp,
                            marker="o",
                            markersize=3,
                            color=self._COLORES_COMPARACION[idx],
                            linewidth=1.2,
                            label=f"x₀={x0_cmp}",
                        )
                except Exception:
                    pass
            self.ax_err.legend(fontsize=7)
        else:
            errs = [r["error_abs"] for r in historial if r["error_abs"] > 0]
            if errs:
                self.ax_err.semilogy(
                    range(1, len(errs) + 1), errs,
                    marker="o", markersize=3, color="#e74c3c", linewidth=1.2,
                    label=f"x₀={x0}",
                )
            self.ax_err.legend(fontsize=7)

        self.ax_err.set_title("Convergencia del Error\n(escala logarítmica)", fontsize=9)
        self.ax_err.set_xlabel("Iteración")
        self.ax_err.set_ylabel("Error absoluto")
        self.ax_err.grid(True, which="both", alpha=0.3)

        self._fig.tight_layout()
        self.canvas.draw()

        # ── Panel resultados ───────────────────────────────────────────
        error_final = historial[-1]["error_abs"] if historial else 0.0
        self._actualizar_panel_resultados(
            raiz, len(historial), error_final, elapsed, mensaje, convergido
        )

    # ──────────────────────────────────────────────────────────────────
    # Helpers de graficación reutilizables
    # ──────────────────────────────────────────────────────────────────

    def _graficar_funcion_iteraciones(
        self,
        f: Callable[[float], float],
        a: float,
        b: float,
        iters: List[Any],
        titulo: str,
        label_metodo: str,
        color_iter: str,
        iters_secundarias: Optional[List[Any]] = None,
        label_secundaria: Optional[str] = None,
        color_secundaria: Optional[str] = None,
    ) -> None:
        """Grafica f(x) en [a, b] con las aproximaciones marcadas.

        Args:
            f: Función a graficar.
            a: Extremo izquierdo del dominio.
            b: Extremo derecho del dominio.
            iters: Registros de iteraciones del método principal.
            titulo: Título de la gráfica.
            label_metodo: Etiqueta del método en la leyenda.
            color_iter: Color de los marcadores del método principal.
            iters_secundarias: Iteraciones del método de comparación (opcional).
            label_secundaria: Etiqueta del método secundario.
            color_secundaria: Color de los marcadores secundarios.
        """
        self.ax_func.cla()
        margen = (b - a) * 0.1
        xs = np.linspace(a - margen, b + margen, 500)
        ys = []
        for xi in xs:
            try:
                val = float(f(float(xi)))
                ys.append(val if math.isfinite(val) else float("nan"))
            except Exception:
                ys.append(float("nan"))

        self.ax_func.plot(xs, ys, color="#2c3e50", linewidth=1.8, label="f(x)")
        self.ax_func.axhline(0, color="gray", linewidth=0.8, linestyle="--")

        if iters:
            cs = [rec.c for rec in iters]
            fcs = [rec.fc for rec in iters]
            self.ax_func.scatter(
                cs, fcs, marker="x", s=50, color=color_iter,
                zorder=5, label=label_metodo, alpha=0.7
            )
            # Marcar la raíz final
            self.ax_func.scatter(
                [cs[-1]], [0.0], marker="*", s=160, color=color_iter,
                zorder=6, label=f"Raíz ({label_metodo})"
            )

        if iters_secundarias:
            cs2 = [rec.c for rec in iters_secundarias]
            fcs2 = [rec.fc for rec in iters_secundarias]
            self.ax_func.scatter(
                cs2, fcs2, marker="o", s=35, color=color_secundaria,
                zorder=4, label=label_secundaria, alpha=0.6
            )
            self.ax_func.scatter(
                [cs2[-1]], [0.0], marker="*", s=120, color=color_secundaria,
                zorder=5, label=f"Raíz ({label_secundaria})"
            )

        self.ax_func.set_title(titulo, fontsize=9)
        self.ax_func.set_xlabel("x")
        self.ax_func.set_ylabel("f(x)")
        self.ax_func.legend(fontsize=7)
        self.ax_func.grid(True, alpha=0.3)

    def _graficar_error_convergencia(
        self,
        iters_principal: List[Any],
        titulo: str,
        colores: List[str],
        labels: List[str],
        series_adicionales: Optional[List[List[Any]]] = None,
    ) -> None:
        """Grafica el error absoluto en escala logarítmica.

        Args:
            iters_principal: Iteraciones del método principal.
            titulo: Título de la gráfica.
            colores: Lista de colores por serie.
            labels: Lista de etiquetas por serie.
            series_adicionales: Series de iteraciones adicionales (opcional).
        """
        self.ax_err.cla()

        def _plot_serie(iters: List[Any], color: str, label: str) -> None:
            errs = [
                rec.abs_error
                for rec in iters
                if rec.abs_error not in (float("inf"), float("-inf")) and rec.abs_error > 0
            ]
            if errs:
                self.ax_err.semilogy(
                    range(1, len(errs) + 1), errs,
                    marker="o", markersize=3.5, color=color,
                    linewidth=1.2, label=label,
                )

        _plot_serie(iters_principal, colores[0], labels[0])

        if series_adicionales:
            for i, serie in enumerate(series_adicionales, start=1):
                color = colores[i] if i < len(colores) else "#555"
                label = labels[i] if i < len(labels) else f"Serie {i+1}"
                _plot_serie(serie, color, label)

        self.ax_err.set_title(titulo, fontsize=9)
        self.ax_err.set_xlabel("Iteración")
        self.ax_err.set_ylabel("Error absoluto (log)")
        self.ax_err.legend(fontsize=7)
        self.ax_err.grid(True, which="both", alpha=0.3)


