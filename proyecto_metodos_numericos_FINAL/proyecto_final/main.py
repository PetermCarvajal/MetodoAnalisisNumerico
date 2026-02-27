"""Punto de entrada principal del proyecto de Métodos Numéricos.

Ejecuta la interfaz gráfica con soporte para:
    - Bisección (Ejercicio 1)
    - Falsa Posición (Ejercicio 2)
    - Punto Fijo (Ejercicio 3)

Uso:
    python main.py
"""

from proyecto_metodos_numericos.interfaz.gui_principal import GuiPrincipal


def main() -> None:
    """Inicializa y lanza la interfaz gráfica principal."""
    app = GuiPrincipal()
    app.mainloop()


if __name__ == "__main__":
    main()
