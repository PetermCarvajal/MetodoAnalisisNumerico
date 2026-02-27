# Proyecto Métodos Numéricos — Ecuaciones No Lineales

**Corporación Universitaria Empresarial Alexander von Humboldt**  
Facultad de Ingeniería · Ingeniería de Software · 2026

---

## Descripción

Implementación de tres métodos numéricos clásicos para la resolución de ecuaciones no
lineales, con interfaz gráfica en Python/Tkinter y visualización con Matplotlib.

| Ejercicio | Método | Problema |
|-----------|--------|----------|
| 1 | **Bisección** | Optimización de Hash Table: T(λ) = 2.5 + 0.8λ² - 3.2λ + ln(λ+1) |
| 2 | **Falsa Posición** | Balanceo de carga: E(x) = x³ - 6x² + 11x - 6.5 |
| 3 | **Punto Fijo** | Crecimiento de BD: x = 0.5·cos(x) + 1.5 |

---

## Estructura del Proyecto

```
proyecto_metodos_numericos/
├── metodos/
│   ├── __init__.py
│   ├── biseccion.py          # Método de Bisección (Ej. 1)
│   ├── falsa_posicion.py     # Método de Falsa Posición (Ej. 2)
│   └── punto_fijo.py         # Método de Punto Fijo (Ej. 3)
├── interfaz/
│   ├── __init__.py
│   └── gui_principal.py      # Interfaz gráfica Tkinter
├── funciones/
│   ├── __init__.py
│   └── definiciones.py       # Funciones de los ejercicios
├── utils/
│   ├── __init__.py
│   └── validaciones.py       # Validaciones reutilizables
└── tests/
    └── test_metodos.py       # Suite de tests (pytest)
main.py                       # Punto de entrada
requirements.txt
README.md
```

---

## Instalación

### Requisitos
- Python 3.9 o superior
- pip

### Dependencias

```bash
pip install -r requirements.txt
```

Las dependencias son:
- `numpy` ≥ 1.24  
- `matplotlib` ≥ 3.7  
- `tkinter` (incluido en la instalación estándar de Python)

> **Nota Linux:** Si tkinter no está disponible, instalar con:  
> `sudo apt-get install python3-tk`

---

## Ejecución

```bash
# Desde la raíz del proyecto:
python main.py
```

---

## Uso de la Interfaz

1. **Seleccionar el método** en el combobox superior izquierdo.
2. **Seleccionar la función** a resolver.
3. **Ingresar parámetros:**
   - Bisección / Falsa Posición: extremos `a` y `b`, tolerancia, máx. iteraciones.
   - Punto Fijo: valor inicial `x₀`, tolerancia, máx. iteraciones.
4. *(Opcional)* Activar **"Comparar con Bisección"** en Falsa Posición para ver ambos métodos.
5. *(Opcional)* Activar **comparación multi-x₀** en Punto Fijo para ver convergencia desde 4 puntos iniciales.
6. Presionar **▶ Calcular**.

La interfaz muestra:
- **Tabla de iteraciones** con n, a/b/c o x_n, f(c)/g(x_n), error absoluto y relativo.
- **Gráfica izquierda:** función con aproximaciones marcadas (o cobweb plot para Punto Fijo).
- **Gráfica derecha:** error absoluto en escala logarítmica.
- **Panel inferior izquierdo:** raíz, iteraciones, error final, tiempo y estado.

---

## Ejecución de Tests

```bash
# Instalar pytest si no está disponible:
pip install pytest

# Ejecutar todos los tests:
pytest proyecto_metodos_numericos/tests/test_metodos.py -v

# Con reporte de cobertura:
pip install pytest-cov
pytest proyecto_metodos_numericos/tests/test_metodos.py --cov=proyecto_metodos_numericos -v
```

---

## Detalles Técnicos de los Métodos

### Bisección
- Fórmula: `c = a + (b - a) / 2` (numéricamente estable)
- Criterios de parada: error absoluto, longitud de intervalo o f(c) ≈ 0
- Convergencia: lineal, garantizada

### Falsa Posición (Regula Falsi)
- Fórmula: `c = b - f(b)*(b-a)/(f(b)-f(a))`
- Misma garantía de convergencia que bisección
- Generalmente más rápida que bisección

### Punto Fijo
- Fórmula: `x_{n+1} = g(x_n)`
- Condición suficiente de convergencia: `|g'(x)| < 1`
- Para `g(x) = 0.5·cos(x) + 1.5`: `|g'(x)| = 0.5·|sin(x)| ≤ 0.5 < 1` (siempre converge)
- Incluye cobweb plot para visualizar la convergencia

---

## Estándares de Código

- PEP 8 en todo el código
- Type hints en todas las funciones
- Docstrings en formato Google
- Manejo de excepciones específicas por módulo
- Separación clara entre lógica numérica, interfaz y utilidades
