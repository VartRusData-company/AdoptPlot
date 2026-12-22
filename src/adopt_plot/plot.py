
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 VartRusData. All rights reserved.

from sympy import *
import numpy as np
import matplotlib.pyplot as plt
import logging
import re
import sympy

from . import TooManyVariablesError, PltNotFoundError


def get_all_sympy_function_names():
    """Собирает имена всех встроенных функций и констант SymPy."""
    names = set(sympy.__all__)
    return names


def insert_multiplication_signs(expr: str, extra_functions=None) -> str:
    """
    Вставляет знаки умножения с учётом неявного умножения.
    Поддерживает латиницу и кириллицу в именах переменных.
    Защищает все известные SymPy-функции и константы от разбиения.
    """
    func_set = get_all_sympy_function_names()

    if extra_functions:
        func_set.update(extra_functions)

    sorted_funcs = sorted(func_set, key=len, reverse=True)
    func_pattern = '|'.join(re.escape(f) for f in sorted_funcs)

    LETTER = r'[A-Za-zА-Яа-яёЁ_]'
    LETTER_DIGIT = r'[\dA-Za-zА-Яа-яёЁ_]'

    # === ШАГ 1: Защита известных имён ===
    protected = {}

    def protect_known(match):
        name = match.group(0)

        if name not in func_set:
            return name

        placeholder = f'\ue000{len(protected)}\ue001'
        protected[placeholder] = name
        return placeholder

    expr = re.sub(r'[A-Za-z_]\w*', protect_known, expr)

    # === ШАГ 2: Вставка знаков умножения ===
    expr = re.sub(
        rf'(\d+)(\ue000\d+\ue001)(?=\()',
        r'\1*\2',
        expr
    )

    expr = re.sub(
        rf'(\d)({func_pattern})(?=\()',
        r'\1*\2',
        expr
    )

    expr = re.sub(
        rf'({LETTER})({func_pattern})(?=\()',
        r'\1*\2',
        expr
    )

    expr = re.sub(rf'(\d)({LETTER})', r'\1*\2', expr)
    expr = re.sub(rf'({LETTER})(?={LETTER})', r'\1*', expr)
    expr = re.sub(rf'({LETTER_DIGIT})(\()', r'\1*\2', expr)
    expr = re.sub(rf'(\))({LETTER_DIGIT}\()', r'\1*\2', expr)

    # === ШАГ 3: Восстановление защищённых имён ===
    for placeholder, name in protected.items():
        expr = expr.replace(placeholder, name)

    return expr


from typing import Literal, Optional, Tuple


class AdoptPlot:
    def __init__(
        self,
        expr: str,
        lib: Literal['contour', 'implicit', None] = None,
        xlims: Tuple[float, float] = (-20, 20),
        ylims: Tuple[float, float] = (-20, 20),
        n: int = 10000,
        depth: int = 9,
        linewidth: float = 2.0,
        limit: float | Tuple[float, float, float, float] = 100,
        color: str = 'blue',
        legend: bool = True,
        points: bool = True,
        grid: bool = True,
        interact: bool = True,
        show: bool = True,
        text_legend: Optional[str] = None
    ):
        """
        Plots an implicit function with adaptive engine selection.
        """
        try:
            self.lib = lib
            self.xlims = xlims
            self.ylims = ylims
            self.n = n
            self.depth = depth
            self.linewidth = linewidth
            self.color = color
            self.legend = legend
            self.points = points
            self.grid = grid
            self.interact = interact
            self.is_show = show
            self.limit = limit
            self.text_legend = text_legend

            equations_str = expr

            logging.info(
                f"Полученная строка уравнений: {equations_str}"
            )

            if equations_str == "":
                raise ValueError("Empty string is not allowed.")

            equation = equations_str
            expressions = []
            used_variables = set()

            logging.info(f"Преобразование уравнения: {equation}")

            equation = insert_multiplication_signs(equation)

            lhs, rhs = equation.split('=')

            logging.info(str(lhs))
            logging.info(str(rhs))

            expressions.append(Eq(sympify(lhs), sympify(rhs)))

            logging.info(f"Добавлено уравнение: {expressions[-1]}")

            used_variables.update(
                list(expressions[-1].free_symbols)
            )

            logging.info(
                f"Переменные, задействованные в уравнениях: {used_variables}"
            )

            self.eq = expressions[0]
            self.vars_list = list(self.eq.free_symbols)

            if len(self.vars_list) == 2:
                self.var1, self.var2 = (
                    self.vars_list[0],
                    self.vars_list[1]
                )

                self.plot_equation()
                return

            else:
                raise TooManyVariablesError(
                    f"adopt_plot supports only 2D plots. "
                    f"Received {len(self.vars_list)} variables: "
                    f"{self.vars_list}. "
                    f"If you need a 3D plot, wait for the next version!"
                )

        except Exception:
            raise

    def plot_equation(self):
        try:

            def has_odz(expr, var1, var2):
                """
                Проверяет наличие ограничений ОДЗ.
                """
                if (
                    expr.has(log)
                    or expr.has(sqrt)
                    or expr.has(asin)
                    or expr.has(acos)
                ):
                    return True

                numer, denom = expr.as_numer_denom()

                if (
                    var1 in denom.free_symbols
                    or var2 in denom.free_symbols
                ):
                    return True

                return False

            expr = self.eq.lhs - self.eq.rhs

            vars_list = sorted(
                self.eq.free_symbols,
                key=lambda s: str(s)
            )

            var1, var2 = vars_list[0], vars_list[1]

            # === ПОИСК ПЕРЕСЕЧЕНИЙ С ОСЯМИ ===

            def find_intercepts(expression, variable):
                """
                Ищет действительные пересечения с осью.

                Сначала использует SymPy solveset.
                Если SymPy возвращает ConditionSet или
                не может решить уравнение, применяется
                численный поиск на заданном диапазоне.
                """

                roots = []

                try:
                    solutions = solveset(
                        expression,
                        variable,
                        domain=S.Reals
                    )

                    if isinstance(solutions, FiniteSet):
                        for solution in solutions:
                            try:
                                value = solution.evalf()

                                if value.is_real is True:
                                    numeric_value = float(value)

                                    if np.isfinite(numeric_value):
                                        roots.append(numeric_value)

                            except (TypeError, ValueError):
                                continue

                        return sorted(set(roots))

                except Exception as e:
                    logging.debug(
                        f"SymPy solveset error: {e}"
                    )

                # === ЧИСЛЕННЫЙ ПОИСК ===

                try:
                    numeric_function = lambdify(
                        variable,
                        expression,
                        modules=['numpy']
                    )

                    search_min = -float(self.limit)
                    search_max = float(self.limit)

                    if isinstance(self.limit, tuple):
                        if str(variable) == str(var1):
                            search_min = float(self.limit[0])
                            search_max = float(self.limit[1])
                        else:
                            search_min = float(self.limit[2])
                            search_max = float(self.limit[3])

                    samples = np.linspace(
                        search_min,
                        search_max,
                        10000
                    )

                    values = np.asarray(
                        numeric_function(samples),
                        dtype=float
                    )

                    values = np.broadcast_to(
                        values,
                        samples.shape
                    )

                    for i in range(len(samples) - 1):
                        a = samples[i]
                        b = samples[i + 1]

                        fa = values[i]
                        fb = values[i + 1]

                        if not (
                            np.isfinite(fa)
                            and np.isfinite(fb)
                        ):
                            continue

                        if fa == 0:
                            roots.append(float(a))

                        elif fa * fb < 0:
                            try:
                                for _ in range(50):
                                    middle = (a + b) / 2

                                    fm = float(
                                        numeric_function(middle)
                                    )

                                    if not np.isfinite(fm):
                                        break

                                    if abs(fm) < 1e-10:
                                        a = middle
                                        b = middle
                                        break

                                    if fa * fm < 0:
                                        b = middle
                                        fb = fm
                                    else:
                                        a = middle
                                        fa = fm

                                roots.append(float((a + b) / 2))

                            except Exception:
                                continue

                    if np.isfinite(values[-1]) and values[-1] == 0:
                        roots.append(float(samples[-1]))

                except Exception as e:
                    logging.debug(
                        f"Numerical intercept search error: {e}"
                    )

                # Удаляем близкие дубликаты
                unique_roots = []

                for root in sorted(roots):
                    if not unique_roots or not np.isclose(
                        root,
                        unique_roots[-1],
                        atol=1e-7
                    ):
                        unique_roots.append(root)

                return unique_roots

            x_intercepts = find_intercepts(
                expr.subs(var2, 0),
                var1
            )

            y_intercepts = find_intercepts(
                expr.subs(var1, 0),
                var2
            )

            # === ОБРАБОТКА МАСШТАБИРОВАНИЯ ===

            def zoom_key_handler(event):

                if event.inaxes != self.ax:
                    return

                scale_factor = 1.2

                cur_xlim = self.ax.get_xlim()
                cur_ylim = self.ax.get_ylim()

                x_center = (
                    cur_xlim[0] + cur_xlim[1]
                ) / 2

                y_center = (
                    cur_ylim[0] + cur_ylim[1]
                ) / 2

                cur_xrange = cur_xlim[1] - cur_xlim[0]
                cur_yrange = cur_ylim[1] - cur_ylim[0]

                if event.key in (
                    'ctrl+plus',
                    'ctrl+equal',
                    'ctrl+=',
                    'ctrl++'
                ):
                    new_xrange = cur_xrange / scale_factor
                    new_yrange = cur_yrange / scale_factor

                elif event.key in (
                    'ctrl+minus',
                    'ctrl+-'
                ):
                    new_xrange = cur_xrange * scale_factor
                    new_yrange = cur_yrange * scale_factor

                else:
                    return

                self.ax.set_xlim([
                    x_center - new_xrange / 2,
                    x_center + new_xrange / 2
                ])

                self.ax.set_ylim([
                    y_center - new_yrange / 2,
                    y_center + new_yrange / 2
                ])

                event.canvas.draw_idle()

            # === ВЫБОР ДВИЖКА ===

            if (
                self.lib == 'implicit'
                or (
                    has_odz(expr, var1, var2)
                    and self.lib is None
                )
            ):

                from sympy.plotting import plot_implicit

                self.current_engine = 'implicit'

                if isinstance(self.limit, (int, float)):
                    self.p = plot_implicit(
                        self.eq,
                        (var1, -self.limit, self.limit),
                        (var2, -self.limit, self.limit),
                        show=False,
                        n=self.n,
                        depth=self.depth,
                        line_color=self.color
                    )

                elif isinstance(self.limit, tuple):

                    if len(self.limit) == 4:
                        self.p = plot_implicit(
                            self.eq,
                            (var1, *self.limit[:2]),
                            (var2, *self.limit[2:]),
                            show=False,
                            n=self.n,
                            depth=self.depth,
                            line_color=self.color
                        )

                    else:
                        raise ValueError(
                            f"Length mismatch "
                            f"(expected 4), got {len(self.limit)}."
                        )

                else:
                    raise TypeError(
                        f"Type mismatch. "
                        f"Expected float | tuple[float, float, float, float], "
                        f"got {type(self.limit)}."
                    )

                self.p.process_series()

                self.ax = self.p.ax
                self.fig = self.p.fig

                logging.info(f"{self.ax}")

                if self.interact:
                    self.fig.canvas.mpl_connect(
                        'key_press_event',
                        zoom_key_handler
                    )

                x_coords_str = (
                    ", ".join(
                        [f"({x:.2f}, 0)" for x in x_intercepts]
                    )
                    if x_intercepts else "Нет"
                )

                y_coords_str = (
                    ", ".join(
                        [f"(0, {y:.2f})" for y in y_intercepts]
                    )
                    if y_intercepts else "Нет"
                )

                self.ax.plot(
                    [],
                    [],
                    ' ',
                    label=f"${latex(self.eq)}$"
                )

                patches = self.ax.patches

                logging.info(f"{patches}")

                from matplotlib.spines import Spine

                for collection in self.ax.collections:
                    collection.set_linewidth(self.linewidth)
                    collection.set_edgecolor(self.color)

                for patch in self.ax.patches:
                    if isinstance(patch, Spine):
                        continue

                    patch.set_linewidth(self.linewidth)
                    patch.set_edgecolor(self.color)

                for line in self.ax.lines:
                    line.set_linewidth(self.linewidth)
                    line.set_color(self.color)

                # === ТОЧКИ ПЕРЕСЕЧЕНИЯ ===

                try:
                    if self.points:

                        if x_intercepts:
                            self.ax.scatter(
                                x_intercepts,
                                [0] * len(x_intercepts),
                                s=60,
                                color='red',
                                marker='o',
                                zorder=5,
                                label=(
                                    f"Пересечения с X: "
                                    f"{x_coords_str}"
                                )
                            )

                        if y_intercepts:
                            self.ax.scatter(
                                [0] * len(y_intercepts),
                                y_intercepts,
                                s=60,
                                color='blue',
                                marker='o',
                                zorder=5,
                                label=(
                                    f"Пересечения с Y: "
                                    f"{y_coords_str}"
                                )
                            )

                except Exception as e:
                    logging.warning(
                        f"Ошибка при добавлении точек пересечения: {e}"
                    )

                # === ОФОРМЛЕНИЕ ===

                self.ax.axhline(
                    0,
                    color='black',
                    linewidth=1
                )

                self.ax.axvline(
                    0,
                    color='black',
                    linewidth=1
                )

                self.ax.set_xlim(self.xlims)
                self.ax.set_ylim(self.ylims)

                self.ax.set_xlabel(str(var1))
                self.ax.set_ylabel(str(var2))

                if self.text_legend:
                    self.ax.plot(
                        [],
                        [],
                        ' ',
                        label=f"{self.text_legend}"
                    )

                if self.legend:
                    self.ax.legend()

                if self.grid:
                    self.ax.grid(
                        True,
                        linestyle='--',
                        alpha=0.7
                    )

                self.p.fig.tight_layout()

                self.plt = self.p.plt

                if self.is_show:
                    self.p.plt.show()

                return

            # === CONTOUR ENGINE ===

            else:

                self.current_engine = 'contour'

                if isinstance(self.limit, (float, int)):

                    x_vals = np.linspace(
                        -self.limit,
                        self.limit,
                        self.n
                    )

                    y_vals = np.linspace(
                        -self.limit,
                        self.limit,
                        self.n
                    )

                elif isinstance(self.limit, tuple):

                    if len(self.limit) == 4:

                        x_vals = np.linspace(
                            self.limit[0],
                            self.limit[1],
                            self.n
                        )

                        y_vals = np.linspace(
                            self.limit[2],
                            self.limit[3],
                            self.n
                        )

                    else:
                        raise ValueError(
                            f"Length mismatch "
                            f"(expected 4), got {len(self.limit)}."
                        )

                else:
                    raise TypeError(
                        f"Type mismatch. "
                        f"Expected float | tuple[float, float, float, float], "
                        f"got {type(self.limit)}."
                    )

                y_vals[~np.isfinite(y_vals)] = np.nan

                X, Y = np.meshgrid(x_vals, y_vals)

                f = lambdify(
                    (var1, var2),
                    expr,
                    modules='numpy'
                )

                Z = f(X, Y)

                self.fig, self.ax = plt.subplots()

                if self.interact:
                    self.fig.canvas.mpl_connect(
                        'key_press_event',
                        zoom_key_handler
                    )

                x_coords_str = (
                    ", ".join(
                        [f"({x:.2f}, 0)" for x in x_intercepts]
                    )
                    if x_intercepts else "Нет"
                )

                y_coords_str = (
                    ", ".join(
                        [f"(0, {y:.2f})" for y in y_intercepts]
                    )
                    if y_intercepts else "Нет"
                )

                self.ax.contour(
                    X,
                    Y,
                    Z,
                    levels=[0],
                    colors=self.color,
                    linewidths=self.linewidth
                )

                self.ax.plot(
                    [],
                    [],
                    ' ',
                    label=f"Уравнение: ${latex(self.eq)}$"
                )

                self.ax.axhline(
                    0,
                    color='black',
                    linewidth=1
                )

                self.ax.axvline(
                    0,
                    color='black',
                    linewidth=1
                )

                if self.points:

                    if x_intercepts:
                        self.ax.scatter(
                            x_intercepts,
                            [0] * len(x_intercepts),
                            s=60,
                            color='red',
                            marker='o',
                            zorder=5,
                            label=f"Пересечения с X: {x_coords_str}"
                        )

                    if y_intercepts:
                        self.ax.scatter(
                            [0] * len(y_intercepts),
                            y_intercepts,
                            s=60,
                            color='blue',
                            marker='o',
                            zorder=5,
                            label=f"Пересечения с Y: {y_coords_str}"
                        )

                self.ax.set_xlabel(str(var1))
                self.ax.set_ylabel(str(var2))

                if self.grid:
                    self.ax.grid(
                        True,
                        linestyle='--',
                        alpha=0.7
                    )

                self.ax.set_xlim(self.xlims)
                self.ax.set_ylim(self.ylims)

                if self.text_legend:
                    self.ax.plot(
                        [],
                        [],
                        ' ',
                        label=f"{self.text_legend}"
                    )

                if self.legend:
                    self.ax.legend()

                self.plt = plt

                if self.is_show:
                    self.plt.show()

        except Exception as e1:

            logging.warning(
                f"Matplotlib contour не сработал: {e1}"
            )

            from sympy.plotting import plot_implicit

            p = plot_implicit(
                self.eq,
                (var1, -10, 10),
                (var2, -10, 10),
                show=False
            )

            p.show()

    def show(self):
        try:
            if hasattr(self, 'plt'):
                self.plt.show()
            else:
                raise PltNotFoundError("plt Not Found")

        except Exception:
            raise

    def save(
        self,
        path,
        dpi: int = 300,
        format: str | None = None,
        bbox_inches: Literal[
            'tight',
            'standard',
            None
        ] = 'tight',
        pad_inches: float | int = 0,
        transparent: bool = False,
        orientation: Literal[
            'landscape',
            'portrait'
        ] = 'landscape',
        metadata=None
    ):
        try:
            if hasattr(self, 'fig'):
                self.fig.savefig(
                    path,
                    dpi=dpi,
                    format=format,
                    bbox_inches=bbox_inches,
                    pad_inches=pad_inches,
                    transparent=transparent,
                    orientation=orientation,
                    metadata=metadata
                )

            else:
                raise PltNotFoundError("fig not found")

        except Exception:
            raise

    def add_plot(self, other):
        """Добавляет график другой функции на этот же объект."""

        for line in other.ax.lines:
            self.ax.add_line(line)

        for collection in other.ax.collections:
            self.ax.add_collection(collection)

        if self.legend:
            self.ax.legend()

        self.ax.set_xlim(self.xlims)
        self.ax.set_ylim(self.ylims)
