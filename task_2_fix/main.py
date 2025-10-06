import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate as spi


def func(x: np.ndarray | float) -> np.ndarray | float:
    """Інтегровна функція f(x) = x^2."""
    return np.asarray(x) ** 2


def monte_carlo_integral(f, a: float, b: float, n_samples: int = 100_000, seed: int | None = 42):
    """Оцінка інтеграла методом Монте‑Карло для одновимірної функції на відрізку [a, b].

    Повертає кортеж (estimate, std_error).
    """
    rng = np.random.default_rng(seed)
    xs = rng.uniform(a, b, size=n_samples)
    fx = f(xs)
    width = b - a
    estimate = width * fx.mean()
    # Оцінка стандартної помилки для середнього значення
    std_error = width * fx.std(ddof=1) / np.sqrt(n_samples)
    return float(estimate), float(std_error)


if __name__ == "__main__":
    a = 0.0  # Нижня межа
    b = 2.0  # Верхня межа

    # Аналітичне значення інтеграла ∫_a^b x^2 dx = (b^3 - a^3)/3
    exact_analytic = (b**3 - a**3) / 3.0

    # Обчислення Монте‑Карло
    mc_value, mc_se = monte_carlo_integral(func, a, b, n_samples=200_000, seed=123)

    quad_value, quad_error = spi.quad(lambda x: x**2, a, b)

    # Порівняння та висновки
    def rel_err(est, true):
        return abs(est - true) / abs(true)

    print("Інтегруємо f(x) = x^2 на відрізку [0, 2]")
    print(f"Монте‑Карло оцінка: {mc_value:.8f} (SE ≈ {mc_se:.8f})")
    print(f"Аналітичне значення: {exact_analytic:.8f}  | похибка: {abs(mc_value-exact_analytic):.8f}  | відн. похибка: {rel_err(mc_value, exact_analytic):.6%}")

    print(
        f"quad (SciPy): {quad_value:.8f} (оцінка абс. помилки SciPy: {quad_error:.2e})  | різниця з МК: {abs(mc_value - quad_value):.8f}")

    # Побудова графіка з підсвіткою площі
    x = np.linspace(-0.5, 2.5, 400)
    y = func(x)

    fig, ax = plt.subplots()
    ax.plot(x, y, 'r', linewidth=2, label='f(x) = x^2')

    # Заповнення області під кривою на [a,b]
    ix = np.linspace(a, b, 200)
    iy = func(ix)
    ax.fill_between(ix, iy, color='gray', alpha=0.3, label='Площа під кривою')

    # Підписи та межі
    ax.set_xlim([x[0], x[-1]])
    ax.set_ylim([0, max(y) + 0.1])
    ax.set_xlabel('x')
    ax.set_ylabel('f(x)')

    # Позначення меж інтегрування
    ax.axvline(x=a, color='gray', linestyle='--')
    ax.axvline(x=b, color='gray', linestyle='--')

    # Анотації з результатами обчислень
    title = f"Інтегрування f(x)=x^2 на [ {a:g} , {b:g} ]\n"
    title += f"МК: {mc_value:.6f} (SE {mc_se:.6f}) | Аналітичне: {exact_analytic:.6f}"
    title += f" | quad: {quad_value:.6f}"
    ax.set_title(title)

    ax.legend()
    plt.grid(True)
    plt.show()