from setuptools import setup, find_packages

setup(
    name="neural-zero-finder-pro",
    version="25.0.0",
    description="Sovereign 100% Pure-NumPy Nonlinear & Stiff PDE Solver (0% SciPy dependency)",
    packages=find_packages(include=["nzf*"]),
    install_requires=["numpy>=1.21.0"],
    python_requires=">=3.9",
)
