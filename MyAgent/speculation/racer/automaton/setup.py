from Cython.Build import cythonize
from setuptools import Extension, setup

extension = Extension(
    "Automaton", ["automaton.pyx"], depends=["src/automaton.cpp"],
    include_dirs=["."], language="c++", extra_compile_args=["-std=c++17", "-O2"],
)
setup(name="mareuse-racer-automaton", version="0.1.0", author="Zihong Zhang",
      ext_modules=cythonize([extension], build_dir="build", language_level=3))
