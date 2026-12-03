# Scripts

### create_pyenv.sh
Crea el entorno conda usado para compilar y ejecutar el proyecto (Python,
pybind11, numpy, cmake, tensorflow y lo listado en `requirements.txt`).
- Uso: `./create_pyenv.sh [-n|--name NOMBRE] [-p|--python VERSION] [-f|--force]`

### build.sh
Compila el proyecto con CMake (target `fecuda_main` y el módulo `forgethreads`).
- Uso: `./build.sh [-c|--clean] [-d|--debug|-r|--release] [-j|--jobs N]`
