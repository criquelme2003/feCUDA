# forgethreads

Implementación en CUDA C++ de la composición max-mín iterativa usada para
calcular efectos olvidados sobre matrices de incidencia de gran volumen.
Expuesta a Python como el módulo `forgethreads` (pybind11), con intercambio
de datos vía DLPack (numpy, JAX, PyTorch, TensorFlow).

Trabajo de título: *Aceleración CUDA y regímenes empíricos de profundidad de
detención en efectos olvidados max-mín iterativos* (ver `docs/main.pdf`).

## Qué hace

`ft.maxmin(a, b, thr, order, kernel=4)` recibe dos matrices `[B, M, N]`
(float16/bfloat16, vía DLPack) y aplica la composición max-mín de forma
iterativa hasta `order` veces o hasta que un paso no agregue efectos nuevos
por sobre el umbral `thr`. Devuelve `(effective_order, effects_per_order)`:

- `effective_order`: último paso con efectos nuevos (0 si no hubo ninguno).
- `effects_per_order[s]`: cantidad de pares que superaron el umbral en el
  paso `s+1`.

```python
import numpy as np
import forgethreads as ft

E = np.random.rand(1, 500, 500).astype(np.float16)
effective_order, effects_per_order = ft.maxmin(E, E.copy(), 0.5, 100)
```

El parámetro `kernel` selecciona la variante del kernel GPU (ver
`src/kernels/maxmin/`):

- `1`: naive (reducción por bloque, sin tiling).
- `2`: tiled 32×32 con memoria compartida.
- `4` (por defecto): blocktiling 2D 64×64, versión de producción.

## Build

Requiere un toolchain CUDA (`nvcc`) y Python con headers de desarrollo.
CMake descarga pybind11 y DLPack vía `FetchContent`.

```bash
./scripts/create_pyenv.sh   # crea un entorno conda con las dependencias
conda activate fecuda
./scripts/build.sh          # compila fecuda_main y el módulo forgethreads
```

El módulo `forgethreads` queda en la raíz del repo; para usarlo desde
Python basta con que el intérprete lo encuentre en el `PYTHONPATH`
(por ejemplo, ejecutando desde la raíz del repo).

`fecuda_main` es un smoke-test que corre `maxminv4` sobre varios tamaños
con datos aleatorios de semilla fija y valida el conteo de efectos de
orden 1 contra una referencia CPU O(M³).

## Reproducibilidad de los resultados de la tesis

- `comparativa/`: comparación de tiempos y límites de memoria entre
  `forgethreads` y `forgeffects` (capítulo 3.2). `time.py` reproduce los
  tiempos hasta orden 3 (cuadro 3.5); `bench_etapa3.py` compara los
  kernels v2 y v4 en dimensiones grandes (cuadro 3.6); `memory_bounds.py`
  busca el tamaño máximo manejable por cada implementación.
- `comprobacion_empirica/`: caracterización empírica del orden de
  detención η₀ (capítulo 4). `sweep_n_block.py` reproduce el barrido
  principal de 132 celdas × 20 réplicas (figura 4.1); `effects_per_order.py`
  captura los efectos por orden en n=2500 (cuadro 4.4); `tablas_profundidad.py`
  genera los cuadros 4.1, 4.3 y 4.4 a partir de esos CSV.

## Estructura

- `src/`, `include/` — kernels CUDA, algoritmos de composición max-mín,
  bindings pybind11/DLPack (`TensorResult`).
- `comparativa/` — comparación de rendimiento contra `forgeffects`.
- `comprobacion_empirica/` — generación y análisis del experimento de
  orden de detención.
- `docs/main.pdf` — documento de tesis.
