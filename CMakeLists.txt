cmake_minimum_required(VERSION 3.22)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# El toolchain CUDA/C++ se toma del entorno (o de -DCMAKE_CUDA_COMPILER=...
# / -DCMAKE_CXX_COMPILER=... al configurar); no se fija aquí para no atar el
# build a una instalación de CUDA específica.

project(FeCUDA LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES native)
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)


find_package(CUDAToolkit REQUIRED)

#set(Python_EXECUTABLE /home/criquelme/.conda/envs/fecuda/bin/python)
#set(PYBIND11_FINDPYTHON ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development)

include(FetchContent)

FetchContent_Declare(
  pybind11
  GIT_REPOSITORY https://github.com/pybind/pybind11.git
  GIT_TAG v2.13.6  # fija una versión estable
)
FetchContent_MakeAvailable(pybind11)

# ======== DLpack ==========
FetchContent_Declare(
  dlpack
  GIT_REPOSITORY https://github.com/dmlc/dlpack.git
  GIT_TAG v1.3  # fija una versión estable
)
FetchContent_MakeAvailable(dlpack)




file(GLOB ALGORITHM_SOURCES "src/algorithms/*.cu")
file(GLOB_RECURSE KERNEL_SOURCES "src/kernels/*.cu")

# ===== Ejecutable =====
add_executable(fecuda_main
  src/main.cu
  ${ALGORITHM_SOURCES}
  ${KERNEL_SOURCES}
)

target_include_directories(fecuda_main
  PRIVATE include
)

target_link_libraries(fecuda_main
  PRIVATE
  CUDA::curand
  pybind11::headers
  Python::Python
  dlpack
)

set(CMAKE_BUILD_TYPE RelWithDebInfo)

target_compile_options(fecuda_main
  PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:
  -lineinfo
  >
)

target_compile_options(fecuda_main
  PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:
  -g
  -O0
  >
)


# ===== Módulo Python =====
pybind11_add_module(forgethreads
  src/bindings.cu
  ${ALGORITHM_SOURCES}
  ${KERNEL_SOURCES}
)

set_target_properties(forgethreads PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}
)


target_include_directories(forgethreads
  PRIVATE include
)
target_link_libraries(forgethreads
  PRIVATE
  CUDA::curand
  dlpack
)

set_source_files_properties(src/bindings.cu PROPERTIES
  COMPILE_OPTIONS "-Xcompiler=-O1"
)

target_compile_options(forgethreads
  PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:
  --expt-extended-lambda
  >
)

target_compile_options(fecuda_main
  PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:
  --expt-extended-lambda
  >
)

#install(
#  TARGETS forgethreads
#  LIBRARY DESTINATION /lib/python3/site-packages
#)

install(
  TARGETS fecuda_main
  LIBRARY DESTINATION /lib/python3/site-packages
)
