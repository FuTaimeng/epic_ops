cmake_minimum_required(VERSION 3.17...3.24)

project(
  EpicOps
  VERSION 0.1
  LANGUAGES C CXX CUDA
)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# cuda
find_package(CUDAToolkit REQUIRED)

# Provide a no-op CUDA::nvToolsExt target if the CUDA toolkit does not ship one
# (removed in CUDA 12.x, but Torch's CMake config still references it).
if(NOT TARGET CUDA::nvToolsExt)
  add_library(CUDA::nvToolsExt INTERFACE IMPORTED)
endif()

# pytorch
find_package(Torch REQUIRED)
set(CMAKE_CXXFLAGS ${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS})
find_library(TORCH_PYTHON_LIBRARY torch_python REQUIRED PATHS "${TORCH_INSTALL_PREFIX}/lib")

add_subdirectory(src)
