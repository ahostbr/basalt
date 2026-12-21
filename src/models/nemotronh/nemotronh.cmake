# src/models/nemotronh/nemotronh.cmake - the Nemotron-H model: its kernels, its library and its tests.
add_library(nemotronh_kernels STATIC src/models/nemotronh/kernels/ops.cu)
target_include_directories(nemotronh_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nemotronh_kernels PUBLIC ${_gpu_runtime_target})

if(BUILD_TESTING)
  add_executable(nemotronh_kernels_parity src/models/nemotronh/kernels/kernels_parity.cpp)
  target_include_directories(nemotronh_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(nemotronh_kernels_parity PRIVATE nemotronh_kernels kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME nemotronh_kernels_parity COMMAND nemotronh_kernels_parity)
endif()
