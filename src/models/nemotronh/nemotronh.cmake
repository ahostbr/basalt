add_library(nemotronh_kernels STATIC src/models/nemotronh/kernels/ops.cu)
target_include_directories(nemotronh_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nemotronh_kernels PUBLIC ${_gpu_runtime_target})

add_library(model_nemotronh STATIC src/models/nemotronh/adapter.cpp src/models/nemotronh/pack.cpp src/models/nemotronh/model.cpp
  src/models/nemotronh/session.cpp)
target_include_directories(model_nemotronh PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_nemotronh PUBLIC model tokenizer engine_session nemotronh_kernels session_core kernels core
  cublas_library ${_gpu_runtime_target})

if(BUILD_TESTING)
  add_executable(nemotronh_kernels_parity src/models/nemotronh/kernels/kernels_parity.cpp)
  target_include_directories(nemotronh_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(nemotronh_kernels_parity PRIVATE nemotronh_kernels kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME nemotronh_kernels_parity COMMAND nemotronh_kernels_parity)

  add_executable(nemotronh_forward_test tests/models/nemotronh/forward_test.cpp)
  target_include_directories(nemotronh_forward_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(nemotronh_forward_test PRIVATE model_nemotronh model_file ${_gpu_runtime_target})
  basalt_gpu_test(NAME nemotronh_forward COMMAND nemotronh_forward_test)
endif()

