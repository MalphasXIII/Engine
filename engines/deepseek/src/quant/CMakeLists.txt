add_library(eng_quant STATIC
  include/quant/quant.h
  src/kernels.h
  src/codebooks_ggml.cpp
  src/codebooks.cpp
  src/decode.cpp
  src/dispatch.cpp
  src/kernels_avx2.cpp
  src/kernels_avx512.cpp)
target_include_directories(eng_quant PUBLIC include PRIVATE src)
set_source_files_properties(src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
set_source_files_properties(src/kernels_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")

add_executable(quant_test_decode tests/test_decode.cpp)
target_link_libraries(quant_test_decode PRIVATE eng_quant)
add_test(NAME quant_decode COMMAND quant_test_decode)

add_executable(quant_test_kernels tests/test_kernels.cpp)
target_link_libraries(quant_test_kernels PRIVATE eng_quant)
add_test(NAME quant_kernels COMMAND quant_test_kernels)

add_executable(quant_bench bench/quant_bench.cpp)
target_link_libraries(quant_bench PRIVATE eng_quant)
