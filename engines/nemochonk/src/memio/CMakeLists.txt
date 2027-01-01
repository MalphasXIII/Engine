# eng_memio: real SSD and VRAM behind the expert store, and the Engram table.
add_library(eng_memio STATIC src/disk.cpp src/gpu.cpp src/engram.cpp)
target_include_directories(eng_memio PUBLIC include)
target_link_libraries(eng_memio PUBLIC eng_io eng_mem eng_model eng_vk)

add_executable(memio_test tests/test_memio.cpp)
target_include_directories(memio_test PRIVATE ../vk/tests ../gguf/tests ../model/tests)
target_link_libraries(memio_test PRIVATE eng_memio)
add_test(NAME memio COMMAND memio_test ${CMAKE_CURRENT_BINARY_DIR})
add_test(NAME memio_validation COMMAND memio_test ${CMAKE_CURRENT_BINARY_DIR} --validation)
set_tests_properties(memio_validation PROPERTIES ENVIRONMENT "VK_ADD_LAYER_PATH=${ENG_VULKAN_SDK}/Bin")
set_tests_properties(memio memio_validation PROPERTIES RUN_SERIAL TRUE LABELS gpu)

add_executable(memio_bench bench/memio_bench.cpp)
target_include_directories(memio_bench PRIVATE ../vk/tests)
target_link_libraries(memio_bench PRIVATE eng_memio)
