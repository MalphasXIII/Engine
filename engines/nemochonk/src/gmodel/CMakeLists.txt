# eng_gmodel: the 40 layers on the GPU, experts spread over VRAM, RAM and SSD.
add_library(eng_gmodel STATIC src/gpu_model.cpp src/weights.cpp)
target_include_directories(eng_gmodel PUBLIC include PRIVATE src)
target_link_libraries(eng_gmodel PUBLIC eng_gattn eng_memio eng_cpuexp eng_approx eng_core_api PRIVATE eng_prof)

add_executable(gmodel_test tests/test_synthetic.cpp)
target_include_directories(gmodel_test PRIVATE ../gops/tests ../vk/tests ../model/tests ../gguf/tests)
target_link_libraries(gmodel_test PRIVATE eng_gmodel)
add_test(NAME gmodel COMMAND gmodel_test ${CMAKE_CURRENT_BINARY_DIR})
add_test(NAME gmodel_validation COMMAND gmodel_test ${CMAKE_CURRENT_BINARY_DIR} --validation)
set_tests_properties(gmodel_validation PROPERTIES ENVIRONMENT "VK_ADD_LAYER_PATH=${ENG_VULKAN_SDK}/Bin")
set_tests_properties(gmodel gmodel_validation PROPERTIES RUN_SERIAL TRUE LABELS gpu)

add_executable(gmodel_compare tools/gmodel_compare.cpp)
target_include_directories(gmodel_compare PRIVATE ../vk/tests)
target_link_libraries(gmodel_compare PRIVATE eng_gmodel eng_tok)

add_executable(gmodel_bench bench/gmodel_bench.cpp)
target_include_directories(gmodel_bench PRIVATE ../vk/tests)
target_link_libraries(gmodel_bench PRIVATE eng_gmodel eng_tok)

add_executable(gmodel_lost tools/gmodel_lost.cpp)
target_include_directories(gmodel_lost PRIVATE ../vk/tests)
target_link_libraries(gmodel_lost PRIVATE eng_gmodel eng_tok)

add_executable(gmodel_trace tools/gmodel_trace.cpp)
target_include_directories(gmodel_trace PRIVATE ../vk/tests)
target_link_libraries(gmodel_trace PRIVATE eng_gmodel eng_tok)
