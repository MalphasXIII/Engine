# eng_approx: the choices of the fast mode. No GPU, no disk.
add_library(eng_approx STATIC src/chooser.cpp)
target_include_directories(eng_approx PUBLIC include ../gops/include)
target_link_libraries(eng_approx PUBLIC eng_cache eng_mem)
add_executable(approx_test tests/test.cpp)
target_link_libraries(approx_test PRIVATE eng_approx eng_model)
add_test(NAME approx COMMAND approx_test)
add_executable(approx_sim tools/approx_sim.cpp)
target_link_libraries(approx_sim PRIVATE eng_approx)
