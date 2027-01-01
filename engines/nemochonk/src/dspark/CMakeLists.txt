# eng_dspark: the draft model.
add_library(eng_dspark STATIC src/drafter.cpp src/weights.cpp)
target_include_directories(eng_dspark PUBLIC include PRIVATE src)
target_link_libraries(eng_dspark PUBLIC eng_gmodel eng_par)

add_executable(dspark_bench tools/dspark_bench.cpp)
target_include_directories(dspark_bench PRIVATE ../vk/tests ../gmodel/src)
target_link_libraries(dspark_bench PRIVATE eng_dspark eng_tok)
