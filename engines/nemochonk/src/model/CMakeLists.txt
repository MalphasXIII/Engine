set(ENG_MODEL_DIR "" CACHE PATH "Directory of the five real shards used by the model tests (empty: those tests are skipped)")
set(ENG_ENGRAM_FILE "" CACHE FILEPATH "Real Engram table used by the model tests (empty: Engram is left out)")

add_library(eng_model STATIC
  src/config.cpp src/ops.cpp src/linear.cpp src/dot_avx2.cpp src/sources.cpp src/trace.cpp src/transformer.cpp)
target_include_directories(eng_model PUBLIC include PRIVATE src)
target_link_libraries(eng_model PUBLIC eng_gguf eng_quant)
set_source_files_properties(src/dot_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")

add_executable(model_ops_test tests/ops_test.cpp)
target_include_directories(model_ops_test PRIVATE src ../gguf/tests)
target_link_libraries(model_ops_test PRIVATE eng_model)
add_test(NAME model_ops COMMAND model_ops_test)

add_executable(model_sequence_test tests/sequence_test.cpp)
target_include_directories(model_sequence_test PRIVATE ../gguf/tests)
target_link_libraries(model_sequence_test PRIVATE eng_model)
add_test(NAME model_sequence COMMAND model_sequence_test "${CMAKE_CURRENT_BINARY_DIR}")

# Exit code 77 means "skipped". Missing shards are replaced by their headers from ENG_TEST_DATA.
add_executable(model_real_test tests/real_test.cpp)
target_include_directories(model_real_test PRIVATE ../gguf/tests)
target_link_libraries(model_real_test PRIVATE eng_model)
add_test(NAME model_real COMMAND model_real_test "${ENG_MODEL_DIR}" "${ENG_TEST_DATA}" "${ENG_ENGRAM_FILE}")
set_tests_properties(model_real PROPERTIES SKIP_RETURN_CODE 77)

if(TARGET eng_tok)
  add_executable(model_run tools/model_run.cpp)
  target_link_libraries(model_run PRIVATE eng_model eng_tok)
endif()
