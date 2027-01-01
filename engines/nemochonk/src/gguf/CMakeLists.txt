set(ENG_TEST_DATA "" CACHE PATH "Directory holding the real GGUF headers used by tests (empty: those tests are skipped)")

add_library(eng_gguf STATIC src/types.cpp src/header.cpp src/model.cpp)
target_include_directories(eng_gguf PUBLIC include)

add_executable(gguf_test tests/gguf_test.cpp)
target_link_libraries(gguf_test PRIVATE eng_gguf)
add_test(NAME gguf_synthetic COMMAND gguf_test)

# Exit code 77 means "skipped" (ENG_TEST_DATA is empty).
add_executable(gguf_real_test tests/gguf_real_test.cpp)
target_link_libraries(gguf_real_test PRIVATE eng_gguf)
add_test(NAME gguf_real_headers COMMAND gguf_real_test "${ENG_TEST_DATA}")
set_tests_properties(gguf_real_headers PROPERTIES SKIP_RETURN_CODE 77)
