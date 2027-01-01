set(ENG_TEST_DATA "" CACHE PATH "Directory holding the real GGUF headers used by tests (empty: those tests are skipped)")

add_library(eng_tok STATIC src/unicode.cpp src/pretokenize.cpp src/tokenizer.cpp src/chat.cpp)
target_include_directories(eng_tok PUBLIC include PRIVATE src)
target_link_libraries(eng_tok PUBLIC eng_gguf)

add_executable(tok_test tests/tok_test.cpp)
target_include_directories(tok_test PRIVATE src ../gguf/tests)
target_link_libraries(tok_test PRIVATE eng_tok)
add_test(NAME tok_synthetic COMMAND tok_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/data")

# Needs s1.gguf (real vocabulary). Exit code 77 means "skipped" (ENG_TEST_DATA is empty).
add_executable(tok_real_test tests/tok_real_test.cpp)
target_include_directories(tok_real_test PRIVATE ../gguf/tests)
target_link_libraries(tok_real_test PRIVATE eng_tok)
add_test(NAME tok_real_vocab COMMAND tok_real_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/data" "${ENG_TEST_DATA}")
set_tests_properties(tok_real_vocab PROPERTIES SKIP_RETURN_CODE 77)
