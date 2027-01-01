# eng_gattn: the attention sublayer on the GPU, with the state of the conversation in VRAM.
add_library(eng_gattn STATIC src/core.cpp src/select.cpp src/attention.cpp)
target_include_directories(eng_gattn PUBLIC include PRIVATE src)
target_link_libraries(eng_gattn PUBLIC eng_gops eng_model)
eng_embed_shaders(eng_gattn eng::gattn row_quant small index_score block_best topk_hist topk_pick topk_count topk_scan topk_write
  core_rotate core_gather core_gather_t core_score core_softmax core_sum)

foreach(t core attention)
  add_executable(gattn_${t}_test tests/test_${t}.cpp)
  target_include_directories(gattn_${t}_test PRIVATE src ${CMAKE_CURRENT_BINARY_DIR}/gen ../gops/tests ../vk/tests ../model/tests ../gguf/tests)
  target_link_libraries(gattn_${t}_test PRIVATE eng_gattn eng_quant)
  add_test(NAME gattn_${t} COMMAND gattn_${t}_test)
  add_test(NAME gattn_${t}_validation COMMAND gattn_${t}_test --validation)
  set_tests_properties(gattn_${t}_validation PROPERTIES ENVIRONMENT "VK_ADD_LAYER_PATH=${ENG_VULKAN_SDK}/Bin")
  set_tests_properties(gattn_${t} gattn_${t}_validation PROPERTIES RUN_SERIAL TRUE LABELS gpu)
endforeach()
