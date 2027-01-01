# eng_vk: Vulkan device layer and compute kernels.
# Needs the Vulkan SDK (headers and glslc only; vulkan-1.dll is loaded at run time):
#   -DENG_VULKAN_SDK=C:/VulkanSDK/1.4.370.0
set(ENG_VULKAN_SDK "$ENV{VULKAN_SDK}" CACHE PATH "Vulkan SDK root (Include, Bin)")
find_program(ENG_GLSLC glslc HINTS "${ENG_VULKAN_SDK}/Bin" NO_DEFAULT_PATH)
find_program(ENG_SPIRV_VAL spirv-val HINTS "${ENG_VULKAN_SDK}/Bin" NO_DEFAULT_PATH)
if(NOT ENG_GLSLC OR NOT ENG_SPIRV_VAL OR NOT EXISTS "${ENG_VULKAN_SDK}/Include/vulkan/vulkan.h")
  message(FATAL_ERROR "eng_vk: set ENG_VULKAN_SDK to the Vulkan SDK root (got '${ENG_VULKAN_SDK}')")
endif()

# Each shader is compiled, validated, then embedded as a C array spirv_<name>.
set(gen ${CMAKE_CURRENT_BINARY_DIR}/gen)
file(MAKE_DIRECTORY ${gen})
set(shaders act matvec expert_hidden accumulate vram_read spin)
set(decls "// Generated.\n#pragma once\n#include <cstdint>\n#include <span>\nnamespace eng::vk {\n")
set(defs "// Generated.\n#include \"shaders_embedded.h\"\nnamespace eng::vk {\n")
set(incs)
foreach(s ${shaders})
  set(src ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${s}.comp)
  add_custom_command(
    OUTPUT ${gen}/${s}.inc
    COMMAND ${ENG_GLSLC} --target-env=vulkan1.3 -O -MD -MF ${gen}/${s}.d -MT ${gen}/${s}.inc -o ${gen}/${s}.spv ${src}
    COMMAND ${ENG_SPIRV_VAL} --target-env vulkan1.3 --scalar-block-layout ${gen}/${s}.spv
    COMMAND ${ENG_GLSLC} --target-env=vulkan1.3 -O -mfmt=num -o ${gen}/${s}.inc ${src}
    DEPENDS ${src} DEPFILE ${gen}/${s}.d
    COMMENT "SPIR-V ${s}" VERBATIM)
  list(APPEND incs ${gen}/${s}.inc)
  string(APPEND decls "extern const std::span<const uint32_t> spirv_${s};\n")
  string(APPEND defs "static const uint32_t data_${s}[] = {\n#include \"${s}.inc\"\n};\nconst std::span<const uint32_t> spirv_${s}(data_${s});\n")
endforeach()
file(CONFIGURE OUTPUT ${gen}/shaders_embedded.h CONTENT "${decls}}\n" @ONLY)
file(CONFIGURE OUTPUT ${gen}/shaders_embedded.cpp CONTENT "${defs}}\n" @ONLY)
set_source_files_properties(${gen}/shaders_embedded.cpp PROPERTIES OBJECT_DEPENDS "${incs}")

add_library(eng_vk STATIC
  include/vk/device.h include/vk/transfer.h include/vk/kernels.h include/vk/keep_awake.h
  src/api.h src/device.cpp src/transfer.cpp src/kernels.cpp src/keep_awake.cpp
  ${gen}/shaders_embedded.cpp ${incs})
target_include_directories(eng_vk PUBLIC include PRIVATE ${gen})
target_include_directories(eng_vk SYSTEM PRIVATE ${ENG_VULKAN_SDK}/Include)
target_link_libraries(eng_vk PRIVATE eng_quant)   # codebooks

add_executable(vk_test_device tests/test_device.cpp)
add_executable(vk_test_kernels tests/test_kernels.cpp)
add_executable(vk_bench bench/vk_bench.cpp)
target_include_directories(vk_bench PRIVATE ${gen} tests)
target_include_directories(vk_test_device PRIVATE ${gen})
foreach(t vk_test_device vk_test_kernels vk_bench)
  target_link_libraries(${t} PRIVATE eng_vk eng_quant)
endforeach()
add_test(NAME vk_device COMMAND vk_test_device)
add_test(NAME vk_kernels COMMAND vk_test_kernels)
# The same tests under the validation layer; any message is a failure.
add_test(NAME vk_device_validation COMMAND vk_test_device --validation)
add_test(NAME vk_kernels_validation COMMAND vk_test_kernels --validation)
set_tests_properties(vk_device_validation vk_kernels_validation PROPERTIES
  ENVIRONMENT "VK_ADD_LAYER_PATH=${ENG_VULKAN_SDK}/Bin")
set_tests_properties(vk_device vk_kernels vk_device_validation vk_kernels_validation PROPERTIES RUN_SERIAL TRUE LABELS gpu)
