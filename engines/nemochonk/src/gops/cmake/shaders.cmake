# eng_embed_shaders(<target> <namespace> <shader...>): compiles shaders/<name>.comp of the current module to
# SPIR-V, validates it, and embeds it in <target> as <namespace>::spirv_<name> (header "shaders_embedded.h").
# Includes from src/vk/shaders and src/gops/shaders are found.
function(eng_embed_shaders target ns)
  set(gen ${CMAKE_CURRENT_BINARY_DIR}/gen)
  file(MAKE_DIRECTORY ${gen})
  set(inc -I ${CMAKE_SOURCE_DIR}/src/vk/shaders -I ${CMAKE_SOURCE_DIR}/src/gops/shaders)
  set(decls "// Generated.\n#pragma once\n#include <cstdint>\n#include <span>\nnamespace ${ns} {\n")
  set(defs "// Generated.\n#include \"shaders_embedded.h\"\nnamespace ${ns} {\n")
  set(incs)
  foreach(s ${ARGN})
    set(src ${CMAKE_CURRENT_SOURCE_DIR}/shaders/${s}.comp)
    add_custom_command(
      OUTPUT ${gen}/${s}.inc
      COMMAND ${ENG_GLSLC} --target-env=vulkan1.3 -O ${inc} -MD -MF ${gen}/${s}.d -MT ${gen}/${s}.inc -o ${gen}/${s}.spv ${src}
      COMMAND ${ENG_SPIRV_VAL} --target-env vulkan1.3 --scalar-block-layout ${gen}/${s}.spv
      COMMAND ${ENG_GLSLC} --target-env=vulkan1.3 -O ${inc} -mfmt=num -o ${gen}/${s}.inc ${src}
      DEPENDS ${src} DEPFILE ${gen}/${s}.d
      COMMENT "SPIR-V ${s}" VERBATIM)
    list(APPEND incs ${gen}/${s}.inc)
    string(APPEND decls "extern const std::span<const uint32_t> spirv_${s};\n")
    string(APPEND defs "static const uint32_t data_${s}[] = {\n#include \"${s}.inc\"\n};\nconst std::span<const uint32_t> spirv_${s}(data_${s});\n")
  endforeach()
  file(CONFIGURE OUTPUT ${gen}/shaders_embedded.h CONTENT "${decls}}\n" @ONLY)
  file(CONFIGURE OUTPUT ${gen}/shaders_embedded.cpp CONTENT "${defs}}\n" @ONLY)
  set_source_files_properties(${gen}/shaders_embedded.cpp PROPERTIES OBJECT_DEPENDS "${incs}")
  target_sources(${target} PRIVATE ${gen}/shaders_embedded.cpp ${incs})
  target_include_directories(${target} PRIVATE ${gen})
endfunction()
