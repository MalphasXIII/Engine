# eng_backend: core::make_backend for the real model. With this target, src/core builds eng_core.dll.
add_library(eng_backend STATIC src/backend.cpp src/budget.cpp src/text.cpp)
target_include_directories(eng_backend PUBLIC include PRIVATE src)
target_link_libraries(eng_backend PUBLIC eng_core_api PRIVATE eng_dspark eng_gmodel eng_tok eng_par eng_prof)

add_executable(engine_run tools/engine_run.cpp)
target_link_libraries(engine_run PRIVATE eng_backend eng_generate eng_prof)

add_executable(quality tools/quality.cpp)
target_include_directories(quality PRIVATE src)
target_link_libraries(quality PRIVATE eng_backend eng_tok eng_approx)

add_executable(backend_budget_test tests/test_budget.cpp)
target_link_libraries(backend_budget_test PRIVATE eng_backend)
add_test(NAME backend_budget COMMAND backend_budget_test)
