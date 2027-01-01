# eng_io: asynchronous unbuffered reads. No dependency on other modules.
find_package(Threads REQUIRED)
add_library(eng_io STATIC src/io.cpp include/eng/io/io.h)
target_include_directories(eng_io PUBLIC include)
target_compile_definitions(eng_io PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(eng_io PUBLIC Threads::Threads)

add_executable(io_tests tests/io_tests.cpp)
target_link_libraries(io_tests PRIVATE eng_io)
target_compile_definitions(io_tests PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
# The second directory only matters for the two-disk test; files are deleted by the test itself.
foreach(t data chunked priority promotion join cancel cancel_storm faults quota units shutdown close_file stress stats two_disks)
  add_test(NAME io_${t} COMMAND io_tests ${t} ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(io_${t} PROPERTIES TIMEOUT 300)
endforeach()

add_executable(io_bench bench/io_bench.cpp)
target_link_libraries(io_bench PRIVATE eng_io)
target_compile_definitions(io_bench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
