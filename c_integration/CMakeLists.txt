cmake_minimum_required(VERSION 3.16)
project(zapd_c_integration C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

# Locate prebuilt Blood libzapd library & auto-generated zapd.h (defaults to ../dist)
set(ZAPD_DIST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../dist" CACHE PATH "Path to ZapD dist/ containing zapd.h and libzapd")

add_library(zapd INTERFACE)
target_include_directories(zapd INTERFACE
    "${ZAPD_DIST_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

if(WIN32)
    target_link_libraries(zapd INTERFACE "${ZAPD_DIST_DIR}/zapd.lib")
elseif(APPLE)
    target_link_libraries(zapd INTERFACE "${ZAPD_DIST_DIR}/libzapd.dylib")
else()
    target_link_libraries(zapd INTERFACE "${ZAPD_DIST_DIR}/libzapd.so")
endif()

add_executable(test_c_abi test_c_abi.c)
target_link_libraries(test_c_abi PRIVATE zapd)

add_executable(test_cpp_plugin test_cpp_plugin.cpp)
target_link_libraries(test_cpp_plugin PRIVATE zapd)

enable_testing()
add_test(NAME zapd_c_abi_test COMMAND test_c_abi)
add_test(NAME zapd_cpp_plugin_test COMMAND test_cpp_plugin)
