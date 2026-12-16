# A downstream project that finds qodec through the vcpkg CMake package.
cmake_minimum_required(VERSION 3.20)
project(qodec_cmake_consumer LANGUAGES C CXX)

include(CTest)
find_package(qodec CONFIG REQUIRED)

if(NOT WIN32)
    # Linking the static library into a shared one checks that it is position-independent.
    add_library(consumer_module SHARED consumer_module.c)
else()
    add_library(consumer_module STATIC consumer_module.c)
endif()
target_link_libraries(consumer_module PRIVATE qodec::qodec)

# The same source, compiled as C++, checks the header's C++ compatibility.
configure_file(consumer.c consumer.cpp COPYONLY)
add_executable(consumer_c consumer.c)
add_executable(consumer_cxx "${CMAKE_CURRENT_BINARY_DIR}/consumer.cpp")
foreach(consumer IN ITEMS consumer_c consumer_cxx)
    target_include_directories(${consumer} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(${consumer} PRIVATE consumer_module qodec::qodec)
endforeach()
if(MSVC)
    set(warning_options /W4 /WX)
else()
    set(warning_options -Wall -Wextra -Werror -pedantic)
endif()
foreach(consumer IN ITEMS consumer_module consumer_c consumer_cxx)
    target_compile_options(${consumer} PRIVATE ${warning_options})
endforeach()
set_target_properties(consumer_c PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
set_target_properties(consumer_cxx PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)

set(qodec_example "${CMAKE_CURRENT_SOURCE_DIR}/../../../../examples/repetition3/repetition3.qodec.yaml")
add_test(NAME consumer-c
    COMMAND consumer_c "${qodec_example}" "${CMAKE_CURRENT_BINARY_DIR}/missing.qodec.yaml")
add_test(NAME consumer-cxx
    COMMAND consumer_cxx "${qodec_example}" "${CMAKE_CURRENT_BINARY_DIR}/missing.qodec.yaml")
