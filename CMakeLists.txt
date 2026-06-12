# MIT License
#
# Copyright (c) 2026 Maximilian Behr
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

cmake_minimum_required(VERSION 3.23)
project(culme LANGUAGES C CUDA VERSION 1.0.0)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(CULME_BUILD_EXAMPLE "Build the culme example program" ON)
option(CULME_BUILD_BENCHMARK "Build the culme benchmark program" OFF)
option(CULME_BUILD_TESTS "Build the gtest unit tests" ON)
option(CULME_COVERAGE "Instrument the host code paths for gcov coverage" OFF)

# check cuda version
include(CheckLanguage)
check_language(CUDA)
if (CMAKE_CUDA_COMPILER_TOOLKIT_VERSION VERSION_GREATER_EQUAL "11.4.2")
    message(STATUS "CUDA version ${CMAKE_CUDA_COMPILER_TOOLKIT_VERSION} is supported.")
else()
    message(FATAL_ERROR "CUDA version ${CMAKE_CUDA_COMPILER_TOOLKIT_VERSION} is not supported. Please install CUDA version 11.4.2 or higher.")
endif()

find_package(CUDAToolkit REQUIRED)

# default to all supported architectures, can be overridden by the user via
# -DCMAKE_CUDA_ARCHITECTURES=... to speed up the build
if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES all)
endif()

# culme library
add_library(culme SHARED
    src/culme_gebatched.cu
    src/culme_gelyap.cu
    src/culme_geschur.cu
    src/culme_gesylv.cu
    src/culme_ggcsylv.cu
    src/culme_gglyap.cu
    src/culme_ggsylv.cu
    src/culme_residual.cu
    src/culme_schur.cu
    src/culme_sep.cu
    src/culme_riccati.cu
    src/culme_stream.cu
    src/culme_tgcsylv.cu
    src/culme_tgsylv.cu
    src/culme_trlyap.cu
    src/culme_trsylv.cu
)
set_target_properties(culme PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    PUBLIC_HEADER include/culme.h
)
target_link_libraries(culme PUBLIC CUDA::cublas CUDA::cusolver)
target_include_directories(culme PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_options(culme PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)

# coverage instrumentation of the host compiler passes (device code is not
# covered by gcov), evaluate with tests/coverage_report.sh
if (CULME_COVERAGE)
    target_compile_options(culme PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=--coverage>)
    # link against libgcov directly, -Xcompiler flags would leak into the
    # device link step which runs the plain host compiler
    target_link_libraries(culme PRIVATE gcov)
endif()

# install and export the package so that downstream projects can use
# find_package(culme) and link against culme::culme
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS culme
    EXPORT culmeTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(EXPORT culmeTargets
    FILE culmeTargets.cmake
    NAMESPACE culme::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/culme
)
configure_package_config_file(${CMAKE_CURRENT_SOURCE_DIR}/cmake/culmeConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/culmeConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/culme
)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/culmeConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/culmeConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/culmeConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/culme
)

# example
if (CULME_BUILD_EXAMPLE)
    add_executable(example_culme examples/example_culme.cu)
    target_link_libraries(example_culme PRIVATE culme)
    add_executable(example_culme_schur examples/example_culme_schur.cu)
    target_link_libraries(example_culme_schur PRIVATE culme CUDA::cublas)

    # ctest integration: the full suite, the Schur evaluation and two extra
    # runs that force the pivoted-LU fallback paths (no RBT, no Newton-Schulz)
    enable_testing()
    add_test(NAME culme.full COMMAND example_culme)
    add_test(NAME culme.schur COMMAND example_culme_schur)
    add_test(NAME culme.no_rbt COMMAND example_culme --quick)
    set_tests_properties(culme.no_rbt PROPERTIES ENVIRONMENT "CULME_NO_RBT=1")
    add_test(NAME culme.no_ns COMMAND example_culme --quick)
    set_tests_properties(culme.no_ns PROPERTIES ENVIRONMENT "CULME_NO_NS=1")
endif()

# benchmark
if (CULME_BUILD_BENCHMARK)
    add_executable(benchmark_culme benchmarks/benchmark_culme.cu)
    target_link_libraries(benchmark_culme PRIVATE culme)
endif()

# gtest unit tests of the internal numerical building blocks
# GTest is integrated via FetchContent: a vendored clone under
# thirdParty/googletest is preferred (offline friendly, e.g. created via
# git clone --branch v1.14.0 https://github.com/google/googletest thirdParty/googletest),
# otherwise an installed package is searched (FIND_PACKAGE_ARGS, hint with
# -DGTest_ROOT=<prefix>) and finally the sources are downloaded
if (CULME_BUILD_TESTS)
    enable_language(CXX)
    include(FetchContent)
    if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/thirdParty/googletest/CMakeLists.txt)
        set(FETCHCONTENT_SOURCE_DIR_GOOGLETEST ${CMAKE_CURRENT_SOURCE_DIR}/thirdParty/googletest)
        set(FETCHCONTENT_TRY_FIND_PACKAGE_MODE NEVER)
    endif()
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.14.0
        FIND_PACKAGE_ARGS NAMES GTest
    )
    FetchContent_MakeAvailable(googletest)

    enable_testing()
    add_executable(test_culme tests/test_internals.cu)
    target_include_directories(test_culme PRIVATE src)
    target_link_libraries(test_culme PRIVATE culme GTest::gtest_main CUDA::cublas CUDA::cusolver)
    set_target_properties(test_culme PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    add_test(NAME culme.unit COMMAND test_culme)
endif()
