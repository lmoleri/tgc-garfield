# Standalone build for the TGC timing-resolution study. Independent of ../CMakeLists.txt
# (tgc_sim): building here never touches the existing tgc_sim build.
cmake_minimum_required(VERSION 3.20)
project(tgc_timing LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(GARF_HINT "${CMAKE_SOURCE_DIR}/../../../local/garfield")
list(PREPEND CMAKE_PREFIX_PATH "${GARF_HINT}")

find_package(ROOT REQUIRED COMPONENTS Core RIO Hist Tree)
find_package(Garfield CONFIG REQUIRED)

foreach(tgt make_gas_table tgc_timing electron_arrival)
  add_executable(${tgt} src/${tgt}.cc)
  target_include_directories(${tgt} PRIVATE ${CMAKE_SOURCE_DIR}/../third_party)
  target_link_libraries(${tgt} PRIVATE Garfield::Garfield ROOT::Core ROOT::RIO ROOT::Hist ROOT::Tree)
  target_compile_options(${tgt} PRIVATE -Wall -Wextra)
  set_target_properties(${tgt} PROPERTIES BUILD_RPATH "${GARF_HINT}/lib")
endforeach()
