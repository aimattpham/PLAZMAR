cmake_minimum_required(VERSION 3.20)
project(AetherDAW VERSION 1.0.0 LANGUAGES C CXX OBJC OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(APPLE)
    set(CMAKE_OSX_ARCHITECTURES "arm64")
    add_compile_options(-Wall -Wextra -Wno-unused-parameter -O2)
endif()

# Locate preinstalled Homebrew libraries cleanly
find_package(PkgConfig REQUIRED)
pkg_check_modules(SNDFILE REQUIRED sndfile)

set(ENGINE_SOURCES
    domain/musical_time.cpp
    domain/model_registry.cpp
    domain/intent_schema.cpp
    domain/project_store.cpp
    engine/core/meters.cpp
    engine/core/audio_io.cpp
    engine/core/recorder.cpp
    engine/core/transport.cpp
    engine/core/audio_graph.cpp
    engine/core/hal_macos.mm
    engine/instruments/poly_synth.cpp
    engine/instruments/morph_orb.cpp
    engine/instruments/drum_pocket.cpp
    engine/effects/dsp_blocks.cpp
    engine/effects/custom_graph.cpp
)

add_library(aether_engine STATIC ${ENGINE_SOURCES})
target_include_directories(aether_engine PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${SNDFILE_INCLUDE_DIRS}
)
target_link_directories(aether_engine PUBLIC ${SNDFILE_LIBRARY_DIRS})
target_link_libraries(aether_engine PUBLIC
    ${SNDFILE_LIBRARIES}
    sqlite3
    "-framework CoreAudio"
    "-framework AudioToolbox"
    "-framework CoreMIDI"
    "-framework Accelerate"
    "-framework Foundation"
)

# Out-of-process Plugin Scanner (AU / VST3 arch / CLAP)
add_executable(aether_plugin_scanner host/plugin_scanner.mm)
target_include_directories(aether_plugin_scanner PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(aether_plugin_scanner PRIVATE
    "-framework AudioToolbox"
    "-framework Foundation"
)

# Isolated Plugin Worker (POSIX shared memory)
add_executable(aether_plugin_worker host/plugin_worker.mm)
target_include_directories(aether_plugin_worker PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Headless CLI engine tool (calibration, prompt-to-sound, inventory, offline render)
add_executable(aether_cli app/aether_cli.cpp)
target_link_libraries(aether_cli PRIVATE aether_engine)

# Tests: Gates 0-2, Gates 3-6, Endurance 30-min benchmark
add_executable(test_gates_0_to_2 tests/test_gates_0_to_2.cpp)
target_link_libraries(test_gates_0_to_2 PRIVATE aether_engine)

add_executable(test_gates_3_to_6 tests/test_gates_3_to_6.cpp)
target_link_libraries(test_gates_3_to_6 PRIVATE aether_engine)

add_executable(test_endurance tests/test_endurance.cpp)
target_link_libraries(test_endurance PRIVATE aether_engine)

# Native macOS App Shell (NSApplication + WKWebView wired to in-process C++20 engine)
add_executable(aether_app app/macos_main.mm)
target_link_libraries(aether_app PRIVATE
    aether_engine
    "-framework Cocoa"
    "-framework WebKit"
)
