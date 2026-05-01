cmake_minimum_required(VERSION 3.10)
project(MySimProject)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS TRUE)

# Add Stonefish library
find_package(Stonefish REQUIRED)

# Set include directories (to support #include <core/...>)
include_directories(${CMAKE_PREFIX_PATH}/include/Stonefish)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# Add source files
add_executable(FishSim
    main.cpp
    MySimulationManager.cpp
)

# Set resource directory path
target_compile_definitions(FishSim PRIVATE DATA_DIR_PATH=\"${CMAKE_CURRENT_SOURCE_DIR}/data/\")

# Link Stonefish library
target_link_libraries(FishSim PRIVATE Stonefish::Stonefish)
