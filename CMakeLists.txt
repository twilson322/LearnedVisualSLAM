cmake_minimum_required(VERSION 3.20)
project(learned_visual_slam CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Eigen3 3.4 REQUIRED NO_MODULE)
add_library(slam SHARED src/api.cpp src/map.cpp src/optimize.cpp src/save.cpp src/slam.cpp)
target_compile_options(slam PRIVATE -O3 -march=native -Wall -Wextra)
target_link_libraries(slam PRIVATE Eigen3::Eigen)
