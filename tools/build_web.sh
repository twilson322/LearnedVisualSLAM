#!/bin/sh
# Builds the map maker for the browser. usage: tools/build_web.sh <folder>. It needs Emscripten.
set -e
exports=_malloc,_free,_slam_load,_slam_locate,_slam_keyframe_count,_slam_keyframes
em++ -std=c++20 -O3 -msimd128 -I "${EIGEN:-/usr/include/eigen3}" --no-entry -sSTANDALONE_WASM -sALLOW_MEMORY_GROWTH=1 \
    -sEXPORTED_FUNCTIONS=$exports src/api.cpp src/map.cpp src/optimize.cpp src/save.cpp src/slam.cpp -o "$1/slam.wasm"
