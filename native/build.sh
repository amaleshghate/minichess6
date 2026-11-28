#!/bin/bash
# Build the native engine. Linux/macOS: ./build.sh   Windows exes (cross-compile with MinGW): ./build.sh windows
set -e
cd "$(dirname "$0")"
if [ "$1" = "windows" ]; then
  CXX=x86_64-w64-mingw32-g++-posix
  FLAGS="-O3 -fopenmp-simd -std=c++17 -static -static-libgcc -static-libstdc++"
  $CXX $FLAGS -o minichess6.exe minichess6.cpp
  $CXX $FLAGS -march=haswell -o minichess6-avx2.exe minichess6.cpp
else
  ${CXX:-g++} -O3 -march=native -fopenmp-simd -std=c++17 -pthread -o minichess6 minichess6.cpp
fi
