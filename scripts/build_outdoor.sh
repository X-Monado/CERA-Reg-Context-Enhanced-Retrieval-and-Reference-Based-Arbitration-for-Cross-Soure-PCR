#!/usr/bin/env bash
# Optional OpenMP acceleration for the radius graph. Run after scripts/build.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
"${CXX:-c++}" -O3 -std=c++17 -fopenmp -shared -fPIC -I. geotransformer/extensions/bounded_radius.cpp -o geotransformer/bounded_radius.so
