#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MAX_JOBS="${MAX_JOBS:-2}"
python setup.py build_ext --inplace
"${CXX:-c++}" -O3 -std=c++17 -shared -fPIC -I. geotransformer/extensions/bounded_radius.cpp -o geotransformer/bounded_radius.so
