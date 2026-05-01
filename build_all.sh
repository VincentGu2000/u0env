#!/bin/bash
set -e

# >>> conda initialize >>>
eval "$(conda shell.bash hook)"
# <<< conda initialize <<<

ENV_NAME="ros_env"
conda activate "${ENV_NAME}"

# 1. Build and install Stonefish
echo "=== Building and installing Stonefish ==="
mkdir -p build/stonefish_build
cd build/stonefish_build
cmake ../../Stonefish -DCMAKE_INSTALL_PREFIX=../stonefish_install
make -j
make install
cd ../..

# 2. Build my simulation project
echo "=== Building MySimProject ==="
mkdir -p build/mysim_build
cd build/mysim_build
cmake ../../cpp_env -DCMAKE_PREFIX_PATH=$(realpath ../stonefish_install)
make -j
cd ../..

# 3. Build ROS1 packages
echo "=== Building Stonefish ROS package ==="
cd ros_ws/
rm -rf build devel
# Add Stonefish installation directory to CMAKE_PREFIX_PATH
export CMAKE_PREFIX_PATH=$(realpath ../build/stonefish_install):$CMAKE_PREFIX_PATH
catkin_make -DCMAKE_POLICY_VERSION_MINIMUM=3.5
source devel/setup.bash
