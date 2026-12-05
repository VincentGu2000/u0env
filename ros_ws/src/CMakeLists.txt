cmake_minimum_required(VERSION 3.5)
# toplevel CMakeLists.txt：定位 catkin 的 toplevel.cmake，不依赖机器绝对路径。
# 构建前需已激活 ros_env（conda activate ros_env），通过 CONDA_PREFIX 定位 catkin。
# 注意：cmake >= 4 时 catkin_make 仍需 -DCMAKE_POLICY_VERSION_MINIMUM=3.5（与历史构建一致）。
if(NOT DEFINED ENV{CONDA_PREFIX})
  message(FATAL_ERROR "未检测到 CONDA_PREFIX：请先 conda activate ros_env 再执行 catkin_make")
endif()
set(_catkin_toplevel "$ENV{CONDA_PREFIX}/share/catkin/cmake/toplevel.cmake")
if(NOT EXISTS "${_catkin_toplevel}")
  message(FATAL_ERROR "未找到 catkin toplevel: ${_catkin_toplevel}（确认 ros_env 内已安装 catkin）")
endif()
include("${_catkin_toplevel}")
