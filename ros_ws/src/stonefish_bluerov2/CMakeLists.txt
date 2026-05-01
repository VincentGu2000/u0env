cmake_minimum_required(VERSION 3.10)
project(stonefish_bluerov2)

## 编译选项
add_compile_options(-Wall -Wextra -Wpedantic)

## 查找catkin依赖
find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
)

## catkin包配置
catkin_package(
  # INCLUDE_DIRS include
  # LIBRARIES stonefish_bluerov2
  CATKIN_DEPENDS roscpp rospy
)

## 包含头文件目录（如有C++代码）
# include_directories(
#   include
#   ${catkin_INCLUDE_DIRS}
# )

## C++节点编译（如有C++代码）
# add_executable(cpp_executable src/cpp_node.cpp)
# target_link_libraries(cpp_executable ${catkin_LIBRARIES})

## 安装Python脚本
catkin_install_python(PROGRAMS
  scripts/alpha5_state.py
  scripts/alpha5_controller.py
  scripts/alpha_ee_state.py
  scripts/bluerov2_controller.py
  scripts/pose_visualize.py
  scripts/ardusim_patch.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

## 安装launch、scenarios、data等资源文件
install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)
install(DIRECTORY scenarios/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/scenarios
)
install(DIRECTORY data/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/data
)