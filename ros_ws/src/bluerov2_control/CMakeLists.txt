cmake_minimum_required(VERSION 3.10)
project(bluerov2_control)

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
  # 手动控制脚本
  control/alpha_raw_control.py
  control/bluerov_control.py
  # 场景随机化脚本
  mapper/mapper_setup.py
  mapper/astar.py
  mapper/follow.py
  mapper/scan.py
  mapper/pick.py
  mapper/trans.py
  # 控制脚本
  planner/alpha_grasping.py
  planner/alpha_robotiq_grasping.py
  planner/blue_path_tracking.py
  planner/blue_ship_tracking.py
  planner/alpha_robotiq_transporting.py
  # 评估脚本
  planner/eval_grasping.py
  planner/eval_tracking.py
  planner/eval_transporting.py
  planner/eval_follow.py
  # 数据采集脚本
  scripts/vla_data_collector.py
  scripts/ros_gr00t_bridge.py
  scripts/alpha_bridge.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

## 安装launch、scenarios、data等资源文件
install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)
#install(DIRECTORY scenarios/
#  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/scenarios
#)
#install(DIRECTORY data/
#  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/data
#)