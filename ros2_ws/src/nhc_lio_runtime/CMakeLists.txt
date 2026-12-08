cmake_minimum_required(VERSION 3.8)
project(nhc_lio_runtime)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(nhc_lio_interfaces REQUIRED)

add_executable(nhc_runtime_node src/nhc_runtime_node.cpp)
ament_target_dependencies(nhc_runtime_node
  rclcpp
  std_msgs
  sensor_msgs
  nav_msgs
  nhc_lio_interfaces
)

install(TARGETS nhc_runtime_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}/
)

ament_package()
