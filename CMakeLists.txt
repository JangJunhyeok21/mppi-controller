cmake_minimum_required(VERSION 3.8)
project(mppi_controller)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O3) # O3 최적화 필수
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ackermann_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(OpenMP REQUIRED) # OpenMP 찾기

add_executable(mppi_node
  src/mppi_node.cpp
  src/mppi_core.cpp
)
target_include_directories(mppi_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

ament_target_dependencies(mppi_node
  rclcpp
  ackermann_msgs
  nav_msgs
  visualization_msgs
  geometry_msgs
)

target_link_libraries(mppi_node
  OpenMP::OpenMP_CXX # OpenMP 링크
)

install(TARGETS mppi_node
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME})

ament_package()