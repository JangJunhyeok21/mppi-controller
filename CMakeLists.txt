cmake_minimum_required(VERSION 3.8)
project(mppi_controller)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O3)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ackermann_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(OpenMP REQUIRED)

# 라이브러리 생성 (CPU 구현)
add_library(mppi_lib
  src/mppi_core.cpp
)

# 헤더 경로 설정
target_include_directories(mppi_lib PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

# 실행 파일 생성
add_executable(mppi_node
  src/mppi_node.cpp
)

target_include_directories(mppi_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

ament_target_dependencies(mppi_node
  rclcpp
  ackermann_msgs
  nav_msgs
  visualization_msgs
  geometry_msgs
)

# 라이브러리 링크 (OpenMP)
target_link_libraries(mppi_node
  mppi_lib
  OpenMP::OpenMP_CXX
)

install(TARGETS mppi_node mppi_lib
  DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME})

ament_package()