cmake_minimum_required(VERSION 3.8)
project(image_recognition_jetson)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Werror=all)
  add_compile_options(-Wextra -Werror=extra)
endif()

find_package(ament_cmake REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_recognition_interfaces REQUIRED)
find_package(image_transport REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(rclcpp REQUIRED)
find_package(rmw REQUIRED)
find_package(sensor_msgs REQUIRED)

find_package(jetson-utils QUIET)
find_package(jetson-inference QUIET)
if(jetson-inference_FOUND)
  find_package(CUDAToolkit REQUIRED)
  add_library(detect_net STATIC src/detect_net.cpp)
  target_link_libraries(detect_net PRIVATE jetson-inference CUDA::cudart)
else()
  message(STATUS "Jetson inference unavailable, building the mock detector")
  add_library(detect_net STATIC src/detect_net_mock.cpp)
endif()
target_link_libraries(detect_net PUBLIC
  ${image_recognition_interfaces_TARGETS}
  opencv_core
  opencv_imgproc
)

add_executable(detect_net_ros src/detect_net_ros.cpp)
target_link_libraries(detect_net_ros PRIVATE
  detect_net
  cv_bridge::cv_bridge
  image_transport::image_transport
  rclcpp::rclcpp
  rmw::rmw
  sensor_msgs::sensor_msgs__rosidl_typesupport_cpp
)

install(TARGETS detect_net_ros DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/install_jetson_inference.bash DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_clang_format REQUIRED)
  find_package(ament_cmake_clang_tidy REQUIRED)
  find_package(ament_cmake_lint_cmake REQUIRED)
  find_package(ament_cmake_xmllint REQUIRED)
  find_package(tue_lint_config REQUIRED)
  ament_clang_format(CONFIG_FILE ${tue_lint_config_DIR}/../config/.clang-format --clang-format-version=21)
  ament_clang_tidy(CONFIG_FILE ${tue_lint_config_DIR}/../config/.clang-tidy --clang-tidy-version=21
    ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_BINARY_DIR}/compile_commands.json)
  ament_lint_cmake(MAX_LINE_LENGTH 120)
  ament_xmllint(MAX_LINE_LENGTH 120)
endif()

ament_package()
