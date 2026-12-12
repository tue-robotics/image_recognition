cmake_minimum_required(VERSION 3.8)
project(image_recognition_pose_estimation)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME} PACKAGE_DIR src/${PROJECT_NAME})

install(PROGRAMS
  scripts/detect_poses
  scripts/pose_estimation_node
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()

  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(import_test test/test_import.py)
  ament_add_pytest_test(pose_preview test/test_pose_preview.py)
endif()

ament_package()
