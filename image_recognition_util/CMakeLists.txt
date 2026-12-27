cmake_minimum_required(VERSION 3.8)
project(image_recognition_util)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME} PACKAGE_DIR src/${PROJECT_NAME})

install(PROGRAMS
  scripts/publish_image_with_recognitions_overlay

  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(classification_score_matrix test/test_classification_score_matrix.py)
  ament_add_pytest_test(recognition_overlay test/test_recognition_overlay.py)
endif()

ament_package()
