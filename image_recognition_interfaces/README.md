# image_recognition_interfaces

This package defines the ROS 2 messages and services shared by the image recognition packages.

## Migrating a ROS 1 consumer

Replace the `image_recognition_msgs` dependency with
`image_recognition_interfaces` in `package.xml` and your build configuration.
In Python, import messages and services from `image_recognition_interfaces.msg`
and `image_recognition_interfaces.srv`. In C++, use ROS 2 headers such as
`image_recognition_interfaces/srv/recognize.hpp` and types such as
`image_recognition_interfaces::srv::Recognize`. For an ament CMake target,
find the package with `find_package(image_recognition_interfaces REQUIRED)`
and link against
`image_recognition_interfaces::image_recognition_interfaces__rosidl_typesupport_cpp`.

Use the ROS 2 interface name when inspecting a service type.

```bash
ros2 interface show image_recognition_interfaces/srv/Recognize
```
