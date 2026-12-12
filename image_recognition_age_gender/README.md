# Age and gender estimation

Estimates age and gender from a cropped face image using an ONNX model.

## Installation

See https://github.com/tue-robotics/image_recognition for installation instructions.

## ROS Node (face_properties_node)

The node exposes the `get_face_properties` service.

```
ros2 run image_recognition_age_gender face_properties_node --ros-args -p weights_file_path:=/path/to/model
```

The ROS 2 node also accepts `image_size`, `use_gpu`, `save_images`, and
`save_images_folder` as node parameters. Use `-p save_images:=false` to turn
off writing processed face images to disk.

Run the image_recognition_rqt test gui (https://github.com/tue-robotics/image_recognition_rqt)

    ros2 run image_recognition_rqt test_gui

Configure the service you want to call with the gear-wheel in the top-right corner of the screen. If everything is set-up, draw a rectangle in the image around a face:

![Wide ResNet](doc/wide_resnet_test.png)

## Scripts

Run the example below from the repository root.

### Download model

Download the ONNX weights to the default model folder.

```
ros2 run image_recognition_age_gender download_model
```

### Get face properties (get_face_properties)

Get the classification result of an input image:

```
ros2 run image_recognition_age_gender get_face_properties image_recognition_age_gender/doc/face.png
```

![Example](doc/face.png)

Output:

    [(50.5418073660112, array([0.5845756 , 0.41542447], dtype=float32))]
