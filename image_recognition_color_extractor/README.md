# image_recognition_color_extractor

Package to extractor strongest colors from an image

## Installation

See https://github.com/tue-robotics/image_recognition for installation instructions.

## ROS Node (color_extractor_node)

```
ros2 run image_recognition_color_extractor color_extractor_node --ros-args -p total_colors:=3
```

Run the image_recognition_rqt test gui (https://github.com/tue-robotics/image_recognition_rqt)

    ros2 run image_recognition_rqt test_gui

Configure the service you want to call with the gear-wheel in the top-right corner of the screen. If everything is set-up, draw a rectangle in the image around the region you would like to extract the color from.

## Scripts

### Get colors from an image topic (get_colors_stream)

```bash
ros2 run image_recognition_color_extractor get_colors_stream --topic /image --service /extract_color
```

The client logs service responses for incoming images. It sends one request at
a time. If a request goes unanswered for 20 seconds, the client can send a new
request when another image arrives and the service is available.

### Get colors (get_colors)

Run this example from the repository root to get the dominant colors in an image.

```
ros2 run image_recognition_color_extractor get_colors image_recognition_color_extractor/doc/example.png
```

![Example](doc/example.png)

Output:

```
Colors: ['light blue']
```
