# image_recognition_face_recognition

TO DO

Face recognition with use of Facenet (<https://github.com/timesler/facenet-pytorch/tree/master>)
Paper can be found: [paper](https://arxiv.org/pdf/1503.03832.pdf)

## Installation

See <https://github.com/tue-robotics/image_recognition>

Make sure you have installed **CUDA8**.

bash commends will be available when merged

## How-to

### Run Face Recognition Node

With a camera publishing to `/image_raw`, remap the node’s image subscription.

    ros2 run image_recognition_face_recognition face_recognition_node --ros-args -r image:=/image_raw

### ROS Node

Run the image_recognition_face_recognition node in one terminal:

    ros2 run image_recognition_face_recognition face_recognition_node

Run the rqt annotation client (<https://github.com/tue-robotics/image_recognition_rqt>)

    ros2 run image_recognition_rqt annotation_gui

Setup the service by clicking the gear wheel in the top-right corner. Select the `/annotate` services exposed by the face recognition node. Also don't forget to set-up your labels.

![Configuration](doc/config.png)

Now draw a rectangle around the face you would like to learn. The face recognizer will find the biggest face in the image and store a representation for this face.

![Annotate](doc/annotate.png)

Now select the label and you will see that the face recognition node stores the face (console output node):

    [INFO] [WallTime: 1478636380.407308] Succesfully learned face of 'rokus'

Learn as many faces as you want ..

Next step is starting the image_recognition_Rqt test gui (<https://github.com/tue-robotics/image_recognition_rqt>)

    ros2 run image_recognition_rqt test_gui

Again configure the service you want to call with the gear-wheel in the top-right corner of the screen. If everything is set-up, draw a rectangle in the image and ask the service for detections:

![Test](doc/test_face.png)

You will see that the result of the detection will prompt in a dialog combo box. Also the detections will be drawn on the image.

### Command line

Command line interface to test the detection / recognition based on an image:

    usage: get_face_recognition IMAGE [-d DB]

From the repository root, run the command on an example image:

    ros2 run image_recognition_face_recognition get_face_recognition image_recognition_face_recognition/doc/example.png

![Example](doc/example.png)
