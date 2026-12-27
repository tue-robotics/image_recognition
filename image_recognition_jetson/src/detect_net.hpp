#pragma once

#include <image_recognition_interfaces/msg/recognition.hpp>
#include <opencv2/core/mat.hpp>

#include <string>
#include <vector>

class DetectNet
{
public:
    DetectNet(const std::string& prototxt_path, const std::string& model_path, int mean_pixel, float threshold);

    // NOLINTNEXTLINE(performance-trivially-destructible): only trivial in the mock build
    ~DetectNet();

    DetectNet(const DetectNet&) = delete;
    DetectNet& operator=(const DetectNet&) = delete;
    DetectNet(DetectNet&&) = delete;
    DetectNet& operator=(DetectNet&&) = delete;

    std::vector<image_recognition_interfaces::msg::Recognition> processImage(const cv::Mat& cv_im);
};
