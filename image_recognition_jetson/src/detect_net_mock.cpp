#include "detect_net.hpp"

#include <image_recognition_interfaces/msg/recognition.hpp>
#include <opencv2/core/mat.hpp>

#include <string>
#include <vector>

DetectNet::DetectNet(const std::string& /*prototxt_path*/,
                     const std::string& /*model_path*/,
                     int /*mean_pixel*/,
                     float /*threshold*/)
{
}

DetectNet::~DetectNet() = default;

// NOLINTNEXTLINE(readability-convert-member-functions-to-static): the real detector keeps state
std::vector<image_recognition_interfaces::msg::Recognition> DetectNet::processImage(const cv::Mat& /*cv_im*/)
{
    return {};
}
