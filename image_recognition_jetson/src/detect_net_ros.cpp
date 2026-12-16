#include "detect_net.hpp"

#include <cv_bridge/cv_bridge.hpp>
#include <image_recognition_interfaces/msg/recognition.hpp>
#include <image_recognition_interfaces/msg/recognitions.hpp>
#include <image_recognition_interfaces/srv/recognize.hpp>
#include <image_transport/image_transport.hpp>
#include <image_transport/subscriber.hpp>
#include <opencv2/core/hal/interface.h>
#include <opencv2/imgproc.hpp>
#include <rclcpp/executors.hpp>
#include <rclcpp/logger.hpp>
#include <rclcpp/logging.hpp>
#include <rclcpp/node.hpp>
#include <rclcpp/publisher.hpp>
#include <rclcpp/qos.hpp>
#include <rclcpp/service.hpp>
#include <rclcpp/subscription_options.hpp>
#include <rclcpp/utilities.hpp>
#include <rmw/types.h>
#include <sensor_msgs/msg/image.hpp>

#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
/// image_transport::create_subscription takes (rclcpp::Node*, ..., rmw_qos_profile_t) up to Jazzy and
/// (NodeInterfaces, ..., rclcpp::QoS) on Rolling. Detect the installed signature instead of the distro.
constexpr bool IMAGE_TRANSPORT_TAKES_RMW_QOS = std::is_invocable_v<decltype(&image_transport::create_subscription),
                                                                   rclcpp::Node*,
                                                                   std::string const&,
                                                                   image_transport::Subscriber::Callback const&,
                                                                   std::string const&,
                                                                   rmw_qos_profile_t,
                                                                   rclcpp::SubscriptionOptions>;

template <typename NodeT>
image_transport::Subscriber subscribeImage(NodeT& node,
                                           std::string const& topic,
                                           image_transport::Subscriber::Callback const& callback,
                                           std::string const& transport)
{
    auto const qos = rclcpp::SensorDataQoS().keep_last(10);
    if constexpr (IMAGE_TRANSPORT_TAKES_RMW_QOS)
    {
        return image_transport::create_subscription(&node, topic, callback, transport, qos.get_rmw_qos_profile());
    }
    else
    {
        return image_transport::create_subscription(node, topic, callback, transport, qos);
    }
}

using image_recognition_interfaces::msg::Recognition;
using image_recognition_interfaces::msg::Recognitions;
using image_recognition_interfaces::srv::Recognize;
using sensor_msgs::msg::Image;

class DetectNetNode : public rclcpp::Node
{
public:
    DetectNetNode() : Node("detect_net")
    {
        auto const prototxt_path = declare_parameter<std::string>("prototxt_path", "");
        auto const model_path = declare_parameter<std::string>("model_path", "");
        auto const mean_pixel = declare_parameter<double>("mean_pixel", 0.0);
        auto const threshold = declare_parameter<double>("threshold", 0.5);
        if (prototxt_path.empty() || model_path.empty())
        {
            throw std::invalid_argument("Set both the prototxt_path and model_path parameters");
        }

        detector_ = std::make_unique<DetectNet>(
            prototxt_path, model_path, static_cast<int>(mean_pixel), static_cast<float>(threshold));
        publisher_ = create_publisher<Recognitions>("recognitions", 1);
        auto const transport = declare_parameter<std::string>("image_transport", "raw");
        subscription_ = subscribeImage(
            *this, "image", [this](Image::ConstSharedPtr const& input) { publishRecognitions(*input); }, transport);
        service_ = create_service<Recognize>("recognize",
                                             [this](std::shared_ptr<Recognize::Request> const& request,
                                                    std::shared_ptr<Recognize::Response> const& response)
                                             { response->recognitions = processImage(request->image); });
    }

private:
    std::vector<Recognition> processImage(Image const& input)
    {
        auto const start = now();
        try
        {
            auto image = cv_bridge::toCvCopy(input, "bgr8")->image;
            image.convertTo(image, CV_32FC3);
            cv::cvtColor(image, image, cv::COLOR_BGR2RGBA);
            auto recognitions = detector_->processImage(image);
            RCLCPP_INFO(get_logger(), "processImage took %.3f seconds", (now() - start).seconds());
            return recognitions;
        }
        catch (std::exception const& error)
        {
            RCLCPP_ERROR(get_logger(), "Unable to process image: %s", error.what());
            return {};
        }
    }

    void publishRecognitions(Image const& image)
    {
        Recognitions result;
        result.header = image.header;
        result.recognitions = processImage(image);
        publisher_->publish(result);
    }

    std::unique_ptr<DetectNet> detector_;
    rclcpp::Publisher<Recognitions>::SharedPtr publisher_;
    image_transport::Subscriber subscription_;
    rclcpp::Service<Recognize>::SharedPtr service_;
};
} // namespace

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    int result = 0;
    try
    {
        rclcpp::spin(std::make_shared<DetectNetNode>());
    }
    catch (std::exception const& error)
    {
        RCLCPP_FATAL(rclcpp::get_logger("detect_net"), "%s", error.what());
        result = 1;
    }
    rclcpp::shutdown();
    return result;
}
