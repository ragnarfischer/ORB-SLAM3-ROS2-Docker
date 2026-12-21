/**
 * @file mono-imu-slam-node.cpp
 * @brief Implementation of the MonoImuSlamNode Wrapper class.
 */

#include "mono-imu-slam-node.hpp"

#include <cv_bridge/cv_bridge.hpp>
#include <opencv2/core/core.hpp>

namespace ORB_SLAM3_Wrapper
{
    using namespace WrapperTypeConversions;

    MonoImuSlamNode::MonoImuSlamNode(const std::string &strVocFile,
                                     const std::string &strSettingsFile,
                                     ORB_SLAM3::System::eSensor sensor)
        : SlamNodeBase("ORB_SLAM3_IMU_MONO_ROS2", strVocFile, strSettingsFile, sensor)
    {
        // Declare parameters (topic names)
        this->declare_parameter("image_topic_name", rclcpp::ParameterValue("camera/image_raw"));
        this->declare_parameter("imu_topic_name", rclcpp::ParameterValue("imu"));
        // Max. (wall) time an image waits for IMU samples up to its timestamp. Late samples would be discarded by ORB-SLAM3,
        // waiting longer adds latency to the published pose. Scale it with 1/rate when playing bags slower than real time.
        this->declare_parameter("imu_max_wait_ms", rclcpp::ParameterValue(15));
        // Best effort works with reliable and best effort publishers (e.g. PX4 via uXRCE-DDS). The large queue
        // (see below) is what prevents IMU samples from being dropped.
        this->declare_parameter("imu_qos_reliable", rclcpp::ParameterValue(false));
        imuMaxWait_ = std::chrono::milliseconds(this->get_parameter("imu_max_wait_ms").as_int());

        // Large images over UDP get lost with best effort (e.g. simulation via ros_gz_bridge), so use reliable there.
        // Must stay false if the camera driver publishes best effort: a reliable subscriber would not connect.
        this->declare_parameter("image_qos_reliable", rclcpp::ParameterValue(false));
        // Buffer for images while tracking is blocked (e.g. during IMU initialization). 30 = 1.5 s at 20 Hz.
        this->declare_parameter("image_queue_size", rclcpp::ParameterValue(30));

        // Image subscriber (frame callback)
        rclcpp::QoS imageQos(rclcpp::KeepLast(this->get_parameter("image_queue_size").as_int()));
        if (this->get_parameter("image_qos_reliable").as_bool())
            imageQos.reliable();
        else
            imageQos.best_effort();

        imageSub_ = this->create_subscription<sensor_msgs::msg::Image>(
            this->get_parameter("image_topic_name").as_string(),
            imageQos,
            std::bind(&MonoImuSlamNode::ImageCallback, this, std::placeholders::_1));

        odomPub_ = this->create_publisher<nav_msgs::msg::Odometry>("orb_slam3/odom_world", 10);

        // IMU subscriber in an independent callback group.
        imuCallbackGroup_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        rclcpp::SubscriptionOptions imuSubOptions;
        imuSubOptions.callback_group = imuCallbackGroup_;

        rclcpp::QoS imuQos(rclcpp::KeepLast(1000));
        if (this->get_parameter("imu_qos_reliable").as_bool())
            imuQos.reliable();
        else
            imuQos.best_effort();

        imuSub_ = this->create_subscription<sensor_msgs::msg::Imu>(
            this->get_parameter("imu_topic_name").as_string(),
            imuQos,
            std::bind(&MonoImuSlamNode::ImuCallback, this, std::placeholders::_1),
            imuSubOptions);

        RCLCPP_INFO(this->get_logger(), "Mono-IMU node started. Image: %s (%s, queue %ld) | IMU: %s | IMU max wait: %ld ms",
                    this->get_parameter("image_topic_name").as_string().c_str(),
                    this->get_parameter("image_qos_reliable").as_bool() ? "reliable" : "best effort",
                    this->get_parameter("image_queue_size").as_int(),
                    this->get_parameter("imu_topic_name").as_string().c_str(),
                    static_cast<long>(imuMaxWait_.count()));
    }

    MonoImuSlamNode::~MonoImuSlamNode()
    {
        imageSub_.reset();
        imuSub_.reset();
        RCLCPP_INFO(this->get_logger(), "Mono-IMU node stopped. Images: %ld, IMU wait timeouts: %ld | IMU samples: %ld, discarded (arrived too late): %ld",
                    numImages_, numImuWaitTimeouts_, numImuSamples_, numImuLate_);
    }

    void MonoImuSlamNode::ImuCallback(const sensor_msgs::msg::Imu::SharedPtr msgImu)
    {
        {
            std::lock_guard<std::mutex> lock(imuMutex_);
            const double t = stampToSec(msgImu->header.stamp);
            numImuSamples_++;
            // samples older than the last tracked image cannot be used anymore (ORB-SLAM3 discards them)
            if (t < lastImageStamp_ - 0.001)
            {
                numImuLate_++;
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                                     "IMU sample t=%.6f arrived after its image was tracked and is discarded (%ld so far). Consider increasing imu_max_wait_ms.",
                                     t, numImuLate_);
                return;
            }
            imuBuf_.push(msgImu);
            latestImuStamp_ = std::max(latestImuStamp_, t);
        }
        imuCv_.notify_one();
    }

    void MonoImuSlamNode::ImageCallback(const sensor_msgs::msg::Image::SharedPtr msgImg)
    {
        cv_bridge::CvImageConstPtr cvImg;
        try
        {
            cvImg = cv_bridge::toCvShare(msgImg);
        }
        catch (cv_bridge::Exception &e)
        {
            std::cerr << "cv_bridge exception (mono image)!" << std::endl;
            return;
        }

        const double tImg = stampToSec(msgImg->header.stamp);

        // Collect IMU measurements up to this image timestamp (Euroc-style: everything since last frame).
        std::vector<ORB_SLAM3::IMU::Point> vImuMeas;
        {
            std::unique_lock<std::mutex> lock(imuMutex_);
            numImages_++;
            // Wait (bounded) until the IMU has caught up with the image, so no samples up to tImg are missing.
            if (!imuCv_.wait_for(lock, imuMaxWait_, [&] { return latestImuStamp_ >= tImg; }))
            {
                numImuWaitTimeouts_++;
                RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                                     "IMU not up to date for image t=%.6f after %ld ms (latest IMU t=%.6f, %ld timeouts so far). Tracking anyway.",
                                     tImg, static_cast<long>(imuMaxWait_.count()), latestImuStamp_, numImuWaitTimeouts_);
            }
            while (!imuBuf_.empty() && stampToSec(imuBuf_.front()->header.stamp) <= tImg)
            {
                const double t = stampToSec(imuBuf_.front()->header.stamp);
                const cv::Point3f acc(
                    imuBuf_.front()->linear_acceleration.x,
                    imuBuf_.front()->linear_acceleration.y,
                    imuBuf_.front()->linear_acceleration.z);
                const cv::Point3f gyr(
                    imuBuf_.front()->angular_velocity.x,
                    imuBuf_.front()->angular_velocity.y,
                    imuBuf_.front()->angular_velocity.z);

                vImuMeas.push_back(ORB_SLAM3::IMU::Point(acc, gyr, t));
                imuBuf_.pop();
            }
            if (!vImuMeas.empty())
                lastImageStamp_ = tImg;
        }

        if (vImuMeas.empty())
        {
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                 "No IMU measurements available for image t=%.6f (waiting for IMU...)", tImg);
            return;
        }

        // Track monocular image with IMU measurements.
        auto Tcw = interface()->slam()->TrackMonocular(cvImg->image, tImg, vImuMeas);

        auto map = interface()->slam()->GetAtlas()->GetCurrentMap();
        const long mapId = static_cast<long>(map->GetId());
        const bool newMap = (mapId != last_map_id_);
        const bool bigChange = interface()->slam()->MapChanged();
        if (newMap || bigChange) map_epoch_++;
        last_map_id_ = mapId;

        // Process and publish on success.
        if (interface()->processTrackedPose(Tcw))
        {
            this->onTracked(msgImg->header);

            const Sophus::SE3f Twc = Tcw.inverse();
            const Eigen::Vector3f t = Twc.translation();
            const Eigen::Quaternionf q = Twc.unit_quaternion();

            nav_msgs::msg::Odometry odom;
            odom.header.stamp = msgImg->header.stamp;
            odom.header.frame_id = "orb_world_" + std::to_string(map_epoch_);
            odom.child_frame_id = "orb_camera";
            odom.pose.pose.position.x = t.x();
            odom.pose.pose.position.y = t.y();
            odom.pose.pose.position.z = t.z();
            odom.pose.pose.orientation.w = q.w();
            odom.pose.pose.orientation.x = q.x();
            odom.pose.pose.orientation.y = q.y();
            odom.pose.pose.orientation.z = q.z();
            odomPub_->publish(odom);
        }
    }
} // namespace ORB_SLAM3_Wrapper


