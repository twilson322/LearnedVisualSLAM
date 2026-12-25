#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>

namespace slam {

using Eigen::Matrix3d, Eigen::Vector2d, Eigen::Vector3d;
using Vector6d = Eigen::Matrix<double, 6, 1>;
using Matrix6d = Eigen::Matrix<double, 6, 6>;

inline Matrix3d cross_matrix(const Vector3d& v) {
    Matrix3d m;
    m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
    return m;
}

inline Eigen::Quaterniond turn_by(const Vector3d& axis_angle) {
    const double angle = axis_angle.norm();
    if (angle < 1e-12) return Eigen::Quaterniond(1, axis_angle.x() / 2, axis_angle.y() / 2, axis_angle.z() / 2).normalized();
    return Eigen::Quaterniond(Eigen::AngleAxisd(angle, axis_angle / angle));
}

inline Vector3d axis_angle_of(const Eigen::Quaterniond& turn) {
    const Eigen::AngleAxisd both(turn);
    const double angle = both.angle() > EIGEN_PI ? both.angle() - 2 * EIGEN_PI : both.angle();
    return angle * both.axis();
}

/* Takes points of the world into a camera. */
struct Pose {
    Eigen::Quaterniond turn = Eigen::Quaterniond::Identity();
    Vector3d shift = Vector3d::Zero();

    Vector3d operator*(const Vector3d& point) const { return turn * point + shift; }
    Pose operator*(const Pose& first) const { return {(turn * first.turn).normalized(), turn * first.shift + shift}; }
    Pose inverse() const {
        const Eigen::Quaterniond back = turn.conjugate();
        return {back, -(back * shift)};
    }
    /* Moves the camera a little: the first three numbers shift it, and the last three turn it. */
    Pose nudged(const Vector6d& step) const {
        const Eigen::Quaterniond small = turn_by(step.tail<3>());
        return {(small * turn).normalized(), small * shift + step.head<3>()};
    }
    /* How far this is from another pose, in the same six numbers. */
    Vector6d difference(const Pose& other) const {
        const Pose between = *this * other.inverse();
        Vector6d numbers;
        numbers << between.shift, axis_angle_of(between.turn);
        return numbers;
    }
    Vector3d place() const { return -(turn.conjugate() * shift); }
};

struct Camera {
    double fx, fy, cx, cy;
    int width, height;

    Vector2d project(const Vector3d& p) const { return {fx * p.x() / p.z() + cx, fy * p.y() / p.z() + cy}; }
    Vector3d lift(double u, double v, double depth) const { return {(u - cx) / fx * depth, (v - cy) / fy * depth, depth}; }
    bool sees(const Vector2d& pixel) const { return pixel.x() >= 0 && pixel.y() >= 0 && pixel.x() < width && pixel.y() < height; }
};

}  // namespace slam
