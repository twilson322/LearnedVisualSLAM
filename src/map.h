#pragma once

#include <cstdint>
#include <map>
#include <span>
#include <vector>

#include "geometry.h"

namespace slam {

/* The points of one picture. Descriptors are rows of small whole numbers, all of about the same length. */
struct Features {
    std::vector<Eigen::Vector2f> pixels;  // best first
    std::vector<float> depths;            // meters, 0 if unknown
    std::vector<std::int8_t> descriptors;
    int descriptor_size = 0;

    int count() const { return static_cast<int>(pixels.size()); }
    const std::int8_t* descriptor(int k) const { return descriptors.data() + std::size_t(k) * descriptor_size; }
};

struct Landmark {
    Vector3d place;
    std::vector<std::int8_t> descriptor;
    std::map<int, int> seen_by;  // keyframe and the number of the feature in it
    int made_by = 0;             // keyframe
    bool removed = false;
};

struct Keyframe {
    Pose pose;
    Features features;
    std::vector<int> landmarks;  // for each feature, -1 if there is none
    int frame = 0;
};

struct Map {
    std::vector<Keyframe> keyframes;
    std::vector<Landmark> landmarks;

    void connect(int keyframe, int feature, int landmark);
    void disconnect(int keyframe, int feature);
    /* Moves everything that saw `from` over to `to`. */
    void merge(int from, int to);
    /* The other keyframes that see the same landmarks, with how many they share, most first. */
    std::vector<std::pair<int, int>> neighbors(int keyframe, int least_shared) const;
};

/* How alike two descriptors are. */
int likeness(const std::int8_t* a, const std::int8_t* b, int size);

struct Match {
    int first, second, likeness;
};

/* Pairs where each feature is the best partner of the other one. Looks only at the first `most` features of each. */
std::vector<Match> match_all(const Features& first, const Features& second, int least_likeness, int most);

/* Features sorted into squares of the picture, to find those near a place. */
class Grid {
public:
    Grid(const Features& features, const Camera& camera);

    template <class Visit>
    void near(const Vector2d& pixel, double radius, Visit visit) const {
        const auto column = [&](double x) { return std::clamp(static_cast<int>(x / kCell), 0, columns_ - 1); };
        const auto row = [&](double y) { return std::clamp(static_cast<int>(y / kCell), 0, rows_ - 1); };
        for (int r = row(pixel.y() - radius); r <= row(pixel.y() + radius); r++)
            for (int c = column(pixel.x() - radius); c <= column(pixel.x() + radius); c++)
                for (int feature : cells_[std::size_t(r) * columns_ + c])
                    if ((features_.pixels[feature].cast<double>() - pixel).squaredNorm() < radius * radius) visit(feature);
    }

private:
    static constexpr int kCell = 20;  // pixels
    const Features& features_;
    int columns_, rows_;
    std::vector<std::vector<int>> cells_;
};

}  // namespace slam
