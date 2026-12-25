#include "api.h"

#include <algorithm>
#include <exception>

#include "save.h"

struct slam_map {
    std::unique_ptr<slam::Slam> slam;
    int descriptor_size;
};

namespace {

slam::Features features_from(int size, int count, const float* pixels, const float* depths, const int8_t* descriptors) {
    slam::Features features;
    features.descriptor_size = size;
    for (int k = 0; k < count; k++) features.pixels.emplace_back(pixels[2 * k], pixels[2 * k + 1]);
    features.depths.assign(depths, depths + count);
    features.descriptors.assign(descriptors, descriptors + std::size_t(count) * size);
    return features;
}

double* write_pose(const slam::Pose& pose, double* to) {
    const auto& q = pose.turn;
    return std::copy_n(std::initializer_list<double>{q.w(), q.x(), q.y(), q.z(), pose.shift.x(), pose.shift.y(), pose.shift.z()}.begin(), 7, to);
}

}  // namespace

extern "C" {

slam_map* slam_open(const double camera[4], int width, int height, int descriptor_size, int least_likeness, int close_loops,
                    int adjust) {
    const slam::Camera eye{camera[0], camera[1], camera[2], camera[3], width, height};
    return new slam_map{std::make_unique<slam::Slam>(eye, slam::Settings{least_likeness, close_loops != 0, adjust != 0}),
                        descriptor_size};
}

void slam_close(slam_map* map) { delete map; }

int slam_track(slam_map* map, int count, const float* pixels, const float* depths, const int8_t* descriptors) {
    const auto state = map->slam->track(features_from(map->descriptor_size, count, pixels, depths, descriptors));
    return state == slam::State::Tracking;
}

void slam_finish(slam_map* map) { map->slam->finish(); }

int slam_locate(const slam_map* map, int count, const float* pixels, const float* depths, const int8_t* descriptors,
                double* pose, int* keyframe, float* matched, int room) {
    const auto location = map->slam->locate(features_from(map->descriptor_size, count, pixels, depths, descriptors));
    if (!location) return 0;
    write_pose(location->pose, pose);
    *keyframe = location->keyframe;
    const int fitting = static_cast<int>(location->matched.size());
    for (int k = 0; k < std::min(room, fitting); k++) {
        const auto& [pixel, place] = location->matched[k];
        *matched++ = pixel.x();
        *matched++ = pixel.y();
        for (int axis = 0; axis < 3; axis++) *matched++ = static_cast<float>(place[axis]);
    }
    return fitting;
}

int slam_frame_count(const slam_map* map) { return static_cast<int>(map->slam->trajectory().size()); }

void slam_trajectory(const slam_map* map, double* poses) {
    for (const slam::Pose& pose : map->slam->trajectory()) poses = write_pose(pose, poses);
}

int slam_keyframe_count(const slam_map* map) { return static_cast<int>(map->slam->map().keyframes.size()); }

void slam_keyframes(const slam_map* map, double* poses, int* frames) {
    for (const slam::Keyframe& keyframe : map->slam->map().keyframes) {
        poses = write_pose(keyframe.pose, poses);
        *frames++ = keyframe.frame;
    }
}

int slam_landmark_count(const slam_map* map) {
    const auto& landmarks = map->slam->map().landmarks;
    return static_cast<int>(std::count_if(landmarks.begin(), landmarks.end(), [](auto& l) { return !l.removed; }));
}

void slam_landmarks(const slam_map* map, float* places, int* times_seen) {
    for (const slam::Landmark& landmark : map->slam->map().landmarks) {
        if (landmark.removed) continue;
        for (int axis = 0; axis < 3; axis++) *places++ = static_cast<float>(landmark.place[axis]);
        *times_seen++ = static_cast<int>(landmark.seen_by.size());
    }
}

int slam_loop_count(const slam_map* map) { return map->slam->loops(); }

int slam_save(const slam_map* map, int most_features, uint8_t* bytes) {
    const auto saved = slam::save(*map->slam, most_features);
    if (bytes) std::copy(saved.begin(), saved.end(), bytes);
    return static_cast<int>(saved.size());
}

slam_map* slam_load(const uint8_t* bytes, int size) {
    try {
        auto slam = slam::load({bytes, bytes + size});
        const int descriptor_size = slam->map().keyframes.empty() ? 0 : slam->map().keyframes[0].features.descriptor_size;
        return new slam_map{std::move(slam), descriptor_size};
    } catch (const std::exception&) {
        return nullptr;
    }
}

}  // extern "C"
