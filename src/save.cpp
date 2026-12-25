#include "save.h"

#include <cstring>
#include <stdexcept>

namespace slam {
namespace {

constexpr std::uint32_t kMagic = 0x314d4c53;  // "SLM1"

struct Writer {
    std::vector<std::uint8_t> bytes;

    template <class T>
    void operator()(const T& value) {
        const auto* from = reinterpret_cast<const std::uint8_t*>(&value);
        bytes.insert(bytes.end(), from, from + sizeof(T));
    }
};

struct Reader {
    const std::vector<std::uint8_t>& bytes;
    std::size_t at = 0;

    template <class T>
    T next() {
        T value;
        if (at + sizeof(T) > bytes.size()) throw std::runtime_error("the map ends too early");
        std::memcpy(&value, &bytes[at], sizeof(T));
        at += sizeof(T);
        return value;
    }
};

}  // namespace

std::vector<std::uint8_t> save(const Slam& slam, int most_features) {
    Writer write;
    const Map& map = slam.map();
    const int size = map.keyframes.empty() ? 0 : map.keyframes[0].features.descriptor_size;
    write(kMagic);
    write(slam.camera());
    write(slam.settings().least_likeness);
    write(size);
    write(static_cast<std::int32_t>(map.keyframes.size()));
    for (const Keyframe& keyframe : map.keyframes) {
        for (double number : {keyframe.pose.turn.w(), keyframe.pose.turn.x(), keyframe.pose.turn.y(), keyframe.pose.turn.z(),
                              keyframe.pose.shift.x(), keyframe.pose.shift.y(), keyframe.pose.shift.z()})
            write(static_cast<float>(number));
        std::vector<int> kept;
        for (int k = 0; k < keyframe.features.count() && static_cast<int>(kept.size()) < most_features; k++)
            if (keyframe.landmarks[k] >= 0) kept.push_back(k);
        write(static_cast<std::int32_t>(keyframe.frame));
        write(static_cast<std::int32_t>(kept.size()));
        for (int k : kept) {
            const Vector3d& place = map.landmarks[keyframe.landmarks[k]].place;
            for (int axis = 0; axis < 3; axis++) write(static_cast<float>(place[axis]));
            const std::int8_t* descriptor = keyframe.features.descriptor(k);
            write.bytes.insert(write.bytes.end(), descriptor, descriptor + size);
        }
    }
    return write.bytes;
}

std::unique_ptr<Slam> load(const std::vector<std::uint8_t>& bytes) {
    Reader read{bytes};
    if (read.next<std::uint32_t>() != kMagic) throw std::runtime_error("this is not a map");
    const auto camera = read.next<Camera>();
    Settings settings;
    settings.least_likeness = read.next<int>();
    const int size = read.next<int>();
    const int keyframes = read.next<std::int32_t>();
    if (size <= 0 || size > 1024 || keyframes < 0) throw std::runtime_error("the map is damaged");
    Map map;
    for (int number = 0; number < keyframes; number++) {
        float pose[7];
        for (float& value : pose) value = read.next<float>();
        Keyframe keyframe;
        keyframe.pose = {Eigen::Quaterniond(pose[0], pose[1], pose[2], pose[3]).normalized(), {pose[4], pose[5], pose[6]}};
        keyframe.frame = read.next<std::int32_t>();
        const int count = read.next<std::int32_t>();
        if (count < 0 || std::size_t(count) * (size + 12) > bytes.size()) throw std::runtime_error("the map is damaged");
        keyframe.features.descriptor_size = size;
        for (int k = 0; k < count; k++) {
            Landmark landmark;
            for (int axis = 0; axis < 3; axis++) landmark.place[axis] = read.next<float>();
            for (int d = 0; d < size; d++) keyframe.features.descriptors.push_back(read.next<std::int8_t>());
            const Vector3d seen = keyframe.pose * landmark.place;
            keyframe.features.pixels.push_back(camera.project(seen).cast<float>());
            keyframe.features.depths.push_back(static_cast<float>(seen.z()));
            keyframe.landmarks.push_back(static_cast<int>(map.landmarks.size()));
            landmark.made_by = number;
            landmark.seen_by[number] = k;
            map.landmarks.push_back(std::move(landmark));
        }
        map.keyframes.push_back(std::move(keyframe));
    }
    return std::make_unique<Slam>(camera, settings, std::move(map));
}

}  // namespace slam
