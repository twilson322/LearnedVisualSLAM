#pragma once

#include <optional>
#include <vector>

#include "map.h"
#include "optimize.h"

namespace slam {

struct Settings {
    int least_likeness = 0;  // of two descriptors that may show the same thing
    bool close_loops = true;
    bool adjust = true;  // moves keyframes and landmarks after they are made
};

enum class State { Starting, Tracking, Lost };

struct Location {
    Pose pose;
    int fitting = 0;  // landmarks that agree with it
    int keyframe = -1;  // the most similar one
    std::vector<std::pair<Eigen::Vector2f, Vector3d>> matched;  // pixels and landmarks
};

/* Finds out where a camera is and what is around it, from one picture to the next. */
class Slam {
public:
    Slam(const Camera& camera, const Settings& settings) : camera_(camera), settings_(settings) {}
    /* Starts lost, in a map that was made before. */
    Slam(const Camera& camera, const Settings& settings, Map map)
        : camera_(camera), settings_(settings), map_(std::move(map)), state_(State::Lost) {}

    /* Takes the next picture and gives the pose of the camera. */
    State track(Features features);

    /* Finds a picture in the map without knowing anything about where it is from. */
    std::optional<Location> locate(const Features& features) const;

    /* Adjusts the whole map once more. For the end of a recording. */
    void finish();

    /* The pose of every picture so far, with everything that was learned later. */
    std::vector<Pose> trajectory() const;

    const Map& map() const { return map_; }
    const Camera& camera() const { return camera_; }
    const Settings& settings() const { return settings_; }
    int loops() const { return loops_; }

private:
    /* A picture remembers its place next to a keyframe, so that it moves when the keyframe is corrected. */
    struct Placed {
        int keyframe;
        Pose from_keyframe;
    };

    std::vector<int> landmarks_nearby() const;
    int match_nearby(const std::vector<int>& landmarks, const Features& features, const Grid& grid, double radius,
                     Pose& pose, std::vector<int>& found) const;
    int match_keyframe(int keyframe, const Features& features, Pose& pose, std::vector<int>& found) const;
    std::vector<Sighting> sightings_of(const Features& features, const std::vector<int>& found) const;
    bool needs_keyframe(int fitting) const;
    void add_keyframe(Features features, const std::vector<int>& found);
    void forget_unsteady();
    bool close_loop(int keyframe);
    void correct(int keyframe, int old_keyframe, const Pose& pose, const std::vector<int>& found);

    Camera camera_;
    Settings settings_;
    Map map_;
    State state_ = State::Starting;
    Pose pose_, motion_;
    int reference_ = 0;
    int frame_ = 0;
    int loops_ = 0;
    int last_loop_ = -1000;
    std::vector<Placed> placed_;
};

}  // namespace slam
