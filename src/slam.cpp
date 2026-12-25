#include "slam.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <set>

namespace slam {
namespace {

constexpr int kLeastFitting = 20;    // landmarks that have to agree before a pose is trusted
constexpr int kNear = 12;            // keyframes that belong to the neighborhood of another one
constexpr int kAll = std::numeric_limits<int>::max();
constexpr double kFarthest = 8.0;    // m, depths beyond this are too rough to start a landmark

std::vector<Match> features_with(const std::vector<Match>& matches, const std::vector<int>& landmarks) {
    std::vector<Match> kept;
    std::copy_if(matches.begin(), matches.end(), std::back_inserter(kept),
                 [&](const Match& match) { return landmarks[match.second] >= 0; });
    return kept;
}

}  // namespace

std::vector<int> Slam::landmarks_nearby() const {
    std::vector<int> keyframes = {reference_};
    for (const auto& [other, shared] : map_.neighbors(reference_, 15)) {
        if (static_cast<int>(keyframes.size()) > kNear) break;
        keyframes.push_back(other);
    }
    std::set<int> landmarks;
    for (int keyframe : keyframes)
        for (int landmark : map_.keyframes[keyframe].landmarks)
            if (landmark >= 0) landmarks.insert(landmark);
    return {landmarks.begin(), landmarks.end()};
}

std::vector<Sighting> Slam::sightings_of(const Features& features, const std::vector<int>& found) const {
    std::vector<Sighting> sightings;
    for (int k = 0; k < features.count(); k++)
        if (found[k] >= 0)
            sightings.push_back({map_.landmarks[found[k]].place, features.pixels[k].cast<double>(), features.depths[k]});
    return sightings;
}

namespace {

/* Takes away the landmarks of the features that did not fit. */
void drop(std::vector<int>& found, const std::vector<bool>& fits) {
    std::size_t k = 0;
    for (int& landmark : found)
        if (landmark >= 0 && !fits[k++]) landmark = -1;
}

}  // namespace

/* Looks for each landmark near the place where it should be, and improves the pose with what it finds. */
int Slam::match_nearby(const std::vector<int>& landmarks, const Features& features, const Grid& grid, double radius,
                       Pose& pose, std::vector<int>& found) const {
    constexpr double kBestShare = 0.94;  // the second best has to be less alike than this share of the best
    found.assign(features.count(), -1);
    std::vector<int> likeness_of(features.count(), 0);
    for (int landmark : landmarks) {
        const Vector3d p = pose * map_.landmarks[landmark].place;
        if (p.z() < 0.05) continue;
        const Vector2d pixel = camera_.project(p);
        if (!camera_.sees(pixel)) continue;
        int best = -1, most = settings_.least_likeness, second = 0;
        grid.near(pixel, radius, [&](int feature) {
            const int alike = likeness(map_.landmarks[landmark].descriptor.data(), features.descriptor(feature), features.descriptor_size);
            if (alike > most) {
                second = most;
                most = alike;
                best = feature;
            } else if (alike > second) second = alike;
        });
        if (best < 0 || second > kBestShare * most || most <= likeness_of[best]) continue;
        likeness_of[best] = most;
        found[best] = landmark;
    }
    std::vector<bool> fits;
    const int fitting = refine_pose(camera_, sightings_of(features, found), pose, fits);
    drop(found, fits);
    return fitting;
}

/* Compares a picture with one keyframe, without a guess of the pose. */
int Slam::match_keyframe(int keyframe, const Features& features, Pose& pose, std::vector<int>& found) const {
    const Keyframe& known = map_.keyframes[keyframe];
    found.assign(features.count(), -1);
    for (const Match& match : features_with(match_all(features, known.features, settings_.least_likeness, kAll), known.landmarks))
        found[match.first] = known.landmarks[match.second];
    pose = known.pose;
    std::vector<bool> fits;
    const int fitting = find_pose(camera_, sightings_of(features, found), pose, fits);
    if (fits.empty()) return 0;
    drop(found, fits);
    return fitting;
}

State Slam::track(Features features) {
    constexpr double kWide = 24.0, kNarrow = 8.0;  // pixels around the place where a landmark should be
    std::vector<int> found(features.count(), -1);
    if (state_ == State::Starting) {
        add_keyframe(std::move(features), found);
        state_ = State::Tracking;
        placed_.push_back({0, {}});
        frame_++;
        return state_;
    }

    const Grid grid(features, camera_);
    Pose pose = motion_ * pose_;
    int fitting = 0;
    if (state_ == State::Tracking) {
        fitting = match_nearby(landmarks_nearby(), features, grid, kWide, pose, found);
        if (fitting < kLeastFitting) fitting = match_keyframe(reference_, features, pose, found);
    }
    if (fitting < kLeastFitting) {
        if (const auto location = locate(features)) {
            pose = location->pose;
            reference_ = location->keyframe;
            fitting = location->fitting;
        }
    }
    if (fitting >= kLeastFitting) {
        Pose better = pose;
        std::vector<int> more;
        const int count = match_nearby(landmarks_nearby(), features, grid, kNarrow, better, more);
        if (count >= fitting) {
            pose = better;
            found = more;
            fitting = count;
        }
    }

    const bool was_tracking = state_ == State::Tracking;
    state_ = fitting >= kLeastFitting ? State::Tracking : State::Lost;
    if (state_ == State::Lost) {
        placed_.push_back(placed_.back());
        motion_ = {};
        frame_++;
        return state_;
    }
    motion_ = was_tracking ? pose * pose_.inverse() : Pose{};
    pose_ = pose;
    if (needs_keyframe(fitting)) add_keyframe(std::move(features), found);
    placed_.push_back({reference_, pose_ * map_.keyframes[reference_].pose.inverse()});
    frame_++;
    return state_;
}

bool Slam::needs_keyframe(int fitting) const {
    constexpr double kFar = 0.15, kTurned = 0.22;  // m and rad
    constexpr double kFew = 0.55;                  // of the steady landmarks of the reference
    constexpr int kThin = 100;                     // landmarks, below this tracking is about to fail
    const Keyframe& reference = map_.keyframes[reference_];
    const Vector6d moved = pose_.difference(reference.pose);
    const auto steady = std::count_if(reference.landmarks.begin(), reference.landmarks.end(),
                                      [&](int l) { return l >= 0 && map_.landmarks[l].seen_by.size() >= 2; });
    return moved.head<3>().norm() > kFar || moved.tail<3>().norm() > kTurned || fitting < kThin ||
           fitting < kFew * static_cast<double>(steady);
}

void Slam::add_keyframe(Features features, const std::vector<int>& found) {
    const int number = static_cast<int>(map_.keyframes.size());
    map_.keyframes.push_back({pose_, std::move(features), {}, frame_});
    Keyframe& keyframe = map_.keyframes.back();
    keyframe.landmarks.assign(keyframe.features.count(), -1);
    for (int k = 0; k < keyframe.features.count(); k++)
        if (found[k] >= 0 && !map_.landmarks[found[k]].removed && !map_.landmarks[found[k]].seen_by.contains(number))
            map_.connect(number, k, found[k]);
    const Pose to_world = pose_.inverse();
    const Features& seen = keyframe.features;
    for (int k = 0; k < seen.count(); k++) {
        if (keyframe.landmarks[k] >= 0 || seen.depths[k] <= 0 || seen.depths[k] > kFarthest) continue;
        const Vector3d place = to_world * camera_.lift(seen.pixels[k].x(), seen.pixels[k].y(), seen.depths[k]);
        const std::int8_t* descriptor = seen.descriptor(k);
        map_.landmarks.push_back({place, {descriptor, descriptor + seen.descriptor_size}, {}, number, false});
        map_.connect(number, k, static_cast<int>(map_.landmarks.size()) - 1);
    }
    reference_ = number;
    forget_unsteady();
    if (settings_.close_loops && close_loop(number)) {
        pose_ = map_.keyframes[number].pose;
        return;
    }
    if (settings_.adjust && number > 0) {
        constexpr int kWindow = 7;
        std::vector<int> window = {number};
        for (const auto& [other, shared] : map_.neighbors(number, 15))
            if (static_cast<int>(window.size()) < kWindow && other > 0) window.push_back(other);
        adjust(camera_, map_, window, 6);
        pose_ = map_.keyframes[number].pose;
    }
}

/* A landmark that no later keyframe has found again was probably noise. */
void Slam::forget_unsteady() {
    constexpr int kPatience = 3;  // keyframes
    const int newest = static_cast<int>(map_.keyframes.size()) - 1;
    for (std::size_t l = map_.landmarks.size(); l-- > 0;) {
        Landmark& landmark = map_.landmarks[l];
        if (landmark.made_by < newest - kPatience) break;
        if (landmark.removed || landmark.made_by != newest - kPatience || landmark.seen_by.size() >= 2) continue;
        const auto sightings = landmark.seen_by;
        for (const auto& [keyframe, feature] : sightings) map_.disconnect(keyframe, feature);
    }
}

std::optional<Location> Slam::locate(const Features& features) const {
    constexpr int kStrongest = 250;  // features for the first, quick comparison
    constexpr int kCandidates = 5;
    std::vector<std::pair<int, int>> scores;
    for (int k = 0; k < static_cast<int>(map_.keyframes.size()); k++) {
        const auto matches = match_all(features, map_.keyframes[k].features, settings_.least_likeness, kStrongest);
        scores.emplace_back(static_cast<int>(matches.size()), k);
    }
    const std::size_t few = std::min<std::size_t>(kCandidates, scores.size());
    std::partial_sort(scores.begin(), scores.begin() + static_cast<long>(few), scores.end(), std::greater<>());
    Location best;
    for (std::size_t c = 0; c < few; c++) {
        Pose pose;
        std::vector<int> found;
        const int fitting = match_keyframe(scores[c].second, features, pose, found);
        if (fitting <= best.fitting) continue;
        best = {pose, fitting, scores[c].second, {}};
        for (int k = 0; k < features.count(); k++)
            if (found[k] >= 0) best.matched.emplace_back(features.pixels[k], map_.landmarks[found[k]].place);
    }
    if (best.fitting < kLeastFitting) return std::nullopt;
    return best;
}

/* Has the camera been here before? If an old keyframe shows the same place, the error since then becomes visible. */
bool Slam::close_loop(int number) {
    constexpr int kLongAgo = 20, kRest = 8;  // keyframes
    constexpr int kStrongest = 300, kLeastMatches = 30, kCandidates = 3, kLeastLoop = 45;
    if (number < kLongAgo || number - last_loop_ < kRest) return false;
    std::set<int> known = {number};
    for (const auto& [other, shared] : map_.neighbors(number, 1)) known.insert(other);
    const Features& features = map_.keyframes[number].features;
    std::vector<std::pair<int, int>> scores;
    for (int k = 0; k <= number - kLongAgo; k++) {
        if (known.contains(k)) continue;
        const int count = static_cast<int>(match_all(features, map_.keyframes[k].features, settings_.least_likeness, kStrongest).size());
        if (count >= kLeastMatches) scores.emplace_back(count, k);
    }
    std::sort(scores.begin(), scores.end(), std::greater<>());
    for (std::size_t c = 0; c < std::min<std::size_t>(kCandidates, scores.size()); c++) {
        Pose pose = map_.keyframes[number].pose;
        std::vector<int> found;
        if (match_keyframe(scores[c].second, features, pose, found) < kLeastLoop) continue;
        correct(number, scores[c].second, pose, found);
        last_loop_ = number;
        loops_++;
        return true;
    }
    return false;
}

void Slam::correct(int number, int old_keyframe, const Pose& pose, const std::vector<int>& found) {
    constexpr int kLeastShared = 30, kRelaxRounds = 15, kAdjustRounds = 8;
    std::vector<Pose> before;
    for (const Keyframe& keyframe : map_.keyframes) before.push_back(keyframe.pose);
    std::vector<Link> links;
    for (int k = 1; k <= number; k++) {
        links.push_back({k - 1, k, before[k] * before[k - 1].inverse()});
        for (const auto& [other, shared] : map_.neighbors(k, kLeastShared))
            if (other < k - 1) links.push_back({other, k, before[k] * before[other].inverse()});
    }
    links.push_back({old_keyframe, number, pose * before[old_keyframe].inverse(), 10.0});
    std::vector<Pose> after = before;
    relax(after, links, kRelaxRounds);
    for (Landmark& landmark : map_.landmarks)
        if (!landmark.removed) landmark.place = after[landmark.made_by].inverse() * (before[landmark.made_by] * landmark.place);
    for (int k = 0; k <= number; k++) map_.keyframes[k].pose = after[k];

    for (int k = 0; k < static_cast<int>(found.size()); k++) {
        if (found[k] < 0 || map_.landmarks[found[k]].removed) continue;
        const int newer = map_.keyframes[number].landmarks[k];
        if (newer >= 0) map_.merge(newer, found[k]);
        else if (!map_.landmarks[found[k]].seen_by.contains(number)) map_.connect(number, k, found[k]);
    }
    if (!settings_.adjust) return;
    std::vector<int> all(map_.keyframes.size());
    std::iota(all.begin(), all.end(), 0);
    adjust(camera_, map_, all, kAdjustRounds);
}

void Slam::finish() {
    constexpr int kRounds = 15, kPasses = 2;
    if (!settings_.adjust || map_.keyframes.size() < 2) return;
    std::vector<int> all(map_.keyframes.size());
    std::iota(all.begin(), all.end(), 0);
    for (int pass = 0; pass < kPasses; pass++) adjust(camera_, map_, all, kRounds);
}

std::vector<Pose> Slam::trajectory() const {
    std::vector<Pose> poses;
    for (const Placed& placed : placed_) poses.push_back(placed.from_keyframe * map_.keyframes[placed.keyframe].pose);
    return poses;
}

}  // namespace slam
