#include "optimize.h"

#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace slam {
namespace {

using Matrix36d = Eigen::Matrix<double, 3, 6>;

/* Depth cameras are sure about close things and unsure about far ones. In units of 1 / depth their error is about the same
   everywhere, so depths are compared as if a second camera sat this far to the side. */
constexpr double kSideways = 0.08;   // m
constexpr double kMostMiss = 2.8;    // pixels, three standard deviations
constexpr double kNearest = 0.05;    // m, nothing closer than this can be seen

struct Residual {
    Vector3d miss;  // pixels to the right, down and sideways
    Eigen::Matrix3d by_point;  // how the miss changes with the point in the camera
    double weight;
    bool possible;
};

double squared_miss(const Camera& camera, const Vector3d& p, const Sighting& s, Vector3d& miss) {
    const Vector2d pixel = camera.project(p);
    miss.head<2>() = pixel - s.pixel;
    miss.z() = s.depth > 0 ? camera.fx * kSideways * (1 / s.depth - 1 / p.z()) : 0.0;
    return miss.squaredNorm();
}

/* Large misses are most likely wrong matches, so their pull does not grow with their size. */
Residual residual_of(const Camera& camera, const Vector3d& p, const Sighting& s) {
    Residual r;
    r.possible = p.z() > kNearest;
    if (!r.possible) return r;
    const double size = std::sqrt(squared_miss(camera, p, s, r.miss));
    r.weight = size < kMostMiss ? 1.0 : kMostMiss / size;
    const double z = 1 / p.z();
    r.by_point << camera.fx * z, 0, -camera.fx * p.x() * z * z, 0, camera.fy * z, -camera.fy * p.y() * z * z, 0, 0,
        s.depth > 0 ? camera.fx * kSideways * z * z : 0.0;
    return r;
}

Matrix36d by_pose(const Residual& r, const Vector3d& p) {
    Matrix36d j;
    j.leftCols<3>() = r.by_point;
    j.rightCols<3>() = -r.by_point * cross_matrix(p);
    return j;
}

bool agrees(const Camera& camera, const Vector3d& p, const Sighting& s) {
    Vector3d miss;
    return p.z() > kNearest && squared_miss(camera, p, s, miss) < kMostMiss * kMostMiss;
}

}  // namespace

int refine_pose(const Camera& camera, const std::vector<Sighting>& sightings, Pose& pose, std::vector<bool>& fits) {
    constexpr int kPasses = 4, kRounds = 6;
    if (fits.size() != sightings.size()) fits.assign(sightings.size(), true);
    int count = 0;
    for (int pass = 0; pass < kPasses; pass++) {
        for (int round = 0; round < kRounds; round++) {
            Matrix6d h = 1e-6 * Matrix6d::Identity();
            Vector6d g = Vector6d::Zero();
            for (std::size_t k = 0; k < sightings.size(); k++) {
                if (!fits[k]) continue;
                const Vector3d p = pose * sightings[k].landmark;
                const Residual r = residual_of(camera, p, sightings[k]);
                if (!r.possible) continue;
                const Matrix36d j = by_pose(r, p);
                h.noalias() += r.weight * j.transpose() * j;
                g.noalias() += r.weight * j.transpose() * r.miss;
            }
            const Vector6d step = -h.ldlt().solve(g);
            pose = pose.nudged(step);
            if (step.norm() < 1e-6) break;
        }
        count = 0;
        for (std::size_t k = 0; k < sightings.size(); k++)
            count += fits[k] = agrees(camera, pose * sightings[k].landmark, sightings[k]);
        if (count < 6) return count;
    }
    return count;
}

namespace {

/* The pose that takes three points of the world to three points of the camera (Kabsch). */
Pose pose_from(const Eigen::Matrix3d& world, const Eigen::Matrix3d& seen) {
    const Vector3d middle = world.rowwise().mean(), middle_seen = seen.rowwise().mean();
    const Matrix3d mixed = (seen.colwise() - middle_seen) * (world.colwise() - middle).transpose();
    const Eigen::JacobiSVD<Matrix3d> svd(mixed, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Matrix3d keep_handed = Matrix3d::Identity();
    keep_handed(2, 2) = (svd.matrixU() * svd.matrixV().transpose()).determinant() < 0 ? -1 : 1;
    const Matrix3d turn = svd.matrixU() * keep_handed * svd.matrixV().transpose();
    return {Eigen::Quaterniond(turn), middle_seen - turn * middle};
}

}  // namespace

namespace {

/* The pose that puts three landmarks on their pixels, reached in a few steps from a pose nearby. */
Pose pose_near(const Camera& camera, const std::vector<Sighting>& sightings, const int (&chosen)[3], Pose pose) {
    constexpr int kSteps = 6;
    for (int round = 0; round < kSteps; round++) {
        Matrix6d h = 1e-3 * Matrix6d::Identity();
        Vector6d g = Vector6d::Zero();
        for (int k : chosen) {
            const Vector3d p = pose * sightings[k].landmark;
            const Residual r = residual_of(camera, p, sightings[k]);
            if (!r.possible) return pose;
            const Matrix36d j = by_pose(r, p);
            h.noalias() += j.transpose() * j;
            g.noalias() += j.transpose() * r.miss;
        }
        pose = pose.nudged(-h.ldlt().solve(g));
    }
    return pose;
}

int count_agreeing(const Camera& camera, const std::vector<Sighting>& sightings, const Pose& pose, double most_miss,
                   std::vector<bool>& agree) {
    int count = 0;
    agree.resize(sightings.size());
    for (std::size_t s = 0; s < sightings.size(); s++) {
        const Vector3d p = pose * sightings[s].landmark;
        Vector3d miss;
        agree[s] = p.z() > kNearest && squared_miss(camera, p, sightings[s], miss) < most_miss * most_miss;
        count += agree[s];
    }
    return count;
}

}  // namespace

int find_pose(const Camera& camera, const std::vector<Sighting>& sightings, Pose& pose, std::vector<bool>& fits) {
    constexpr int kMostTries = 500;
    constexpr double kMissForGuess = 3 * kMostMiss;  // a guess from three points is rough
    std::vector<int> usable;
    for (std::size_t k = 0; k < sightings.size(); k++)
        if (sightings[k].depth > 0) usable.push_back(static_cast<int>(k));
    const bool knows_depths = 2 * usable.size() > sightings.size();
    if (!knows_depths) {
        usable.resize(sightings.size());
        std::iota(usable.begin(), usable.end(), 0);
    }
    fits.assign(sightings.size(), false);
    if (usable.size() < 6) return 0;
    const Pose start = pose;
    std::mt19937 dice(1);
    std::uniform_int_distribution<std::size_t> pick(0, usable.size() - 1);
    std::vector<bool> agree;
    int best = 0, tries = kMostTries;
    for (int k = 0; k < tries; k++) {
        const int chosen[3] = {usable[pick(dice)], usable[pick(dice)], usable[pick(dice)]};
        if (chosen[0] == chosen[1] || chosen[1] == chosen[2] || chosen[0] == chosen[2]) continue;
        Pose guess;
        if (knows_depths) {
            Eigen::Matrix3d world, seen;
            for (int c = 0; c < 3; c++) {
                const Sighting& s = sightings[chosen[c]];
                world.col(c) = s.landmark;
                seen.col(c) = camera.lift(s.pixel.x(), s.pixel.y(), s.depth);
            }
            guess = pose_from(world, seen);
        } else {
            guess = pose_near(camera, sightings, chosen, start);
        }
        const int count = count_agreeing(camera, sightings, guess, kMissForGuess, agree);
        if (count <= best) continue;
        best = count;
        pose = guess;
        fits = agree;
        // Enough tries to pick three right matches with a chance of 99.9%.
        const double share = double(count) / double(sightings.size());
        const double enough = std::log(1e-3) / std::log(1 - std::pow(std::min(share, 0.99), 3));
        tries = std::min(tries, static_cast<int>(enough) + 1);
    }
    return best < 6 ? 0 : refine_pose(camera, sightings, pose, fits);
}

namespace {

struct Edge {
    int camera, landmark;  // places in the lists of the problem
    Sighting sighting;
};

/* The equations of a bundle adjustment. Each landmark only meets the cameras that see it, so the landmarks can be solved
   for one by one (Schur complement), and only the cameras need one large system. */
class Problem {
public:
    Problem(const Camera& camera, Map& map, const std::vector<int>& keyframes) : camera_(camera), map_(map) {
        std::map<int, int> camera_of, landmark_of;
        for (int keyframe : keyframes) camera_of.emplace(keyframe, static_cast<int>(camera_of.size()));
        free_ = static_cast<int>(camera_of.size());
        for (int keyframe : keyframes)
            for (int landmark : map.keyframes[keyframe].landmarks)
                if (landmark >= 0) landmark_of.emplace(landmark, static_cast<int>(landmark_of.size()));
        for (const auto& [landmark, place] : landmark_of)
            for (const auto& [keyframe, feature] : map.landmarks[landmark].seen_by) {
                const int number = camera_of.emplace(keyframe, static_cast<int>(camera_of.size())).first->second;
                const Features& features = map.keyframes[keyframe].features;
                edges_.push_back({number, place, {{}, features.pixels[feature].cast<double>(), features.depths[feature]}});
            }
        keyframes_.resize(camera_of.size());
        poses_.resize(camera_of.size());
        for (const auto& [keyframe, number] : camera_of) {
            keyframes_[number] = keyframe;
            poses_[number] = map.keyframes[keyframe].pose;
        }
        landmarks_.resize(landmark_of.size());
        places_.resize(landmark_of.size());
        for (const auto& [landmark, place] : landmark_of) {
            landmarks_[place] = landmark;
            places_[place] = map.landmarks[landmark].place;
        }
        // Without a fixed camera, the whole map could drift away.
        first_free_ = free_ == static_cast<int>(poses_.size()) ? 1 : 0;
    }

    void solve(int rounds) {
        double damping = 1e-4, now = cost(poses_, places_);
        for (int round = 0; round < rounds; round++) {
            build();
            bool better = false;
            for (int attempt = 0; attempt < 5 && !better; attempt++) {
                std::vector<Pose> poses = poses_;
                std::vector<Vector3d> places = places_;
                const double size = step(damping, poses, places);
                const double then = cost(poses, places);
                better = then < now;
                if (!better) {
                    damping *= 8;
                    continue;
                }
                const bool done = now - then < 1e-5 * now || size < 1e-7;
                now = then;
                poses_ = std::move(poses);
                places_ = std::move(places);
                damping = std::max(damping / 5, 1e-9);
                if (done) return;
            }
            if (!better) return;
        }
    }

    void write_back() {
        for (int c = 0; c < free_; c++) map_.keyframes[keyframes_[c]].pose = poses_[c];
        for (std::size_t l = 0; l < landmarks_.size(); l++) map_.landmarks[landmarks_[l]].place = places_[l];
        for (const Edge& edge : edges_) {
            if (agrees(camera_, poses_[edge.camera] * places_[edge.landmark], edge.sighting)) continue;
            const auto& seen_by = map_.landmarks[landmarks_[edge.landmark]].seen_by;
            const auto found = seen_by.find(keyframes_[edge.camera]);
            if (found != seen_by.end()) map_.disconnect(found->first, found->second);
        }
    }

private:
    using Matrix63d = Eigen::Matrix<double, 6, 3>;
    struct Meeting {
        int camera;
        Matrix63d block;
    };

    double cost(const std::vector<Pose>& poses, const std::vector<Vector3d>& places) const {
        double total = 0;
        for (const Edge& edge : edges_) {
            const Vector3d p = poses[edge.camera] * places[edge.landmark];
            Vector3d miss;
            const double squared = p.z() > kNearest ? squared_miss(camera_, p, edge.sighting, miss) : 1e4;
            const double size = std::sqrt(squared);
            total += size < kMostMiss ? squared / 2 : kMostMiss * (size - kMostMiss / 2);
        }
        return total;
    }

    void build() {
        camera_blocks_.assign(free_, Matrix6d::Zero());
        camera_pulls_.assign(free_, Vector6d::Zero());
        landmark_blocks_.assign(places_.size(), Matrix3d::Zero());
        landmark_pulls_.assign(places_.size(), Vector3d::Zero());
        meetings_.assign(places_.size(), {});
        for (const Edge& edge : edges_) {
            const Pose& pose = poses_[edge.camera];
            const Vector3d p = pose * places_[edge.landmark];
            const Residual r = residual_of(camera_, p, edge.sighting);
            if (!r.possible) continue;
            const Matrix3d by_place = r.by_point * pose.turn.toRotationMatrix();
            landmark_blocks_[edge.landmark].noalias() += r.weight * by_place.transpose() * by_place;
            landmark_pulls_[edge.landmark].noalias() += r.weight * by_place.transpose() * r.miss;
            if (edge.camera >= free_ || edge.camera < first_free_) continue;
            const Matrix36d j = by_pose(r, p);
            camera_blocks_[edge.camera].noalias() += r.weight * j.transpose() * j;
            camera_pulls_[edge.camera].noalias() += r.weight * j.transpose() * r.miss;
            meetings_[edge.landmark].push_back({edge.camera, r.weight * j.transpose() * by_place});
        }
    }

    /* Solves for one step, applies it and gives its size. */
    double step(double damping, std::vector<Pose>& poses, std::vector<Vector3d>& places) const {
        const int count = free_ - first_free_;
        Eigen::MatrixXd h = Eigen::MatrixXd::Zero(6 * count, 6 * count);
        Eigen::VectorXd g(6 * count);
        const auto place_of = [&](int camera) { return 6 * (camera - first_free_); };
        for (int c = first_free_; c < free_; c++) {
            Matrix6d block = camera_blocks_[c];
            block.diagonal() += damping * block.diagonal() + 1e-6 * Vector6d::Ones();
            h.block<6, 6>(place_of(c), place_of(c)) = block;
            g.segment<6>(place_of(c)) = camera_pulls_[c];
        }
        std::vector<Matrix3d> inverses(places.size());
        for (std::size_t l = 0; l < places.size(); l++) {
            Matrix3d block = landmark_blocks_[l];
            block.diagonal() += damping * block.diagonal() + 1e-6 * Vector3d::Ones();
            inverses[l] = block.inverse();
            for (const Meeting& one : meetings_[l]) {
                const Matrix63d scaled = one.block * inverses[l];
                g.segment<6>(place_of(one.camera)).noalias() -= scaled * landmark_pulls_[l];
                for (const Meeting& other : meetings_[l])
                    if (other.camera <= one.camera)
                        h.block<6, 6>(place_of(one.camera), place_of(other.camera)).noalias() -= scaled * other.block.transpose();
            }
        }
        Eigen::VectorXd moves = Eigen::VectorXd::Zero(6 * count);
        if (count > 0) moves = -h.selfadjointView<Eigen::Lower>().ldlt().solve(g);
        for (int c = first_free_; c < free_; c++) poses[c] = poses[c].nudged(moves.segment<6>(place_of(c)));
        for (std::size_t l = 0; l < places.size(); l++) {
            Vector3d pull = landmark_pulls_[l];
            for (const Meeting& one : meetings_[l]) pull.noalias() += one.block.transpose() * moves.segment<6>(place_of(one.camera));
            places[l] -= inverses[l] * pull;
        }
        return moves.norm();
    }

    const Camera& camera_;
    Map& map_;
    std::vector<int> keyframes_, landmarks_;
    std::vector<Pose> poses_;
    std::vector<Vector3d> places_;
    std::vector<Edge> edges_;
    int free_ = 0, first_free_ = 0;
    std::vector<Matrix6d> camera_blocks_;
    std::vector<Vector6d> camera_pulls_;
    std::vector<Matrix3d> landmark_blocks_;
    std::vector<Vector3d> landmark_pulls_;
    std::vector<std::vector<Meeting>> meetings_;
};

}  // namespace

void adjust(const Camera& camera, Map& map, const std::vector<int>& keyframes, int rounds) {
    Problem problem(camera, map, keyframes);
    problem.solve(rounds);
    problem.write_back();
}

void relax(std::vector<Pose>& poses, const std::vector<Link>& links, int rounds) {
    constexpr double kTurnCounts = 3.0;  // m, how much one radian counts against one meter
    const int size = 6 * static_cast<int>(poses.size() - 1);
    if (size == 0) return;
    Vector6d importance;
    importance << 1, 1, 1, kTurnCounts, kTurnCounts, kTurnCounts;
    const auto error_of = [&](const Link& link, const Pose& from, const Pose& to) {
        return (to * from.inverse()).difference(link.between);
    };
    for (int round = 0; round < rounds; round++) {
        std::vector<Eigen::Triplet<double>> entries;
        Eigen::VectorXd g = Eigen::VectorXd::Zero(size);
        const auto add_block = [&](int row, int column, const Matrix6d& block) {
            if (row == 0 || column == 0) return;
            for (int r = 0; r < 6; r++)
                for (int c = 0; c < 6; c++) entries.emplace_back(6 * (row - 1) + r, 6 * (column - 1) + c, block(r, c));
        };
        for (const Link& link : links) {
            const Pose &from = poses[link.from], &to = poses[link.to];
            const Vector6d error = error_of(link, from, to);
            Matrix6d by_from, by_to;
            constexpr double kNudge = 1e-6;
            for (int k = 0; k < 6; k++) {
                const Vector6d nudge = kNudge * Vector6d::Unit(k);
                by_from.col(k) = (error_of(link, from.nudged(nudge), to) - error) / kNudge;
                by_to.col(k) = (error_of(link, from, to.nudged(nudge)) - error) / kNudge;
            }
            const Eigen::DiagonalMatrix<double, 6> weights((link.weight * importance.cwiseAbs2()).eval());
            add_block(link.from, link.from, by_from.transpose() * weights * by_from);
            add_block(link.from, link.to, by_from.transpose() * weights * by_to);
            add_block(link.to, link.from, by_to.transpose() * weights * by_from);
            add_block(link.to, link.to, by_to.transpose() * weights * by_to);
            if (link.from) g.segment<6>(6 * (link.from - 1)) += by_from.transpose() * weights * error;
            if (link.to) g.segment<6>(6 * (link.to - 1)) += by_to.transpose() * weights * error;
        }
        for (int k = 0; k < size; k++) entries.emplace_back(k, k, 1e-6);
        Eigen::SparseMatrix<double> h(size, size);
        h.setFromTriplets(entries.begin(), entries.end());
        const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(h);
        const Eigen::VectorXd moves = -solver.solve(g);
        for (std::size_t k = 1; k < poses.size(); k++) poses[k] = poses[k].nudged(moves.segment<6>(6 * (k - 1)));
        if (moves.norm() < 1e-6) return;
    }
}

}  // namespace slam
