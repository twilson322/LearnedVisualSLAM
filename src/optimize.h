#pragma once

#include <vector>

#include "map.h"

namespace slam {

/* One landmark as one camera sees it. */
struct Sighting {
    Vector3d landmark;
    Vector2d pixel;
    double depth;  // meters, 0 if unknown
};

/* Improves a pose so that the landmarks land on their pixels. `fits` tells which sightings agree with it.
   Gives how many do. */
int refine_pose(const Camera& camera, const std::vector<Sighting>& sightings, Pose& pose, std::vector<bool>& fits);

/* Finds a pose from matches of which many can be wrong. Without depths, `pose` has to be near the right one. */
int find_pose(const Camera& camera, const std::vector<Sighting>& sightings, Pose& pose, std::vector<bool>& fits);

/* Moves the chosen keyframes, and every landmark that they see, until all pictures agree as well as they can. Keyframes
   that also see these landmarks stay where they are. Then it drops sightings that do not fit. */
void adjust(const Camera& camera, Map& map, const std::vector<int>& keyframes, int rounds);

/* The measured pose of keyframe `to`, as seen from keyframe `from`. */
struct Link {
    int from, to;
    Pose between;  // takes points from the camera `from` into the camera `to`
    double weight = 1.0;
};

/* Spreads the error of a closed loop over all keyframes. The first one stays where it is. */
void relax(std::vector<Pose>& poses, const std::vector<Link>& links, int rounds);

}  // namespace slam
