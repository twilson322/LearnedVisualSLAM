#pragma once

#include <memory>
#include <vector>

#include "slam.h"

namespace slam {

/* Keeps the landmarks and the strongest features of each keyframe: enough to find a picture in the map. */
std::vector<std::uint8_t> save(const Slam& slam, int most_features);
std::unique_ptr<Slam> load(const std::vector<std::uint8_t>& bytes);

}  // namespace slam
