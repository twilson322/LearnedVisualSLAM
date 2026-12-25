#include "map.h"

#include <algorithm>

namespace slam {

void Map::connect(int keyframe, int feature, int landmark) {
    keyframes[keyframe].landmarks[feature] = landmark;
    landmarks[landmark].seen_by[keyframe] = feature;
}

void Map::disconnect(int keyframe, int feature) {
    int& landmark = keyframes[keyframe].landmarks[feature];
    if (landmark < 0) return;
    Landmark& lost = landmarks[landmark];
    lost.seen_by.erase(keyframe);
    if (lost.seen_by.empty()) lost.removed = true;
    landmark = -1;
}

void Map::merge(int from, int to) {
    if (from == to || landmarks[from].removed || landmarks[to].removed) return;
    const std::map<int, int> observations = landmarks[from].seen_by;
    for (const auto& [keyframe, feature] : observations) {
        if (landmarks[to].seen_by.contains(keyframe)) keyframes[keyframe].landmarks[feature] = -1;
        else connect(keyframe, feature, to);
    }
    landmarks[from].seen_by.clear();
    landmarks[from].removed = true;
}

std::vector<std::pair<int, int>> Map::neighbors(int keyframe, int least_shared) const {
    std::map<int, int> shared;
    for (int landmark : keyframes[keyframe].landmarks)
        if (landmark >= 0)
            for (const auto& [other, feature] : landmarks[landmark].seen_by) shared[other]++;
    shared.erase(keyframe);
    std::vector<std::pair<int, int>> sorted;
    for (const auto& [other, count] : shared)
        if (count >= least_shared) sorted.emplace_back(other, count);
    std::stable_sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.second > b.second; });
    return sorted;
}

int likeness(const std::int8_t* a, const std::int8_t* b, int size) {
    int sum = 0;
    for (int k = 0; k < size; k++) sum += static_cast<std::int16_t>(a[k]) * b[k];
    return sum;
}

std::vector<Match> match_all(const Features& first, const Features& second, int least_likeness, int most) {
    const int rows = std::min(first.count(), most), columns = std::min(second.count(), most);
    std::vector<Match> best_of_row(rows, {0, -1, least_likeness}), best_of_column(columns, {-1, 0, least_likeness});
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < columns; c++) {
            const int alike = likeness(first.descriptor(r), second.descriptor(c), first.descriptor_size);
            if (alike > best_of_row[r].likeness) best_of_row[r] = {r, c, alike};
            if (alike > best_of_column[c].likeness) best_of_column[c] = {r, c, alike};
        }
    std::vector<Match> matches;
    for (const Match& match : best_of_row)
        if (match.second >= 0 && best_of_column[match.second].first == match.first) matches.push_back(match);
    return matches;
}

Grid::Grid(const Features& features, const Camera& camera)
    : features_(features), columns_(camera.width / kCell + 1), rows_(camera.height / kCell + 1),
      cells_(std::size_t(columns_) * rows_) {
    for (int k = 0; k < features.count(); k++) {
        const int column = std::clamp(static_cast<int>(features.pixels[k].x()) / kCell, 0, columns_ - 1);
        const int row = std::clamp(static_cast<int>(features.pixels[k].y()) / kCell, 0, rows_ - 1);
        cells_[std::size_t(row) * columns_ + column].push_back(k);
    }
}

}  // namespace slam
