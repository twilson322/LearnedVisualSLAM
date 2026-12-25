# Learned Visual SLAM

An RGB-D SLAM system written from scratch: a small network that finds and describes points (trained here, 456,000 parameters), and a C++20 back end with tracking, windowed bundle adjustment, loop closing, relocalization and saved maps.

```python
from features.extract import Learned
from slam import Slam

finder = Learned()
slam = Slam(camera, (640, 480), finder.descriptor_size, finder.least_likeness)
for color, depth in pictures:
    slam.track(finder(color, depth))
slam.finish()
slam.trajectory()  # one pose for each picture
slam.locate(finder(photo))  # a single picture, without depth
```

Project page with the map, where you can also try to get it lost: https://whoistristanwilson.com/learned-visual-slam/

## Results

Absolute trajectory error (RMSE after rigid alignment) on TUM RGB-D, in cm. ORB points run in the same back end. The numbers of ORB-SLAM2 are from its paper.

| Error in cm | Learned points | ORB points | ORB-SLAM2, paper |
| --- | --- | --- | --- |
| Small motions | 1.1 | 1.2 | none given |
| Desk | 1.8 | 2.3 | 1.6 |
| Desk, faster | 2.9 | 3.9 | 2.2 |
| Whole room | 3.9 | 6.9 | 4.7 |
| Around a large desk | 1.2 | 1.8 | 0.9 |
| Around two desks | 1.3 | 1.6 | 1.0 |

- 54 pictures per second on one core, with the 8-bit network on the [Robot Vision Engine](https://github.com/twilson322/RobotVisionEngine).
- Loop closing makes the error in the whole room 5 times smaller.
- Relocalization in a map from another recording, averaged over five kinds of damage: 85% of 127 pictures within 10 cm, against 66% with ORB.

## How It Works

1. **Features** (`features/`): 8 x 8 cells, a softmax over 64 pixels and "no point", and descriptors of 64 numbers. It learns from pairs of a photo and its random homography with a cross-entropy on points and a contrastive loss on descriptors. Its first labels are corners that are found again after many warps.
2. **Tracking** (`src/slam.cpp`): constant velocity guess, matching near projected landmarks, robust pose from pixels and inverse depth. If that fails, it matches the last keyframe and then the whole map (RANSAC).
3. **Adjustment** (`src/optimize.cpp`): Levenberg-Marquardt with a Huber loss. Landmarks are eliminated with the Schur complement.
4. **Loops**: a match with an old keyframe adds an edge to a pose graph on SE(3). After that, landmarks are merged and everything is adjusted again.
5. **Browser**: the same C++ is compiled to WebAssembly.

## Limits

- Mapping needs depth. Only relocalization works from color alone.
- It expects a mostly static scene.
- Everything runs in one thread, also the adjustment after a loop.
- Finding a place compares a picture with every keyframe, so it gets slower with the size of the map.

## Running It

It needs CMake, a C++20 compiler and Eigen 3.4.

```
pip install -r requirements.txt
cmake -B build && cmake --build build
python3 -m pytest tests
```

The studies need the [TUM RGB-D recordings](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) in `~/data/tum`, and training needs a folder of photos such as COCO val2017.

```
python3 -m features.train ~/data/coco/val2017
python3 -m tools.export_network ../robot-vision-engine models/features.rve
python3 -m study.compare
python3 -m study.relocate
python3 -m study.drift
```
