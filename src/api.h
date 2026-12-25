/* The map maker for other languages: Python uses it as a shared library, and the browser as WebAssembly. */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct slam_map slam_map;

/* `camera`: focal lengths and middle of the picture, in pixels. */
slam_map* slam_open(const double camera[4], int width, int height, int descriptor_size, int least_likeness, int close_loops,
                    int adjust);
void slam_close(slam_map* map);

/* `pixels` has two numbers for each point, best points first. `depths` are meters, or 0 if unknown.
   Poses are 7 numbers: turn (w, x, y, z) and shift, from the world into the camera.
   Gives 1 if the camera knows where it is, and 0 if it is lost. */
int slam_track(slam_map* map, int count, const float* pixels, const float* depths, const int8_t* descriptors);
void slam_finish(slam_map* map);

/* Finds one picture in the map. Gives how many landmarks agree, or 0. `matched` gets 5 numbers for each of them: its pixel
   and its place in the world. */
int slam_locate(const slam_map* map, int count, const float* pixels, const float* depths, const int8_t* descriptors,
                double* pose, int* keyframe, float* matched, int room);

int slam_frame_count(const slam_map* map);
void slam_trajectory(const slam_map* map, double* poses);
int slam_keyframe_count(const slam_map* map);
void slam_keyframes(const slam_map* map, double* poses, int* frames);
int slam_landmark_count(const slam_map* map);
void slam_landmarks(const slam_map* map, float* places, int* times_seen);
int slam_loop_count(const slam_map* map);

/* A map as bytes, small enough for a web page. The first call with a null pointer gives the size. */
int slam_save(const slam_map* map, int most_features, uint8_t* bytes);
slam_map* slam_load(const uint8_t* bytes, int size);

#ifdef __cplusplus
}
#endif
