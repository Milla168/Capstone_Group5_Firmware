// stitch_detect.h
// Turns the stream of model probabilities (one per inference, once a second)
// into stitch counts. One physical stitch shows up in several consecutive
// windows because the windows overlap, so this counts each run of stitch
// windows once, when the run ends.
//
// Pure logic: no ESP-IDF, TFLite or IMU calls, so the host unit tests can use it.
// THRESHOLD and MIN_RUN live in model_params.h.
#pragma once

class StitchDetector {
public:
    StitchDetector(float threshold, int min_run) : threshold_(threshold), min_run_(min_run) {}
    bool update(float prob);   // true when this window completes a counted stitch
    void reset() { run_ = 0; }
private:
    float threshold_;
    int   min_run_;
    int   run_ = 0;            // stitch windows in a row so far
};

// The firmware's detector, using THRESHOLD and MIN_RUN from model_params.h.
bool stitch_detect_update(float prob);
void stitch_detect_reset();