#include "services/include/stitch_detect.h"
#include "model/include/model_params.h"

bool StitchDetector::update(float prob)
{
    if (prob < threshold_) {
        run_ = 0;
        return false;
    }
    run_++;
    return run_ == min_run_;   // count once, as soon as the run is long enough
}

static StitchDetector s_detector(THRESHOLD, MIN_RUN);

bool stitch_detect_update(float prob) { return s_detector.update(prob); }
void stitch_detect_reset()            { s_detector.reset(); }