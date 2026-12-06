#pragma once
#include "esp_err.h"
#include "model/include/model_params.h"

// Load the model, allocate the arena, check input/output shape and quantisation.
esp_err_t inference_init();

// window: WINDOW_LENGTH samples, oldest first, in model units.
// prob: model output in [0, 1].
esp_err_t inference_run(const float window[WINDOW_LENGTH][NUM_CHANNELS], float* prob);