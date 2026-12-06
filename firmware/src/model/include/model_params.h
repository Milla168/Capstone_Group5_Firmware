// model_params.h
// Every constant tied to the trained model: windowing, normalisation, quantisation
// and the stitch decision. Pure C++ so the host unit tests can include it.
// Used by inference.cpp, motion.cpp and stitch_detect.cpp.
// Must match machine_learning/configs/config.py and esp32_deployment_notes.txt.

#pragma once

// ---------------------------------------------------------------------------
// Windowing (config.py)
// ---------------------------------------------------------------------------

constexpr int SAMPLE_RATE_HZ = 100;
constexpr int WINDOW_LENGTH  = 200;   // samples per model input (2 s)
constexpr int STRIDE         = 100;   // new samples between inferences (1 s)
constexpr int NUM_CHANNELS   = 6;     // ax_g, ay_g, az_g, gx_dps, gy_dps, gz_dps

// ---------------------------------------------------------------------------
// Normalisation -- models/scaler/mean.npy and std.npy
// Order: [ax_g, ay_g, az_g, gx_dps, gy_dps, gz_dps]
// ---------------------------------------------------------------------------

constexpr float NORM_MEAN[NUM_CHANNELS] = {
    -0.16761149f,   // ax_g
    -0.67390168f,   // ay_g
     0.10533028f,   // az_g
    -0.25865123f,   // gx_dps
     1.07713866f,   // gy_dps
     0.82166719f,   // gz_dps
};

constexpr float NORM_STD[NUM_CHANNELS] = {
     0.27730149f,   // ax_g
     0.34247386f,   // ay_g
     0.59229612f,   // az_g
    70.27664948f,   // gx_dps
    40.82910156f,   // gy_dps
    41.08145142f,   // gz_dps
};

// ---------------------------------------------------------------------------
// INT8 quantisation -- esp32_deployment_notes.txt
// Update these if the model is reconverted (inference_init() checks them).
// ---------------------------------------------------------------------------

constexpr float INPUT_SCALE       = 0.031214451f;   // exact float32 of the model's input scale
constexpr int   INPUT_ZERO_POINT  = -4;
constexpr float OUTPUT_SCALE      = 0.00390625f;
constexpr int   OUTPUT_ZERO_POINT = -128;

// ---------------------------------------------------------------------------
// Stitch decision
// ---------------------------------------------------------------------------

constexpr float THRESHOLD = 0.5f;
constexpr int MIN_RUN = 2;   // stitch windows in a row needed to count a stitch; counted as soon as the run reaches it
// ---------------------------------------------------------------------------
// IMU settings the training data was recorded with (prototype setup)
// ---------------------------------------------------------------------------

constexpr int IMU_ODR_HZ     = 104;
constexpr int ACCEL_RANGE_G  = 2;
constexpr int GYRO_RANGE_DPS = 250;