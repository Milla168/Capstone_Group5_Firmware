// inference.cpp
// Runs the INT8 stitch model with TFLite Micro:
//   window (model units, oldest first) -> normalise -> quantise -> Invoke() -> dequantise.
// Every constant comes from model/include/model_params.h.

#include "services/include/inference.h"

#include <cmath>
#include "esp_check.h"
#include "esp_log.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

#include "model/include/model_data.h"

static const char* TAG = "inference";

namespace {

// Start generous; inference_init() logs what the model really uses, then trim.
constexpr size_t kArenaBytes = 48 * 1024;
alignas(16) uint8_t s_arena[kArenaBytes];

// One entry per operator type in model.tflite.
constexpr int kNumOps = 9;
tflite::MicroMutableOpResolver<kNumOps> s_resolver;

tflite::MicroInterpreter* s_interp = nullptr;
TfLiteTensor* s_input  = nullptr;
TfLiteTensor* s_output = nullptr;

// Relative compare: a few digits in model_params.h must not fail an exact ==.
bool close_enough(float a, float b)
{
    return fabsf(a - b) <= 1e-6f * fabsf(b);
}

esp_err_t register_ops()
{
    // Exactly the ops in the model. A missing one makes AllocateTensors() fail.
    const bool ok = s_resolver.AddExpandDims()     == kTfLiteOk &&
                    s_resolver.AddConv2D()         == kTfLiteOk &&
                    s_resolver.AddMul()            == kTfLiteOk &&
                    s_resolver.AddAdd()            == kTfLiteOk &&
                    s_resolver.AddReshape()        == kTfLiteOk &&
                    s_resolver.AddMaxPool2D()      == kTfLiteOk &&
                    s_resolver.AddMean()           == kTfLiteOk &&
                    s_resolver.AddFullyConnected() == kTfLiteOk &&
                    s_resolver.AddLogistic()       == kTfLiteOk;
    return ok ? ESP_OK : ESP_FAIL;
}

bool is_input_shape(const TfLiteTensor* t)
{
    return t->type == kTfLiteInt8 && t->dims->size == 3 && t->dims->data[0] == 1 &&
           t->dims->data[1] == WINDOW_LENGTH && t->dims->data[2] == NUM_CHANNELS;
}

bool is_output_shape(const TfLiteTensor* t)
{
    return t->type == kTfLiteInt8 && t->dims->size == 2 &&
           t->dims->data[0] == 1 && t->dims->data[1] == 1;
}

}  // namespace

esp_err_t inference_init()
{
    ESP_RETURN_ON_FALSE(!s_interp, ESP_ERR_INVALID_STATE, TAG, "already initialised");

    const tflite::Model* model = tflite::GetModel(model_data);
    ESP_RETURN_ON_FALSE(model->version() == TFLITE_SCHEMA_VERSION, ESP_ERR_INVALID_VERSION, TAG,
                        "model schema v%lu, expected v%d",
                        (unsigned long)model->version(), TFLITE_SCHEMA_VERSION);
    ESP_RETURN_ON_ERROR(register_ops(), TAG, "register ops");

    static tflite::MicroInterpreter interp(model, s_resolver, s_arena, kArenaBytes);
    ESP_RETURN_ON_FALSE(interp.AllocateTensors() == kTfLiteOk, ESP_ERR_NO_MEM, TAG,
                        "AllocateTensors failed: arena (%u bytes) too small or an op is missing",
                        (unsigned)kArenaBytes);

    s_input  = interp.input(0);
    s_output = interp.output(0);

    // Catch the wrong model_data / model_params.h pair before it gives silent garbage.
    ESP_RETURN_ON_FALSE(is_input_shape(s_input), ESP_ERR_INVALID_SIZE, TAG,
                        "input is not int8 [1,%d,%d]", WINDOW_LENGTH, NUM_CHANNELS);
    ESP_RETURN_ON_FALSE(is_output_shape(s_output), ESP_ERR_INVALID_SIZE, TAG,
                        "output is not int8 [1,1]");
    ESP_RETURN_ON_FALSE(close_enough(s_input->params.scale, INPUT_SCALE) &&
                        s_input->params.zero_point == INPUT_ZERO_POINT,
                        ESP_ERR_INVALID_ARG, TAG,
                        "input quantisation %.9g / %ld does not match model_params.h",
                        s_input->params.scale, (long)s_input->params.zero_point);
    ESP_RETURN_ON_FALSE(close_enough(s_output->params.scale, OUTPUT_SCALE) &&
                        s_output->params.zero_point == OUTPUT_ZERO_POINT,
                        ESP_ERR_INVALID_ARG, TAG,
                        "output quantisation %.9g / %ld does not match model_params.h",
                        s_output->params.scale, (long)s_output->params.zero_point);

    s_interp = &interp;
    ESP_LOGI(TAG, "ready: arena %u of %u bytes used",
             (unsigned)interp.arena_used_bytes(), (unsigned)kArenaBytes);
    return ESP_OK;
}

esp_err_t inference_run(const float window[WINDOW_LENGTH][NUM_CHANNELS], float* prob)
{
    ESP_RETURN_ON_FALSE(s_interp, ESP_ERR_INVALID_STATE, TAG, "not initialised");

    // Normalise and quantise into the input tensor, row-major [t][ch] like the training data.
    int8_t* in = s_input->data.int8;
    for (int t = 0; t < WINDOW_LENGTH; ++t) {
        for (int ch = 0; ch < NUM_CHANNELS; ++ch) {
            const float norm = (window[t][ch] - NORM_MEAN[ch]) / NORM_STD[ch];
            long q = lrintf(norm / INPUT_SCALE) + INPUT_ZERO_POINT;   // round half to even, like numpy
            if (q < -128) q = -128;
            if (q > 127)  q = 127;
            in[t * NUM_CHANNELS + ch] = static_cast<int8_t>(q);
        }
    }

    if (s_interp->Invoke() != kTfLiteOk) {
        return ESP_FAIL;   // motion.cpp logs it
    }

    *prob = (s_output->data.int8[0] - OUTPUT_ZERO_POINT) * OUTPUT_SCALE;
    return ESP_OK;
}