// Host unit tests for stitch_detect (run: pio test -e native)
//
// One probability per inference (one per second). With THRESHOLD = 0.5 and
// MIN_RUN = 2: HI = stitch-like window, LO = not. A stitch is counted on the
// first LO after a run of at least MIN_RUN HIs.

#include <unity.h>

#include "services/include/stitch_detect.h"
#include "model/include/model_params.h"

static const float HI = 0.9f;
static const float LO = 0.1f;

// Feeds `n` probabilities; returns how many stitches were counted and, if `at`
// is given, the index of the inference that counted each one.
static int feed(const float *probs, int n, int *at = nullptr)
{
    int count = 0;
    for (int i = 0; i < n; i++) {
        if (stitch_detect_update(probs[i])) {
            if (at) at[count] = i;
            count++;
        }
    }
    return count;
}

void setUp(void) { stitch_detect_reset(); }
void tearDown(void) {}

// ---- Parameters ----

void test_params(void)
{
    TEST_ASSERT_EQUAL_FLOAT(0.5f, THRESHOLD);
    TEST_ASSERT_EQUAL_INT(2, MIN_RUN);
}

// ---- Basic counting ----

void test_no_motion_counts_nothing(void)
{
    const float p[] = {LO, LO, LO, LO, LO};
    TEST_ASSERT_EQUAL_INT(0, feed(p, 5));
}

void test_single_stitch_counted_on_falling_edge(void)
{
    const float p[] = {LO, HI, HI, LO, LO};
    int at[4];
    TEST_ASSERT_EQUAL_INT(1, feed(p, 5, at));
    TEST_ASSERT_EQUAL_INT(3, at[0]);   // the first LO after the run, not the rising edge
}

void test_threshold_is_inclusive(void)
{
    TEST_ASSERT_FALSE(stitch_detect_update(0.5f));   // 0.5 >= 0.5 -> stitch window, run 1
    TEST_ASSERT_FALSE(stitch_detect_update(0.5f));   // run 2
    TEST_ASSERT_TRUE(stitch_detect_update(0.49f));   // falls -> counted
}

void test_stitch_still_high_is_not_counted_yet(void)
{
    const float p[] = {LO, HI, HI, HI};
    TEST_ASSERT_EQUAL_INT(0, feed(p, 4));
}

void test_two_stitches(void)
{
    const float p[] = {LO, HI, HI, LO, LO, HI, HI, LO};
    int at[4];
    TEST_ASSERT_EQUAL_INT(2, feed(p, 8, at));
    TEST_ASSERT_EQUAL_INT(3, at[0]);
    TEST_ASSERT_EQUAL_INT(7, at[1]);
}

// ---- MIN_RUN ----

void test_single_window_run_is_ignored(void)
{
    const float p[] = {LO, HI, LO, LO};
    TEST_ASSERT_EQUAL_INT(0, feed(p, 4));
}

// Fastest pair that both count: exactly MIN_RUN HIs, one LO, repeat.
void test_back_to_back_minimum_stitches(void)
{
    const float p[] = {HI, HI, LO, HI, HI, LO};
    int at[4];
    TEST_ASSERT_EQUAL_INT(2, feed(p, 6, at));
    TEST_ASSERT_EQUAL_INT(2, at[0]);
    TEST_ASSERT_EQUAL_INT(5, at[1]);
}

void test_long_run_counts_once(void)
{
    const float p[] = {HI, HI, HI, HI, LO, LO};
    int at[4];
    TEST_ASSERT_EQUAL_INT(1, feed(p, 6, at));
    TEST_ASSERT_EQUAL_INT(4, at[0]);
}

void test_min_run_1_is_prototype_behaviour(void)
{
    StitchDetector d(THRESHOLD, 1);
    TEST_ASSERT_FALSE(d.update(HI));
    TEST_ASSERT_TRUE(d.update(LO));    // a single stitch window counts
    TEST_ASSERT_FALSE(d.update(HI));
    TEST_ASSERT_TRUE(d.update(LO));
}

void test_custom_min_run(void)
{
    StitchDetector d(THRESHOLD, 3);
    d.update(HI); d.update(HI);
    TEST_ASSERT_FALSE(d.update(LO));   // run of 2 < 3
    d.update(HI); d.update(HI); d.update(HI);
    TEST_ASSERT_TRUE(d.update(LO));    // run of 3
}

// ---- Reset ----

void test_reset_clears_previous_prediction(void)
{
    TEST_ASSERT_FALSE(stitch_detect_update(HI));
    TEST_ASSERT_FALSE(stitch_detect_update(HI));
    stitch_detect_reset();
    TEST_ASSERT_FALSE(stitch_detect_update(LO));   // no falling edge across a reset
}

void test_reset_clears_run_length(void)
{
    stitch_detect_update(HI);
    stitch_detect_reset();
    stitch_detect_update(HI);                      // run restarts at 1, not 2
    TEST_ASSERT_FALSE(stitch_detect_update(LO));
}

int main(int, char **)
{
    UNITY_BEGIN();
    RUN_TEST(test_params);
    RUN_TEST(test_no_motion_counts_nothing);
    RUN_TEST(test_single_stitch_counted_on_falling_edge);
    RUN_TEST(test_threshold_is_inclusive);
    RUN_TEST(test_stitch_still_high_is_not_counted_yet);
    RUN_TEST(test_two_stitches);
    RUN_TEST(test_single_window_run_is_ignored);
    RUN_TEST(test_back_to_back_minimum_stitches);
    RUN_TEST(test_long_run_counts_once);
    RUN_TEST(test_min_run_1_is_prototype_behaviour);
    RUN_TEST(test_custom_min_run);
    RUN_TEST(test_reset_clears_previous_prediction);
    RUN_TEST(test_reset_clears_run_length);
    return UNITY_END();
}