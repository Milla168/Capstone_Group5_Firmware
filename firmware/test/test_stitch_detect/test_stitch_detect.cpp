// Host unit tests for stitch_detect (run: pio test -e native)
//
// One probability per inference (one per second). With THRESHOLD = 0.5:
// HI = stitch-like window, LO = not.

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

void test_params_match_prototype(void)
{
    TEST_ASSERT_EQUAL_FLOAT(0.5f, THRESHOLD);
    TEST_ASSERT_EQUAL_INT(1, DEBOUNCE_WINDOWS);
}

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
    TEST_ASSERT_EQUAL_INT(3, at[0]);   // the first LO after the HI run, not the rising edge
}

void test_threshold_is_inclusive(void)
{
    TEST_ASSERT_FALSE(stitch_detect_update(0.5f));   // 0.5 >= 0.5 -> prediction 1
    TEST_ASSERT_TRUE(stitch_detect_update(0.49f));   // falls -> counted
}

void test_stitch_still_high_is_not_counted_yet(void)
{
    const float p[] = {LO, HI, HI, HI};
    TEST_ASSERT_EQUAL_INT(0, feed(p, 4));
}

void test_two_stitches(void)
{
    const float p[] = {LO, HI, LO, LO, HI, HI, LO};
    int at[4];
    TEST_ASSERT_EQUAL_INT(2, feed(p, 7, at));
    TEST_ASSERT_EQUAL_INT(2, at[0]);
    TEST_ASSERT_EQUAL_INT(6, at[1]);
}

// With DEBOUNCE_WINDOWS = 1 the cooldown is back to 0 by the next inference,
// so back-to-back stitches (fastest possible: HI LO HI LO) are both counted.
void test_back_to_back_stitches_with_default_cooldown(void)
{
    const float p[] = {HI, LO, HI, LO};
    int at[4];
    TEST_ASSERT_EQUAL_INT(2, feed(p, 4, at));
    TEST_ASSERT_EQUAL_INT(1, at[0]);
    TEST_ASSERT_EQUAL_INT(3, at[1]);
}

// A longer cooldown does suppress a falling edge that arrives too soon.
// Cooldown 3: counted at inference 1; decremented to 2 at 2, 1 at 3 (edge blocked),
// 0 at 4, so the edge at 5 is counted.
void test_stitch_during_cooldown_is_ignored(void)
{
    StitchDetector d(THRESHOLD, 3);
    TEST_ASSERT_FALSE(d.update(HI));
    TEST_ASSERT_TRUE(d.update(LO));    // counted, cooldown = 3
    TEST_ASSERT_FALSE(d.update(HI));   // cooldown 2
    TEST_ASSERT_FALSE(d.update(LO));   // falling edge, cooldown 1 -> ignored
    TEST_ASSERT_FALSE(d.update(HI));   // cooldown 0
    TEST_ASSERT_TRUE(d.update(LO));    // falling edge, cooldown 0 -> counted
}

// An edge ignored during cooldown is not "remembered": staying LO afterwards
// never counts it later.
void test_suppressed_edge_is_not_counted_later(void)
{
    StitchDetector d(THRESHOLD, 3);
    d.update(HI);
    TEST_ASSERT_TRUE(d.update(LO));
    d.update(HI);
    TEST_ASSERT_FALSE(d.update(LO));   // suppressed
    for (int i = 0; i < 5; i++) TEST_ASSERT_FALSE(d.update(LO));
}

void test_reset_clears_previous_prediction(void)
{
    TEST_ASSERT_FALSE(stitch_detect_update(HI));
    stitch_detect_reset();
    TEST_ASSERT_FALSE(stitch_detect_update(LO));   // no falling edge across a reset
}

void test_reset_clears_cooldown(void)
{
    StitchDetector d(THRESHOLD, 3);
    d.update(HI);
    TEST_ASSERT_TRUE(d.update(LO));    // cooldown = 3
    d.reset();
    d.update(HI);
    TEST_ASSERT_TRUE(d.update(LO));    // would have been suppressed without the reset
}

int main(int, char **)
{
    UNITY_BEGIN();
    RUN_TEST(test_params_match_prototype);
    RUN_TEST(test_no_motion_counts_nothing);
    RUN_TEST(test_single_stitch_counted_on_falling_edge);
    RUN_TEST(test_threshold_is_inclusive);
    RUN_TEST(test_stitch_still_high_is_not_counted_yet);
    RUN_TEST(test_two_stitches);
    RUN_TEST(test_back_to_back_stitches_with_default_cooldown);
    RUN_TEST(test_stitch_during_cooldown_is_ignored);
    RUN_TEST(test_suppressed_edge_is_not_counted_later);
    RUN_TEST(test_reset_clears_previous_prediction);
    RUN_TEST(test_reset_clears_cooldown);
    return UNITY_END();
}
