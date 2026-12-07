// stitch_session.cpp

#include "app/include/stitch_session.h"

#include <atomic>
#include "esp_log.h"

static const char* TAG = "session";

// Atomic because the phone's "set count" may arrive on the BLE task while the
// app loop is adding a stitch.
static std::atomic<uint32_t> s_total{0};

void session_reset()
{
    s_total.store(0);
}

uint32_t session_add_stitch()
{
    return s_total.fetch_add(1) + 1;
}

void session_set_count(uint32_t n)
{
    const uint32_t old = s_total.exchange(n);
    ESP_LOGI(TAG, "count set by phone: %lu -> %lu", (unsigned long)old, (unsigned long)n);
}

uint32_t session_get_total()
{
    return s_total.load();
}