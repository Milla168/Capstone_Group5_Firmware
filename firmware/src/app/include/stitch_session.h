// stitch_session.h
// The stitch count for the current session. The hook owns the count; if the
// phone's count differs, the phone's value replaces ours (session_set_count).
// No BLE in here: the caller sends the total after each change.

#pragma once

#include <cstdint>

void     session_reset();                // total = 0 (call at boot)
uint32_t session_add_stitch();           // total += 1, returns the new total
void     session_set_count(uint32_t n);  // the phone's value replaces ours
uint32_t session_get_total();            // safe from any task