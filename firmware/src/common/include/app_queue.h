// app_queue.h
#pragma once
#include <stdbool.h>
#include "freertos/FreeRTOS.h"
#include "queue_events.h"

#ifdef __cplusplus
extern "C" {
#endif

void app_queue_init(void);                                   // call once in app_main, before any producer starts
bool app_queue_post(const app_event_t* e);                   // any task, never blocks
bool app_queue_wait(app_event_t* out, TickType_t timeout);   // app loop only
QueueHandle_t app_queue_handle(void);

#ifdef __cplusplus
}
#endif