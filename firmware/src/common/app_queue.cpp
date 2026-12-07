// app_queue.cpp
#include "include/app_queue.h"
#include "freertos/queue.h"

static QueueHandle_t s_queue = nullptr;

void app_queue_init(void){
    s_queue = xQueueCreate(32, sizeof(app_event_t));
    configASSERT(s_queue);
}

bool app_queue_post(const app_event_t* e){
    return xQueueSend(s_queue, e, 0) == pdTRUE;   // 0 = don't block if full
}

bool app_queue_wait(app_event_t* out, TickType_t timeout){
    return xQueueReceive(s_queue, out, timeout) == pdTRUE;
}

QueueHandle_t app_queue_handle(void){
    return s_queue;
}