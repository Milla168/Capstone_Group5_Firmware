// // main.cpp
// // Start-up only: initialise the hardware and services, then hand over to the
// // state machine, which runs the app loop and never returns.

// #include "esp_log.h"
// #include "freertos/FreeRTOS.h"

// #include "app/include/device_state_machine.h"
// #include "app/include/stitch_session.h"
// #include "board/include/board_init.h"
// #include "board/include/pins.h"
// #include "common/include/app_queue.h"
// #include "common/include/queue_events.h"
// #include "drivers/include/button.h"
// #include "drivers/include/led.h"
// #include "drivers/include/lsm6dsox.h"
// #include "services/include/battery.h"
// #include "services/include/comms.h"
// #include "services/include/motion.h"
// #include "services/include/power.h"
// #include "services/include/ui.h"

// static const char* TAG = "main";

// static Button s_pwrButton(PIN_PWR_BUTTON);
// static Button s_bleButton(PIN_BT_BUTTON);
// static Led    s_pwrLed;
// static Led    s_bleLed;

// static Ui    s_ui(s_pwrButton, s_bleButton, s_pwrLed, s_bleLed);
// static Comms s_comms;
// static Power s_power;
// static DeviceStateMachine s_fsm(s_ui, s_comms, s_power);

// // TEMPORARY, used by the Comms handlers below.
// static void post_event(app_event_type_t type)
// {
//     app_event_t ev = {};
//     ev.type = type;
//     app_queue_post(&ev);
// }

// extern "C" void app_main()
// {
//     // ---- Board and drivers
//     ESP_ERROR_CHECK(board::init());
//     ESP_ERROR_CHECK(lsm6dsox_init());
//     ESP_ERROR_CHECK(s_pwrButton.init());
//     ESP_ERROR_CHECK(s_bleButton.init());
//     ESP_ERROR_CHECK(s_pwrLed.init(PIN_PWR_STATUS_LED));
//     ESP_ERROR_CHECK(s_bleLed.init(PIN_BT_STATUS_LED));

//     // ---- Services
//     app_queue_init();   // before anything that posts
//     session_reset();
//     ESP_ERROR_CHECK(motion_init(app_queue_handle()));

//     const bool have_battery = battery_init(board::i2c(), app_queue_handle()) == ESP_OK;
//     if (!have_battery) ESP_LOGW(TAG, "battery service disabled");

//     // TEMPORARY: Comms still calls these directly from the BLE task. They only
//     // post to the app queue. Remove once comms.cpp posts the events itself.
//     Comms::Handlers handlers;
//     handlers.onPause    = [] { post_event(EVT_APP_PAUSE); };
//     handlers.onResume   = [] { post_event(EVT_APP_RESUME); };
//     handlers.onSetCount = [](uint32_t count) {
//         app_event_t ev = {};
//         ev.type                 = EVT_APP_SET_COUNT;
//         ev.data.set_count.count = count;
//         app_queue_post(&ev);
//     };
//     s_comms.setHandlers(handlers);
//     ESP_ERROR_CHECK(s_comms.init());

//     // ---- Run
//     s_power.init();             // from here on the loop must feed the watchdog
//     s_fsm.run(have_battery);    // never returns
// }