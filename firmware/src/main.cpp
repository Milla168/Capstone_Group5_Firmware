// main.cpp
// Wires the layers together and runs the super loop (core 0).
//
//   Super loop (core 0, every 20 ms): Ui (buttons in, LEDs out) -> battery -> drain events
//                                     -> state machine -> timeouts
//   Motion (core 1): sample task + inference task -> EVT_STITCH
//   NimBLE host (core 0): connect / disconnect / app commands -> events
//
// Every producer posts app_event_t to the one app queue; only this loop reads it.
// Excluded from the standalone test builds.

#if !defined(BLE_TEST) && !defined(BTN_TEST) && !defined(POWER_TEST)

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_timer.h"

#include "common/include/app_queue.h"
#include "common/include/queue_events.h"
#include "board/include/board_init.h"
#include "board/include/pins.h"
#include "drivers/include/lsm6dsox.h"
#include "drivers/include/bq27427.h"
#include "drivers/include/bq24074.h"
#include "drivers/include/button.h"
#include "drivers/include/led.h"
#include "services/include/motion.h"
#include "services/include/battery.h"
#include "services/include/power.h"
#include "services/include/comms.h"
#include "services/include/ui.h"
#include "app/include/stitch_session.h"
#include "app/include/device_state_machine.h"
#include "common/include/app_config.h"

static const char* TAG = "main";

constexpr int APP_LOOP_PERIOD_MS = 20;   // button polling and LED blink resolution

// ---------------------------------------------------------------- drivers
static Bq27427 s_gauge;
static Button  s_btnPwr(PIN_PWR_BUTTON, true, 2000);   // 2 s hold -> wake / shutdown
static Button  s_btnBle(PIN_BT_BUTTON, true, 2000);   // 5 s hold -> advertise
static Led     s_ledPwr;
static Led     s_ledBle;

// ---------------------------------------------------------------- services
static Power   s_power;
static Comms   s_comms;
static Ui      s_ui(s_btnPwr, s_btnBle, s_ledPwr, s_ledBle);


// ---------------------------------------------------------------- application
static DeviceStateMachine s_fsm(s_ui, s_comms, s_power);

// ---------------------------------------------------------------- BLE -> events
// These run in the NimBLE task: they only post, never touch the state machine.

static void post(app_event_type_t type)
{
    app_event_t ev = {};
    ev.type = type;
    if (!app_queue_post(&ev)) {
        ESP_LOGW(TAG, "app queue full, event %d dropped", type);
    }
}

static void on_set_count(uint32_t count)
{
    app_event_t ev = {};
    ev.type = EVT_APP_SET_COUNT;
    ev.data.set_count.count = count;
    if (!app_queue_post(&ev)) {
        ESP_LOGW(TAG, "app queue full, set-count dropped");
    }
}

static void register_ble_handlers()
{
    Comms::Handlers h;
    // h.onConnect    = [] { post(EVT_BLE_CONNECTED); };
    // h.onDisconnect = [] { post(EVT_BLE_DISCONNECTED); };
    h.onPause      = [] { post(EVT_APP_PAUSE); };
    h.onResume     = [] { post(EVT_APP_RESUME); };
    h.onSetCount   = on_set_count;
    s_comms.setHandlers(h);
}

// ---------------------------------------------------------------- startup

extern "C" void app_main()
{
    // 1. Power first: reads the reset reason, subscribes this task to the watchdog
    s_power.init();

    // 2. Board + the queue every producer posts to
    ESP_ERROR_CHECK(board::init());   // NVS + I2C bus
    app_queue_init();

    // 3. Drivers (log and continue on chip failures, so one bad part doesn't brick the device)
    if (lsm6dsox_init() != ESP_OK)            ESP_LOGE(TAG, "IMU init failed");
    if (battery_init(board::i2c(), app_queue_handle()) != ESP_OK) ESP_LOGE(TAG, "fuel gauge init failed");
    ESP_ERROR_CHECK(s_ledPwr.init(PIN_PWR_STATUS_LED));
    ESP_ERROR_CHECK(s_ledBle.init(PIN_BT_STATUS_LED));
    ESP_ERROR_CHECK(s_btnPwr.init());   // a press already held (the wake press) is ignored until released
    ESP_ERROR_CHECK(s_btnBle.init());

    // 4. Services (ready before BOOT, which may go straight to Idle)
    ESP_ERROR_CHECK(s_comms.init("Smart_Hook"));
    register_ble_handlers();
    ESP_ERROR_CHECK(motion_init(app_queue_handle()));   // creates the core-1 tasks, idle until motion_start()

    // 5. BOOT: 2 s PWR check after a wake, then Idle. Off never returns (deep sleep).
    s_fsm.begin();

    const TickType_t batt_period = pdMS_TO_TICKS(BATTERY_POLL_PERIOD_MS);
    TickType_t last_batt = xTaskGetTickCount() - batt_period;   // first poll right away

    // ------------------------------------------------------------ super loop
    for (;;) {
        s_power.feedWatchdog();
        const int64_t now = esp_timer_get_time() / 1000;

        s_ui.tick(now);        // buttons -> EVT_PWR/BLE_LONG_PRESS, LED blinking

        // Battery: blocks ~1 s once a minute, posts EVT_BATT_UPDATE.
        if (xTaskGetTickCount() - last_batt >= batt_period) {
            last_batt = xTaskGetTickCount();
            battery_poll(); // -> EVT_BATT_UPDATE every poll
        }



        app_event_t ev;
        while (app_queue_wait(&ev, 0)) {   // drain everything posted since the last pass
            s_fsm.handle(ev);
        }

        s_fsm.tick(now);       // advertising timeout, shutdown flush

        vTaskDelay(pdMS_TO_TICKS(APP_LOOP_PERIOD_MS));
    }
}

#endif  // !BLE_TEST && !BTN_TEST && !POWER_TEST
