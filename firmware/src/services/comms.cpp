
#include "services/include/comms.h"
#include "common/include/queue_events.h"
 
#include <atomic>
#include <cstring>
#include "esp_log.h"

// NimBLE Files
#include "nimble/nimble_port.h"
#include "nimble/nimble_port_freertos.h"
#include "host/ble_hs.h"
#include "host/util/util.h"
#include "services/gap/ble_svc_gap.h"
#include "services/gatt/ble_svc_gatt.h"
 
static const char* TAG = "comms";
 
namespace {
 
// UUIDs
// NimBLE stores 128-bit UUIDs least-significant byte first
 
// 3fef7f66-b8a3-4c26-ba26-4aa6442d980b
const ble_uuid128_t kServiceUuid = BLE_UUID128_INIT(
    0x0b, 0x98, 0x2d, 0x44, 0xa6, 0x4a, 0x26, 0xba,
    0x26, 0x4c, 0xa3, 0xb8, 0x66, 0x7f, 0xef, 0x3f);
 
// 2807becc-e2e0-464b-aaf4-e6752ec49e79
const ble_uuid128_t kCounterUuid = BLE_UUID128_INIT(
    0x79, 0x9e, 0xc4, 0x2e, 0x75, 0xe6, 0xf4, 0xaa,
    0x4b, 0x46, 0xe0, 0xe2, 0xcc, 0xbe, 0x07, 0x28);
 
// e085e3fb-d793-4edc-8df9-5f8631f24f1d
const ble_uuid128_t kPauseUuid = BLE_UUID128_INIT(
    0x1d, 0x4f, 0xf2, 0x31, 0x86, 0x5f, 0xf9, 0x8d,
    0xdc, 0x4e, 0x93, 0xd7, 0xfb, 0xe3, 0x85, 0xe0);

// b8c9c0b3-3812-4fa6-8fb9-fb8cd2afa1c7
const ble_uuid128_t kBatteryUuid = BLE_UUID128_INIT(
    0xc7, 0xa1, 0xaf, 0xd2, 0x8c, 0xfb, 0xb9, 0x8f,
    0xa6, 0x4f, 0x12, 0x38, 0xb3, 0xc0, 0xc9, 0xb8);

// state
// Touched from both the super loop and the NimBLE host task.
 
const char* s_name = "Smart_Hook";
uint8_t s_ownAddrType = 0;
uint16_t s_counterHandle = 0;
uint16_t s_batteryHandle = 0;  

std::atomic<bool> s_synced{false};      // host stack ready
std::atomic<bool> s_enabled{false};     // app wants BLE on
std::atomic<bool> s_connected{false};
std::atomic<bool> s_subscribed{false};  // app enabled notifications on Counter
std::atomic<uint16_t> s_connHandle{BLE_HS_CONN_HANDLE_NONE};
std::atomic<uint32_t> s_count{0};

std::atomic<bool> s_batterySubscribed{false};  // app enabled notifications on Battery Percentage
std::atomic<uint16_t> s_batteryPct{0};

//for testing, remove when event queue implemented
Comms::Handlers s_handlers; 
 
void startAdvertising();

 
// GATT access

 
int counterAccess(uint16_t, uint16_t, ble_gatt_access_ctxt* ctxt, void*)
{
    switch (ctxt->op) {
    case BLE_GATT_ACCESS_OP_READ_CHR: { // app wants to read the count
        const uint32_t count = s_count.load();  // little-endian 
        return os_mbuf_append(ctxt->om, &count, sizeof(count)) == 0 ? 0 : BLE_ATT_ERR_INSUFFICIENT_RES;
    }
    case BLE_GATT_ACCESS_OP_WRITE_CHR: { // app wants to set the count (e.g. user changes the stitch count in the app)
        uint8_t buf[4] = {};
        uint16_t len = 0;
        if (ble_hs_mbuf_to_flat(ctxt->om, buf, sizeof(buf), &len) != 0 || len != sizeof(buf)) {
            return BLE_ATT_ERR_INVALID_ATTR_VALUE_LEN;
        }
        const uint32_t count = buf[0] | (buf[1] << 8) | (buf[2] << 16) | (uint32_t(buf[3]) << 24);
        ESP_LOGI(TAG, "count set by app: %lu", (unsigned long)count);
        //TODO: post to event queue
        // EventQueue::post({EventType::BleSetCount, count});

        //for testing, remove when event queue implemented
        if (s_handlers.onSetCount) s_handlers.onSetCount(count);

        return 0;
    }
    default:
        return BLE_ATT_ERR_UNLIKELY;
    }
}
 
int pauseAccess(uint16_t, uint16_t, ble_gatt_access_ctxt* ctxt, void*)
{
    if (ctxt->op != BLE_GATT_ACCESS_OP_WRITE_CHR) { // pause can only be read from the app, no other valid access
        return BLE_ATT_ERR_UNLIKELY;
    }
    uint8_t flag = 0;
    uint16_t len = 0;
    if (ble_hs_mbuf_to_flat(ctxt->om, &flag, sizeof(flag), &len) != 0 || len < 1) {
        return BLE_ATT_ERR_INVALID_ATTR_VALUE_LEN;
    }
 
    const bool paused = (flag == 1);
    ESP_LOGI(TAG, "BLE command: %s", paused ? "PAUSE" : "RESUME");
    // Resume = Start, Pause = Stop in the state machine. The prototype has no
    // session ID, so arg 0 means "same session" and the count is kept.


    //TODO: post to event queue
    // EventQueue::post({paused ? EventType::BleStopSession : EventType::BleStartSession, 0});

    //for testing, remove when event queue implemented
    if(paused)   s_handlers.onPause();
    else s_handlers.onResume();

    return 0;
}

int batteryAccess(uint16_t, uint16_t, ble_gatt_access_ctxt* ctxt, void*){
    if (ctxt->op != BLE_GATT_ACCESS_OP_READ_CHR){
        return BLE_ATT_ERR_UNLIKELY; // app can only read battery
    }
    const uint8_t pct = s_batteryPct.load(); 
    return os_mbuf_append(ctxt->om, &pct, sizeof(pct)) == 0 ? 0 : BLE_ATT_ERR_INSUFFICIENT_RES;
}
 
// GATT table. Filled in at init() so field order doesn't depend on the NimBLE version.
ble_gatt_chr_def s_chrs[3] = {};
ble_gatt_svc_def s_svcs[2] = {};
 
void buildGattTable()
{
    s_chrs[0].uuid = &kCounterUuid.u;
    s_chrs[0].access_cb = counterAccess;
    s_chrs[0].flags = BLE_GATT_CHR_F_READ | BLE_GATT_CHR_F_WRITE | BLE_GATT_CHR_F_NOTIFY;
    s_chrs[0].val_handle = &s_counterHandle;  // NimBLE adds the 0x2902 CCCD automatically
 
    s_chrs[1].uuid = &kPauseUuid.u;
    s_chrs[1].access_cb = pauseAccess;
    s_chrs[1].flags = BLE_GATT_CHR_F_WRITE;

    s_chrs[2].uuid = &kBatteryUuid.u; 
    s_chrs[2].access_cb = batteryAccess;
    s_chrs[2].flags = BLE_GATT_CHR_F_READ | BLE_GATT_CHR_F_NOTIFY;
    s_chrs[2].val_handle = &s_batteryHandle;
 
    // s_chrs[3] stays zeroed: end of list
 
    s_svcs[0].type = BLE_GATT_SVC_TYPE_PRIMARY;
    s_svcs[0].uuid = &kServiceUuid.u;
    s_svcs[0].characteristics = s_chrs;
    // s_svcs[1] stays zeroed: end of list
}
 
// ---------------------------------------------------------------- GAP
 
int gapEvent(ble_gap_event* event, void*)
{
    switch (event->type) {
    case BLE_GAP_EVENT_CONNECT:
        if (event->connect.status == 0) {
            s_connHandle = event->connect.conn_handle;
            s_connected = true;
            ESP_LOGI(TAG, "connected");
        if (s_handlers.onConnect) s_handlers.onConnect();
        } else {
            startAdvertising();  // connection attempt failed
        }
        break;
 
    case BLE_GAP_EVENT_DISCONNECT:
        ESP_LOGI(TAG, "disconnected (reason 0x%x)", event->disconnect.reason);
        s_connected = false;
        s_subscribed = false;
        s_connHandle = BLE_HS_CONN_HANDLE_NONE;
        s_batterySubscribed = false;
        if (s_handlers.onDisconnect) s_handlers.onDisconnect();
        startAdvertising();  // so the app can reconnect, as in the prototype
        break;
 
    case BLE_GAP_EVENT_ADV_COMPLETE:
        startAdvertising();
        break;
 
    case BLE_GAP_EVENT_SUBSCRIBE:
        if (event->subscribe.attr_handle == s_counterHandle) {
            s_subscribed = event->subscribe.cur_notify;
        } else if(event->subscribe.attr_handle == s_batteryHandle) {
            s_batterySubscribed = event->subscribe.cur_notify;
        }
        break;
 
    default:
        break;
    }
    return 0;
}
 
void startAdvertising()
{
    if (!s_synced || !s_enabled || s_connected || ble_gap_adv_active()) { //if s_enabled is not set or it's already advertising then advertising will not start
        //note: the bluetooth button longpress should triggers s_enabled
        return;
    }
 
    // Advertising packet: flags + service UUID (so the app can filter on it)
    ble_hs_adv_fields fields = {};
    fields.flags = BLE_HS_ADV_F_DISC_GEN | BLE_HS_ADV_F_BREDR_UNSUP;
    fields.uuids128 = &kServiceUuid;
    fields.num_uuids128 = 1;
    fields.uuids128_is_complete = 1;
    int rc = ble_gap_adv_set_fields(&fields);
    if (rc != 0) {
        ESP_LOGE(TAG, "adv fields rc=%d", rc);
        return;
    }
 
    // Scan response: device name (doesn't fit next to a 128-bit UUID)
    ble_hs_adv_fields rsp = {};
    rsp.name = reinterpret_cast<const uint8_t*>(s_name);
    rsp.name_len = std::strlen(s_name);
    rsp.name_is_complete = 1;
    rc = ble_gap_adv_rsp_set_fields(&rsp);
    if (rc != 0) {
        ESP_LOGE(TAG, "scan rsp fields rc=%d", rc);
        return;
    }
 
    ble_gap_adv_params params = {};
    params.conn_mode = BLE_GAP_CONN_MODE_UND;  // connectable
    params.disc_mode = BLE_GAP_DISC_MODE_GEN;  // discoverable
    rc = ble_gap_adv_start(s_ownAddrType, nullptr, BLE_HS_FOREVER, &params, gapEvent, nullptr);
    if (rc != 0) {
        ESP_LOGE(TAG, "adv start rc=%d", rc);
        return;
    }
    ESP_LOGI(TAG, "advertising as \"%s\"", s_name);
}
 
// ---------------------------------------------------------------- host
 
void onSync()
{
    ble_hs_util_ensure_addr(0);
    ble_hs_id_infer_auto(0, &s_ownAddrType);
    s_synced = true;
    startAdvertising();  // in case enable() was called before the stack was ready
}
 
void onReset(int reason)
{
    s_synced = false;
    ESP_LOGW(TAG, "host reset, reason %d", reason);
}
 
void hostTask(void*)
{
    nimble_port_run();  // returns only when nimble_port_stop() is called
    nimble_port_freertos_deinit();
}
 
}  // namespace
 
// ---------------------------------------------------------------- Comms
 
esp_err_t Comms::init(const char* deviceName)
{
    s_name = deviceName;
 
    esp_err_t err = nimble_port_init();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "nimble_port_init: %s", esp_err_to_name(err));
        return err;
    }
 
    ble_hs_cfg.sync_cb = onSync;
    ble_hs_cfg.reset_cb = onReset;
 
    ble_svc_gap_init();
    ble_svc_gatt_init();
 
    buildGattTable();
    int rc = ble_gatts_count_cfg(s_svcs);
    if (rc == 0) rc = ble_gatts_add_svcs(s_svcs);
    if (rc != 0) {
        ESP_LOGE(TAG, "GATT table rc=%d", rc);
        return ESP_FAIL;
    }
    ble_svc_gap_device_name_set(s_name);
 
    nimble_port_freertos_init(hostTask);
    return ESP_OK;
}

//for testing, remove when event queue implemented
void Comms::setHandlers(const Handlers& handlers){
    s_handlers = handlers;
}
 
void Comms::enable()
{
    if (s_enabled.exchange(true)) return;
    ESP_LOGI(TAG, "BLE on");
    startAdvertising();
}
 
void Comms::disable()
{
    if (!s_enabled.exchange(false)) return;
    ESP_LOGI(TAG, "BLE off");
    if (ble_gap_adv_active()) {
        ble_gap_adv_stop();
    }
    const uint16_t conn = s_connHandle.load();
    if (conn != BLE_HS_CONN_HANDLE_NONE) {
        ble_gap_terminate(conn, BLE_ERR_REM_USER_CONN_TERM);
    }
}
 
bool Comms::enabled() const { return s_enabled; }
 
bool Comms::connected() const { return s_connected; }
 
void Comms::publishCount(uint32_t /*sessionId*/, uint32_t count)
{
    s_count = count;  // always kept, so a read returns the latest value

    const uint16_t conn = s_connHandle.load();
    if (!s_connected || !s_subscribed || conn == BLE_HS_CONN_HANDLE_NONE) {
        ESP_LOGI(TAG, "TX count=%lu stored only (%s)", (unsigned long)count,
                 !s_connected ? "not connected" : "app not subscribed");
        return;
    }
    os_mbuf* om = ble_hs_mbuf_from_flat(&count, sizeof(count));
    if (om == nullptr) {
        ESP_LOGW(TAG, "TX count=%lu failed: no buffer", (unsigned long)count);
        return;
    }
    const int rc = ble_gatts_notify_custom(conn, s_counterHandle, om);  // takes ownership of om
    if (rc == 0) {
        ESP_LOGI(TAG, "TX count=%lu notified", (unsigned long)count);
    } else {
        ESP_LOGW(TAG, "TX count=%lu notify failed rc=%d", (unsigned long)count, rc);
    }
}

void Comms::publishBatteryPct(uint8_t pct){

    s_batteryPct = pct; 
    const uint16_t conn = s_connHandle.load();
    if (!s_connected || !s_batterySubscribed || conn == BLE_HS_CONN_HANDLE_NONE) {
        return;
    }
    os_mbuf* om = ble_hs_mbuf_from_flat(&pct, sizeof(pct));
    if (om != nullptr) {
        ble_gatts_notify_custom(conn, s_batteryHandle, om);
    }
}
 