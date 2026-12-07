#include "common/include/app_queue.h"
#include "include/ui.h"
#include "esp_timer.h"

void Ui::setMode(UiMode mode){
    mode_ = mode;
    modeStartMs_ = esp_timer_get_time() / 1000; //time when Ui element enters specific mode

    // Steady states are set right away, so they're correct even before the
    // super loop starts calling tick() (e.g. during BOOT).
    power_.set(mode_ != UiMode::Off);
    ble_.set(mode_ == UiMode::Connected || mode_ == UiMode::Advertising);
}

void Ui::tick(int64_t currentMs){
    if(pwrBtn_.update(currentMs) == Button::Event::LongPress ){
        //post button press
        app_event_t ev = {}; 
        ev.type = EVT_PWR_LONG_PRESS;
        app_queue_post(&ev);
    }
    if(bleBtn_.update(currentMs) == Button::Event::LongPress){
        //post button press
        app_event_t ev = {}; 
        ev.type = EVT_BLE_LONG_PRESS;
        app_queue_post(&ev);
    }

    //set the led to blinking if advertising
    if (mode_ == UiMode::Advertising){
        const int64_t t = currentMs - modeStartMs_; 
        ble_.set((t % kBlinkPeriodMs) < kBlinkPeriodMs / 2); //ensures blinking starts with on cycle when advertising starts
    }
}