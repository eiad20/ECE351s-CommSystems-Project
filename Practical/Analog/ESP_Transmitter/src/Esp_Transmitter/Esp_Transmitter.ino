/* ============================================================================
   ECE 351s Practical Project (I) - Part A: Digital AM Signal Generator
   Target Board : ESP32 DevKit (30-pin Dev Module, Arduino-ESP32 Core v3.x)
   Serial Setup : 115200 baud

   OVERVIEW:
   Generates a jitter-free 1 kHz analog sine wave via a 50 kHz hardware timer
   ISR + built-in 8-bit DAC, a 50% duty-cycle RF carrier via LEDC, and includes
   a hardware pulse counter (PCNT) and analog node probe for circuit verification.

   1. SIGNAL OUTPUTS (3.3V Logic — Connect to your external modulator circuit):
      (Pin positions assume a standard 30-pin DevKit with USB port at the bottom)

      - Board Label: D27 (or G27/ 27) | GPIO 27 | Right side, 7th pin from top
        Function   : RF Carrier Square Wave (0 to 3.3V, exact 50% duty cycle)
                     Default = 1.000 MHz (tunable from 600 kHz to 1.600 MHz
                     in 50 kHz steps).

      - Board Label: D25 (or G25 / 25) | GPIO 25 | Left side, 8th pin from top
        Function   : 1 kHz Analog Audio Sine Wave (Built-in DAC1, 0 to 3.3V)
                     Centered at ~1.65V DC (ISR-paced at 50 kHz for zero jitter).

      - Board Label: D26 (or G26 / 26) | GPIO 26 | Left side, 9th pin from top
        Function   : 1 kHz Reference Square Wave (0 to 3.3V)
                     Phase-locked to the audio sine wave; use as oscilloscope trigger.

      - Board Label: GND               | Ground  | Either side, 2nd pin from bottom
        Function   : Common ground — must connect to your breadboard/modulator GND.

   2. BUILT-IN DIAGNOSTIC PROBES (Optional — 3.3V MAX! Never feed >3.3V into ESP32):
      - Board Label: D34 (or G34 / 34) | GPIO 34 | Left side, 4th pin from top
        Function   : Hardware Pulse Counter (PCNT) Frequency Meter (up to 1.6 MHz)
                     Jumper D27 -> D34 to verify the RF carrier frequency.

      - Board Label: D35 (or G35 / 35) | GPIO 35 | Left side, 5th pin from top
        Function   : Analog Node Probe (12-bit ADC, 0 to 3.3V)
                     Connect to your filter or envelope detector output to read
                     Peak-to-Peak voltage (Vpp), DC mean voltage, and frequency.

   3. SERIAL MONITOR CONTROLS (Send single characters at 115200 baud):
      '+' / '-' : Increase or decrease 1 kHz sine wave amplitude (0 to 127)
      'm'       : Mute / unmute the 1 kHz audio tone (remembers previous level)
      'c'       : Toggle RF carrier ON or OFF (holds D27 / GPIO 27 LOW when OFF)
      '<' / '>' : Shift carrier frequency DOWN ('<') or UP ('>') by 50 kHz
                  between 600 kHz and 1.600 MHz.
      'p'       : Print current carrier frequency, amplitude, and D34 reading.
   ============================================================================ */

#include <Arduino.h>
#include "soc/rtc_io_reg.h"
#include "soc/gpio_struct.h"
#include "driver/pulse_cnt.h"

// ---- Pin Definitions -------------------------------------------------------
const uint8_t PIN_CARRIER = 27;   // LEDC hardware RF carrier output
const uint8_t PIN_AUDIO   = 25;   // Built-in DAC1: real analog 1 kHz sine wave
const uint8_t PIN_REF     = 26;   // 1 kHz square-wave oscilloscope trigger
const uint8_t PIN_COUNT   = 34;   // PCNT input (jumper from D27 to verify fc)
const uint8_t PIN_PROBE   = 35;   // ADC1 input (3.3V max analog circuit probe)

// ---- Carrier & Counter Settings --------------------------------------------
const uint32_t FREQ_MIN_HZ  = 600000;   // 600 kHz
const uint32_t FREQ_MAX_HZ  = 1600000;  // 1.600 MHz
const uint32_t FREQ_STEP_HZ = 50000;    // 50 kHz tuning step
const uint32_t GATE_US      = 20000;    // 20 ms gate window (max 32,000 counts @ 1.6 MHz)

// ---- 50-Sample Sine Lookup Table in DRAM (50 samples @ 50 kHz ISR = 1 kHz) -
DRAM_ATTR const int8_t sineTab[50] = {
     0,   16,   32,   47,   61,   75,   87,   98,  107,  115,
   121,  125,  127,  127,  125,  121,  115,  107,   98,   87,
    75,   61,   47,   32,   16,    0,  -16,  -32,  -47,  -61,
   -75,  -87,  -98, -107, -115, -121, -125, -127, -127, -125,
  -121, -115, -107,  -98,  -87,  -75,  -61,  -47,  -32,  -16
};

// ---- Runtime State Variables -----------------------------------------------
uint32_t         carrierHz = 1000000;   // Default 1.000 MHz
bool             carrierOn = true;
volatile uint8_t ampScale  = 96;        // Current sine amplitude (0..127)
uint8_t          savedAmp  = 96;        // Stores amplitude before muting
bool             muted     = false;
volatile uint8_t sineIdx   = 0;
float            measHz    = 0.0f;      // Latest frequency reading from GPIO 34

hw_timer_t *audioTimer = NULL;

// ---- Pulse Counter Handles (ESP-IDF v5 / pulse_cnt.h) --------------------
static pcnt_unit_handle_t pcntUnit = NULL;
static pcnt_channel_handle_t pcntChan = NULL;

// ---- Hardware Timer ISR: Fast, ISR-Safe 50 kHz Audio Update ----------------
void IRAM_ATTR onAudioTimer() {
  uint8_t dacVal = 128 + (int8_t)(((int16_t)ampScale * sineTab[sineIdx]) >> 7);

  // Direct register write to DAC1 (GPIO 25)
  SET_PERI_REG_BITS(RTC_IO_PAD_DAC1_REG, RTC_IO_PDAC1_DAC, dacVal, RTC_IO_PDAC1_DAC_S);

  // Direct register toggle for GPIO 26 -> 1 kHz reference square wave
  if (sineIdx == 0)       GPIO.out_w1ts = (1UL << PIN_REF);
  else if (sineIdx == 25) GPIO.out_w1tc = (1UL << PIN_REF);

  sineIdx++;
  if (sineIdx >= 50) sineIdx = 0;
}

// ---- Hardware Pulse Counter (PCNT) on GPIO 34 ------------------------------
void setupCounter() {
  pcnt_unit_config_t unitCfg = {};
  unitCfg.low_limit  = -1;   // driver requires a negative low limit
  unitCfg.high_limit = 32767;
  pcnt_new_unit(&unitCfg, &pcntUnit);

  // ~125 ns glitch filter (equivalent to 10 APB cycles at 80 MHz)
  pcnt_glitch_filter_config_t filterCfg = {};
  filterCfg.max_glitch_ns = 125;
  pcnt_unit_set_glitch_filter(pcntUnit, &filterCfg);

  pcnt_chan_config_t chanCfg = {};
  chanCfg.edge_gpio_num  = PIN_COUNT;
  chanCfg.level_gpio_num = -1;
  pcnt_new_channel(pcntUnit, &chanCfg, &pcntChan);

  // Count rising edges, ignore falling edges, ignore control level
  pcnt_channel_set_edge_action(pcntChan, PCNT_CHANNEL_EDGE_ACTION_INCREASE, PCNT_CHANNEL_EDGE_ACTION_HOLD);
  pcnt_channel_set_level_action(pcntChan, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_KEEP);

  pcnt_unit_enable(pcntUnit);
  pcnt_unit_clear_count(pcntUnit);
}

float measureHz(uint32_t gateUs) {
  pcnt_unit_clear_count(pcntUnit);
  uint32_t t0 = micros();
  pcnt_unit_start(pcntUnit);
  delayMicroseconds(gateUs);
  pcnt_unit_stop(pcntUnit);
  uint32_t t1 = micros();

  int counts = 0;
  pcnt_unit_get_count(pcntUnit, &counts);
  if (counts < 0) counts = 0;
  return (float)counts * 1000000.0f / (float)(t1 - t0);
}

// ---- Analog Circuit Probe on GPIO 35 (12-bit ADC: 0..4095 -> 0..3.3V) -------
void measureProbe(float &vpp, float &meanV, float &freq) {
  const uint16_t N = 256;
  uint16_t mn = 4095, mx = 0;
  uint32_t sum = 0;

  for (uint16_t i = 0; i < N; i++) {
    uint16_t v = analogRead(PIN_PROBE);
    if (v < mn) mn = v;
    if (v > mx) mx = v;
    sum += v;
  }

  uint16_t mid  = (mn + mx) / 2;
  uint16_t hyst = (mx - mn) / 8 + 4;
  uint16_t hiTh = mid + hyst;
  uint16_t loTh = (mid > hyst) ? (mid - hyst) : 0;

  uint32_t crossings = 0;
  bool above = false;
  uint32_t t0 = micros();
  for (uint16_t i = 0; i < N; i++) {
    uint16_t v = analogRead(PIN_PROBE);
    if (!above && v > hiTh) { above = true; crossings++; }
    else if (above && v < loTh) { above = false; }
  }
  uint32_t dt = micros() - t0;

  vpp   = (mx - mn) * 3.3f / 4095.0f;
  meanV = (float)sum / (float)N * 3.3f / 4095.0f;
  freq  = dt ? (float)crossings * 1000000.0f / (float)dt : 0.0f;
}

// ---- Carrier & Serial Helpers ----------------------------------------------
void applyCarrier() {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  if (carrierOn) {
    ledcChangeFrequency(PIN_CARRIER, carrierHz, 2);
    ledcWrite(PIN_CARRIER, 2);    // 2 out of 4 = exact 50% duty cycle
  } else {
    ledcWrite(PIN_CARRIER, 0);    // Hold carrier pin LOW
  }
#else
  if (carrierOn) {
    ledcSetup(0, carrierHz, 2);   // Channel 0, 2-bit resolution
    ledcWrite(0, 2);              // 2 out of 4 = exact 50% duty cycle
  } else {
    ledcWrite(0, 0);              // Hold carrier pin LOW
  }
#endif
}

void printStatus() {
  Serial.print("Carrier: ");
  if (carrierOn) {
    Serial.print(carrierHz / 1000.0, 1);
    Serial.print(" kHz");
  } else {
    Serial.print("OFF");
  }
  Serial.print(" | Audio: ");
  Serial.print(ampScale);
  Serial.print("/127");
  if (muted) Serial.print(" (muted)");
  Serial.print(" | D34: ");
  Serial.print(measHz, 0);
  Serial.println(" Hz");
}

void handleSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    bool changed = true;

    if (c == '+' && !muted) {
      int v = ampScale + 8;
      ampScale = (v > 127) ? 127 : v;
    } else if (c == '-' && !muted) {
      int v = ampScale - 8;
      ampScale = (v < 0) ? 0 : v;
    } else if (c == 'm') {
      if (!muted) { savedAmp = ampScale; ampScale = 0; muted = true; }
      else        { ampScale = savedAmp; muted = false; }
    } else if (c == 'c') {
      carrierOn = !carrierOn;
      applyCarrier();
    } else if (c == '>' && carrierHz < FREQ_MAX_HZ) {
      carrierHz += FREQ_STEP_HZ;
      applyCarrier();
    } else if (c == '<' && carrierHz > FREQ_MIN_HZ) {
      carrierHz -= FREQ_STEP_HZ;
      applyCarrier();
    } else if (c != 'p') {
      changed = false;
    }

    if (changed) printStatus();
  }
}

// ---- Setup & Main Loop -----------------------------------------------------
void setup() {
  Serial.begin(115200);
  pinMode(PIN_REF, OUTPUT);
  digitalWrite(PIN_REF, LOW);
  analogReadResolution(12);

  // Enable DAC1 (GPIO 25) once so the ISR can write directly to its register
  dacWrite(PIN_AUDIO, 128);

  // Attach LEDC once at 2-bit resolution (duty 2/4 = unambiguous 50% square wave)
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(PIN_CARRIER, carrierHz, 2);
  ledcWrite(PIN_CARRIER, 2);
#else
  ledcSetup(0, carrierHz, 2);
  ledcAttachPin(PIN_CARRIER, 0);
  ledcWrite(0, 2);
#endif

  // Initialize hardware Pulse Counter on GPIO 34
  setupCounter();

  Serial.println("ECE 351s AM Transmitter (ESP32) Ready");
  printStatus();

  // Configure 1 MHz hardware timer (1 us/tick) -> alarm every 20 ticks = 50 kHz ISR
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  audioTimer = timerBegin(1000000);
  timerAttachInterrupt(audioTimer, &onAudioTimer);
  timerAlarm(audioTimer, 20, true, 0);
#else
  audioTimer = timerBegin(0, 80, true);             // Timer 0, 80 MHz / 80 = 1 MHz, count up
  timerAttachInterrupt(audioTimer, &onAudioTimer, true);
  timerAlarmWrite(audioTimer, 20, true);            // 20 us = 50 kHz, auto-reload
  timerAlarmEnable(audioTimer);
#endif
}

void loop() {
  handleSerial();

  measHz = measureHz(GATE_US);    // Hardware pulse count on D34 (GPIO 34)

  static unsigned long lastPrint = 0;
  if (millis() - lastPrint >= 1000) {
    lastPrint = millis();
    float vpp, meanV, freq;
    measureProbe(vpp, meanV, freq);

    Serial.print("A");
    Serial.print(ampScale);
    if (muted) Serial.print(" muted");
    Serial.print(" | D34 ");
    Serial.print(measHz, 0);
    Serial.print(" Hz | D35 Vpp ");
    Serial.print(vpp, 2);
    Serial.print(" V, mean ");
    Serial.print(meanV, 2);
    Serial.print(" V, ");
    Serial.print(freq, 0);
    Serial.println(" Hz");
  }

  delay(50);
}