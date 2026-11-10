// BreathComm buffered acquisition -- Arduino UNO R4 Minima / Renesas core.
// A0 = respiratory belt, A2 = EMG, A4 = spirometer. Common sensor ground.
// Raw 14-bit ADC counts; no integration, filtering, or startup subtraction.
// CSV (one sample row per line): timestamp_ms,spiro,emg,resp_belt
// Each channel: 1200 Hz. USB Serial: 500000 baud. App time scale: 0.001.
// Starts automatically when a USB serial reader connects; no Start required.
// Optional newline commands: Start, Stop, Status, What is your name?,
//                          What are your data IDs?
// Diagnostic lines begin with '#'; # ERROR must be treated as data loss/failure.

#include <Arduino.h>
#include <FspTimer.h>
#include <stdio.h>
#include <string.h>

constexpr uint32_t BAUD = 500000;
constexpr uint16_t SAMPLE_HZ = 1200;  // per channel
constexpr uint8_t ADC_BITS = 14;
constexpr uint8_t PINS[] = {A0, A2, A4};
constexpr uint8_t CHANNELS = sizeof(PINS) / sizeof(PINS[0]);
constexpr uint32_t TIMER_HZ = uint32_t(SAMPLE_HZ) * CHANNELS;
// Core 1.6.0: timekeeping priority 8, native USB priority 12 (lower = earlier).
// Let the short ADC callback preempt USB transfers without delaying the clock.
constexpr uint8_t SAMPLE_IRQ_PRIORITY = 9;
constexpr uint16_t BUFFER_ROWS = 512; // 511 usable rows, about 426 ms at 1200 Hz
static_assert((BUFFER_ROWS & (BUFFER_ROWS - 1)) == 0, "Buffer must be power of two");
static_assert(TIMER_HZ <= 7200, "Reduce rate or channel count");

struct Sample {
  uint64_t timeUs;
  uint16_t belt;
  uint16_t emg;
  uint16_t spiro;
};
volatile Sample samples[BUFFER_ROWS];
volatile uint16_t writeIndex = 0, readIndex = 0;
volatile uint32_t droppedRows = 0, lateTicks = 0, maxIsrUs = 0;
volatile uint32_t maxTickGapUs = 0;
FspTimer adcTimer;
bool timerReady = false, running = false, hostWasConnected = false;
uint32_t reportedDrops = 0, reportedLateTicks = 0;
uint8_t channelIndex = 0;
Sample staging = {};
uint32_t previousMicros = 0;
uint64_t elapsedUs = 0;

// ISR: one retained conversion per tick, followed by a discarded conversion
// on the NEXT channel for input settling. No USB, strings, allocation or RMS.
// A0/A2/A4 are staggered by ~278 us; one row spans ~556 us, not simultaneous.
void sampleTick(timer_callback_args_t *) {
  uint32_t now = micros();
  uint32_t delta = now - previousMicros; // unsigned subtraction handles micros wrap
  previousMicros = now;
  elapsedUs += delta;                   // extend time beyond the 32-bit rollover
  if (delta > maxTickGapUs) maxTickGapUs = delta;
  if (delta > (1500000UL / TIMER_HZ)) ++lateTicks;
  if (channelIndex == 0) staging.timeUs = elapsedUs;
  uint16_t value = uint16_t(analogRead(PINS[channelIndex]));
  if (channelIndex == 0) staging.belt = value;
  else if (channelIndex == 1) staging.emg = value;
  else staging.spiro = value;

  channelIndex = (channelIndex + 1) % CHANNELS;
  analogRead(PINS[channelIndex]); // discard settling conversion
  if (channelIndex == 0) {
    uint16_t next = (writeIndex + 1) & (BUFFER_ROWS - 1);
    if (next == readIndex) {
      ++droppedRows; // drop newest row; never overwrite an unread row
    } else {
      samples[writeIndex].timeUs = staging.timeUs;
      samples[writeIndex].belt = staging.belt;
      samples[writeIndex].emg = staging.emg;
      samples[writeIndex].spiro = staging.spiro;
      writeIndex = next; // publish ONLY after the entire row is complete
    }
  }
  uint32_t duration = micros() - now;
  if (duration > maxIsrUs) maxIsrUs = duration;
}

bool configureTimer() {
  uint8_t type = GPT_TIMER;
  int8_t index = FspTimer::get_available_timer(type);
  if (index < 0) {
    index = FspTimer::get_available_timer(type, true);
    if (index < 0) return false;
    FspTimer::force_use_of_pwm_reserved_timer();
  }
  return adcTimer.begin(TIMER_MODE_PERIODIC, type, index, float(TIMER_HZ),
                        0.0f, sampleTick)
      && adcTimer.setup_overflow_irq(SAMPLE_IRQ_PRIORITY)
      && adcTimer.open();
}

void startSampling() {
  if (running) return; // Start is idempotent; never reset a live timestamp stream
  if (!timerReady) {
    Serial.println(F("# ERROR timer_initialization_failed"));
    return;
  }
  // The timer is stopped here. No shared partial row can be published.
  writeIndex = readIndex = 0;
  channelIndex = 0;
  previousMicros = micros();
  analogRead(PINS[0]);
  if (!adcTimer.start()) {
    Serial.println(F("# ERROR timer_start_failed"));
    return;
  }
  running = true;
}

void stopSampling() {
  if (running && !adcTimer.stop()) {
    Serial.println(F("# ERROR timer_stop_failed"));
    return;
  }
  running = false;
  writeIndex = readIndex = 0;
}

void reportStatus() {
  noInterrupts();
  uint32_t drops = droppedRows, late = lateTicks, duration = maxIsrUs, gap = maxTickGapUs;
  uint16_t queued = (writeIndex - readIndex) & (BUFFER_ROWS - 1);
  interrupts();
  char line[192];
  snprintf(line, sizeof(line),
      "# STATUS sample_hz=%u adc_bits=%u running=%u queued=%u dropped=%lu late_ticks=%lu max_isr_us=%lu max_tick_gap_us=%lu",
      unsigned(SAMPLE_HZ), unsigned(ADC_BITS), unsigned(running), unsigned(queued),
      (unsigned long)drops, (unsigned long)late, (unsigned long)duration, (unsigned long)gap);
  Serial.println(line);
}

void handleCommand(const char *command) {
  if (!strcmp(command, "Start") || !strcmp(command, "START")) startSampling();
  else if (!strcmp(command, "Stop") || !strcmp(command, "STOP")) stopSampling();
  else if (!strcmp(command, "Status") || !strcmp(command, "STATUS")) reportStatus();
  else if (!strcmp(command, "What is your name?"))
    Serial.println(F("# INFO BreathComm_R4_Buffered_v1.1"));
  else if (!strcmp(command, "What are your data IDs?"))
    Serial.println(F("# INFO timestamp_ms,spiro_A4,emg_A2,resp_belt_A0"));
  else Serial.println(F("# INFO unknown_command"));
}

void readCommands() {
  static char command[64];
  static uint8_t length = 0;
  static bool tooLong = false;
  // Bound work per loop so incoming commands cannot starve sample output.
  for (uint8_t count = 0; count < 64 && Serial.available(); ++count) {
    char c = char(Serial.read());
    if (c == '\r') continue;
    if (c == '\n') {
      command[length] = '\0';
      if (tooLong) Serial.println(F("# INFO command_too_long"));
      else if (length) handleCommand(command);
      length = 0;
      tooLong = false;
    } else if (length < sizeof(command) - 1) command[length++] = c;
    else tooLong = true;
  }
}

void formatTimestamp(char *output, uint64_t timeUs) {
  // Avoid relying on embedded printf's optional long-long formatting support.
  uint64_t wholeMs = timeUs / 1000;
  char reverse[21];
  uint8_t digits = 0;
  do {
    reverse[digits++] = char('0' + wholeMs % 10);
    wholeMs /= 10;
  } while (wholeMs);
  uint8_t pos = 0;
  while (digits) output[pos++] = reverse[--digits];
  output[pos++] = '.';
  uint16_t fraction = timeUs % 1000;
  output[pos++] = char('0' + fraction / 100);
  output[pos++] = char('0' + (fraction / 10) % 10);
  output[pos++] = char('0' + fraction % 10);
  output[pos] = '\0';
}

void setup() {
  Serial.begin(BAUD);
  analogReadResolution(ADC_BITS);
  // Initialize pin routing / ADC before calling analogRead from the interrupt.
  for (uint8_t pin : PINS) analogRead(pin);
  timerReady = configureTimer();
  pinMode(LED_BUILTIN, OUTPUT);
}

void loop() {
  bool connected = bool(Serial);
  if (!connected) {
    if (hostWasConnected) stopSampling();
    hostWasConnected = false;
    return;
  }
  if (!hostWasConnected) {
    hostWasConnected = true;
    Serial.println(F("# INFO BreathComm_R4_Buffered_v1.1 sample_hz=1200 adc_bits=14"));
    Serial.println(F("timestamp,spiro,emg,resp_belt"));
    startSampling();
  }
  readCommands();
  digitalWrite(LED_BUILTIN, running ? HIGH : LOW);

  // Report acquisition faults explicitly before delivering more sample rows.
  uint32_t drops = droppedRows, late = lateTicks;
  if (drops != reportedDrops) {
    reportedDrops = drops;
    Serial.print(F("# ERROR buffer_overrun dropped_rows=")); Serial.println(drops);
  }
  if (late != reportedLateTicks) {
    reportedLateTicks = late;
    Serial.print(F("# ERROR sampling_deadline_missed late_ticks=")); Serial.println(late);
  }
  // Up to four rows per pass. No sample is removed until USB can accept a row.
  // This bounds formatting work and gives commands / connection checks time.
  for (uint8_t count = 0; count < 4; ++count) {
    if (readIndex == writeIndex || Serial.availableForWrite() < 64) break;
    Sample row;
    noInterrupts();
    row.timeUs = samples[readIndex].timeUs;
    row.belt = samples[readIndex].belt;
    row.emg = samples[readIndex].emg;
    row.spiro = samples[readIndex].spiro;
    readIndex = (readIndex + 1) & (BUFFER_ROWS - 1);
    interrupts();
    char line[64];
    char timestamp[28];
    formatTimestamp(timestamp, row.timeUs);
    // Keep sub-ms precision without float rounding or a 71-minute wrap.
    int size = snprintf(line, sizeof(line), "%s,%u,%u,%u\n", timestamp,
        unsigned(row.spiro), unsigned(row.emg), unsigned(row.belt));
    if (size <= 0 || size >= int(sizeof(line))
        || Serial.write((const uint8_t *)line, size) != size) {
      Serial.println(F("# ERROR usb_write_failed"));
      break;
    }
  }
}
