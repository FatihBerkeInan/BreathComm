// BreathComm acquisition firmware for Arduino Uno
//
// Samples spirometer, ECG and EMG at a fixed rate (Timer1 interrupt, no drift)
// and streams one line per sample to the PC:
//
//     timestamp_ms,spiro,ecg,emg
//
// In the app: DATA / SESSION STATUS -> Source "Serial / USB", baud = BAUD below,
// columns "timestamp,spiro,ecg,emg", Timestamps "Device timestamps in milliseconds".
//
// Wiring (all sensor grounds to Arduino GND):
//   A0  <- spirometer analog output (e.g. differential-pressure sensor Vout)
//   A1  <- ECG output (e.g. AD8232 OUTPUT)
//   A2  <- EMG output (e.g. MyoWare ENV or RAW)
//   D10 <- AD8232 LO+   (optional lead-off detection)
//   D11 <- AD8232 LO-   (optional lead-off detection)

// ---------------------------------------------------------------- settings
const uint16_t SAMPLE_HZ = 500;        // 250, 500 or 1000 (must divide 1000)
const uint32_t BAUD      = 250000;     // use 500000 for SAMPLE_HZ = 1000

const uint8_t PIN_SPIRO = A0;
const uint8_t PIN_ECG   = A1;
const uint8_t PIN_EMG   = A2;
const uint8_t PIN_LO_PLUS  = 10;
const uint8_t PIN_LO_MINUS = 11;
const bool    USE_LEADOFF  = true;     // false if LO+/LO- are not wired

// Spirometer zero: averaged for 1 s at power-up / connect (keep NO airflow then).
const bool  SPIRO_REMOVE_OFFSET = true;
// Counts -> physical units (e.g. L/s). 1.0 sends integer ADC counts.
const float SPIRO_SCALE = 1.0;

// ------------------------------------------------------------ ring buffer
const uint8_t NBUF = 32;               // power of two
volatile uint32_t bufN[NBUF];
volatile int16_t  bufS[NBUF], bufE[NBUF], bufM[NBUF];
volatile bool     bufL[NBUF];
volatile uint8_t  head = 0, tail = 0;
volatile uint32_t sampleIndex = 0;
volatile uint16_t overruns = 0;
uint16_t reportedOverruns = 0;
int16_t spiroOffset = 0;

ISR(TIMER1_COMPA_vect) {
  uint8_t i = head;
  uint8_t next = (i + 1) & (NBUF - 1);
  uint32_t n = sampleIndex++;
  if (next == tail) {                  // PC not reading fast enough
    overruns++;
    return;
  }
  bufN[i] = n;
  bufS[i] = analogRead(PIN_SPIRO);
  bufE[i] = analogRead(PIN_ECG);
  bufM[i] = analogRead(PIN_EMG);
  bufL[i] = USE_LEADOFF && (digitalRead(PIN_LO_PLUS) || digitalRead(PIN_LO_MINUS));
  head = next;
}

void setup() {
  Serial.begin(BAUD);
  pinMode(PIN_LO_PLUS, INPUT);
  pinMode(PIN_LO_MINUS, INPUT);

  if (SPIRO_REMOVE_OFFSET) {
    long sum = 0;
    for (int k = 0; k < 500; k++) {
      sum += analogRead(PIN_SPIRO);
      delay(2);
    }
    spiroOffset = sum / 500;
  }
  Serial.println(F("timestamp,spiro,ecg,emg"));

  noInterrupts();
  TCCR1A = 0;
  TCCR1B = 0;
  TCNT1  = 0;
  OCR1A  = (16000000UL / 8UL / SAMPLE_HZ) - 1;   // 3999 for 500 Hz
  TCCR1B |= (1 << WGM12) | (1 << CS11);          // CTC mode, prescaler 8
  TIMSK1 |= (1 << OCIE1A);
  interrupts();
}

void loop() {
  while (tail != head) {
    uint8_t i = tail;
    Serial.print(bufN[i] * (1000UL / SAMPLE_HZ));   // ms since start
    Serial.print(',');
    int16_t s = bufS[i] - spiroOffset;
    if (SPIRO_SCALE == 1.0) Serial.print(s);
    else Serial.print(s * SPIRO_SCALE, 4);
    Serial.print(',');
    if (bufL[i]) Serial.print(F("nan"));           // ECG leads off
    else Serial.print(bufE[i]);
    Serial.print(',');
    Serial.println(bufM[i]);
    tail = (i + 1) & (NBUF - 1);
  }
  if (overruns != reportedOverruns) {                // shows up as "unparsed lines" in the app
    reportedOverruns = overruns;
    Serial.print(F("# overrun "));
    Serial.println(reportedOverruns);
  }
}
