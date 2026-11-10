// Miuzei MS18 positional servo: move to maximum commanded angle and hold.
// Signal: D9. Connect servo ground to Arduino GND.
// This is an angle command, not torque control or continuous rotation.
#include <Servo.h>

constexpr uint8_t SERVO_PIN = 9;
constexpr int MAX_ANGLE = 180;
Servo motor;

void setup() {
  // Use the Servo library's default pulse limits; do not force extra travel.
  motor.write(MAX_ANGLE);
  motor.attach(SERVO_PIN);
}

void loop() {
  // Servo library continues sending pulses to hold the commanded position.
}
