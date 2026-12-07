// Cámara pan-tilt servovisual: recibe "dx,dy\n" por serial (115200) desde run_live.py
// y mueve dos servos para mantener la mano centrada. Control proporcional simple.
#include <Servo.h>

const int PAN_PIN = 9;
const int TILT_PIN = 10;
const float KP = 0.02;        // grados por pixel de error: AJUSTAR en pruebas
const int DEADBAND = 25;      // px: no mover si el error es pequeño
const int MIN_ANGLE = 10, MAX_ANGLE = 170;

Servo pan, tilt;
float panAngle = 90, tiltAngle = 90;

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(20);
  pan.attach(PAN_PIN);
  tilt.attach(TILT_PIN);
  pan.write(panAngle);
  tilt.write(tiltAngle);
}

void loop() {
  if (Serial.available()) {
    int dx = Serial.parseInt();
    int dy = Serial.parseInt();
    if (Serial.read() == '\n') {
      // Los signos dependen de cómo estén montados los servos: invertir si se aleja.
      if (abs(dx) > DEADBAND) panAngle -= KP * dx;
      if (abs(dy) > DEADBAND) tiltAngle += KP * dy;
      panAngle = constrain(panAngle, MIN_ANGLE, MAX_ANGLE);
      tiltAngle = constrain(tiltAngle, MIN_ANGLE, MAX_ANGLE);
      pan.write((int)panAngle);
      tilt.write((int)tiltAngle);
    }
  }
}
