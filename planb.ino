#include <Arduino.h>

const uint32_t FS = 2000;
const uint32_t N = 16000;  // 8 seconds
uint16_t samples[N];       // 32 KB

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  pinMode(PA0, INPUT);
  delay(1500);
  Serial.println("READY");
}

void loop() {
  if (Serial.available() > 0 && Serial.read() == 'R') {
    uint32_t next = micros();
    const uint32_t interval = 1000000UL / FS;

    for (uint32_t i = 0; i < N; i++) {
      while ((int32_t)(micros() - next) < 0) {
      }
      samples[i] = analogRead(PA0);
      next += interval;
    }

    Serial.write((uint8_t*)samples, sizeof(samples));
  }
}