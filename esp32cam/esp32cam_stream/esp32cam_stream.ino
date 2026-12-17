/*
  ShadowSense - ESP32-CAM firmware (AI Thinker module)
  ----------------------------------------------------
  What it does
    * Connects to your Wi-Fi.
    * Port 80 : status page at  http://<ESP32-IP>/
    * Port 81 : MJPEG video at  http://<ESP32-IP>:81/stream

  Why two ports?
    The ESP32 web server handles one request at a time. A video stream never
    ends, so it would block the status page. The stream therefore has its own
    server on port 81. Your Python backend keeps ONE connection to /stream.
    Do not open /stream in a browser at the same time as the backend.

  Arduino IDE board settings (Tools menu)
    Board            : "AI Thinker ESP32-CAM"   (esp32 by Espressif Systems)
    PSRAM            : Enabled
    Partition Scheme : "Huge APP (3MB No OTA/1MB SPIFFS)"  (or Default 4MB)
    Upload Speed     : 115200
    Port             : the COM port of the ESP32-CAM-MB programmer
    Works with Espressif Arduino core 2.0.x and 3.x.

  Before uploading: set WIFI_SSID and WIFI_PASSWORD below (2.4 GHz Wi-Fi only).
*/

#include "esp_camera.h"
#include "esp_http_server.h"
#include <WiFi.h>

// ----------------------------- USER SETTINGS -----------------------------
const char *WIFI_SSID     = "YOUR_WIFI_NAME";
const char *WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const uint32_t WIFI_TIMEOUT_MS = 20000;   // give up and reboot after 20 s
// -------------------------------------------------------------------------

// AI Thinker ESP32-CAM pin map
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22
#define FLASH_LED_GPIO_NUM 4   // bright white LED on the board; kept OFF

static const char *STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=shadowsenseframe";
static const char *STREAM_BOUNDARY     = "\r\n--shadowsenseframe\r\n";
static const char *STREAM_PART         = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

httpd_handle_t statusServer = NULL;
httpd_handle_t streamServer = NULL;

// ---------------------------- Camera setup -------------------------------
bool initCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk  = XCLK_GPIO_NUM;
  config.pin_pclk  = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href  = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn  = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.grab_mode    = CAMERA_GRAB_LATEST;   // always send the newest frame

  if (psramFound()) {
    config.frame_size   = FRAMESIZE_VGA;      // 640x480: good balance for YOLO
    config.jpeg_quality = 12;                 // 0-63, lower = better quality
    config.fb_count     = 2;                  // double buffering
    config.fb_location  = CAMERA_FB_IN_PSRAM;
  } else {
    config.frame_size   = FRAMESIZE_QVGA;     // 320x240 without PSRAM
    config.jpeg_quality = 15;
    config.fb_count     = 1;
    config.fb_location  = CAMERA_FB_IN_DRAM;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed (error 0x%x)\n", err);
    return false;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (s != NULL) {
    // Helps a little in dim rooms: automatic exposure "night" mode + higher gain.
    // More gain also means more noise. It cannot add detail the sensor never saw.
    s->set_exposure_ctrl(s, 1);
    s->set_gain_ctrl(s, 1);
    s->set_aec2(s, 1);
    s->set_gainceiling(s, GAINCEILING_8X);
  }
  return true;
}

// ------------------------------ Handlers ---------------------------------
static esp_err_t index_handler(httpd_req_t *req) {
  char page[1100];
  sensor_t *s = esp_camera_sensor_get();
  int framesize = s ? s->status.framesize : -1;
  snprintf(page, sizeof(page),
    "<!DOCTYPE html><html><head><meta charset='utf-8'><title>ShadowSense camera</title>"
    "<meta name='viewport' content='width=device-width,initial-scale=1'>"
    "<style>body{font-family:Segoe UI,Arial,sans-serif;background:#050b1a;color:#e6f1ff;padding:24px}"
    "h1{color:#22d3ee}code{background:#0b1630;padding:2px 6px;border-radius:4px}</style></head><body>"
    "<h1>ShadowSense camera node</h1>"
    "<p>Status: <b>camera running</b></p>"
    "<p>IP address: <code>%s</code></p>"
    "<p>Stream URL for the backend: <code>http://%s:81/stream</code></p>"
    "<p>Wi-Fi signal: %d dBm &nbsp; Uptime: %lu s &nbsp; Free heap: %u bytes &nbsp; PSRAM: %s</p>"
    "<p>Frame size code: %d</p>"
    "<p>Only one client can watch the stream at a time. Let the ShadowSense backend connect to it.</p>"
    "</body></html>",
    WiFi.localIP().toString().c_str(), WiFi.localIP().toString().c_str(),
    WiFi.RSSI(), (unsigned long)(millis() / 1000), (unsigned)ESP.getFreeHeap(),
    psramFound() ? "yes" : "no", framesize);
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, page, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t stream_handler(httpd_req_t *req) {
  esp_err_t res = httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
  if (res != ESP_OK) return res;
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  char partHeader[64];
  while (true) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("Camera capture failed; closing stream so the client reconnects");
      res = ESP_FAIL;
    } else {
      res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY));
      if (res == ESP_OK) {
        size_t hlen = snprintf(partHeader, sizeof(partHeader), STREAM_PART, (unsigned)fb->len);
        res = httpd_resp_send_chunk(req, partHeader, hlen);
      }
      if (res == ESP_OK) {
        res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);
      }
      esp_camera_fb_return(fb);   // always hand the buffer back
    }
    if (res != ESP_OK) break;     // client went away or capture failed
  }
  return res;
}

bool startServers() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();

  httpd_uri_t indexUri  = { "/",       HTTP_GET, index_handler,  NULL };
  httpd_uri_t streamUri = { "/stream", HTTP_GET, stream_handler, NULL };

  config.server_port = 80;
  if (httpd_start(&statusServer, &config) != ESP_OK) return false;
  httpd_register_uri_handler(statusServer, &indexUri);

  config.server_port = 81;
  config.ctrl_port  += 1;          // second server needs its own control port
  if (httpd_start(&streamServer, &config) != ESP_OK) return false;
  httpd_register_uri_handler(streamServer, &streamUri);
  return true;
}

// -------------------------------- Setup ----------------------------------
void rebootWithMessage(const char *msg) {
  Serial.println(msg);
  Serial.println("Rebooting in 10 seconds...");
  delay(10000);
  ESP.restart();
}

void setup() {
  Serial.begin(115200);
  Serial.println();
  Serial.println("ShadowSense ESP32-CAM starting");

  pinMode(FLASH_LED_GPIO_NUM, OUTPUT);
  digitalWrite(FLASH_LED_GPIO_NUM, LOW);

  if (!initCamera()) {
    rebootWithMessage("ERROR: camera failed to start. Check the camera ribbon cable and the board settings.");
  }

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);            // Wi-Fi power saving causes stutter
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi-Fi");
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED) {
    if (millis() - t0 > WIFI_TIMEOUT_MS) {
      rebootWithMessage("\nERROR: Wi-Fi connection timed out. Check SSID, password and that the network is 2.4 GHz.");
    }
    delay(500);
    Serial.print(".");
  }
  Serial.println();

  if (!startServers()) {
    rebootWithMessage("ERROR: could not start the web servers.");
  }

  Serial.println("Camera ready.");
  Serial.print("IP address : ");  Serial.println(WiFi.localIP());
  Serial.print("Status page: http://"); Serial.print(WiFi.localIP()); Serial.println("/");
  Serial.print("Stream URL : http://"); Serial.print(WiFi.localIP()); Serial.println(":81/stream");
}

void loop() {
  // Re-join Wi-Fi if the router drops us. Streaming runs in the server tasks.
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Wi-Fi lost, reconnecting...");
    WiFi.disconnect();
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    uint32_t t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < WIFI_TIMEOUT_MS) delay(500);
  }
  delay(5000);
}
