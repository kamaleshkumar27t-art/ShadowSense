import requests
import cv2
import numpy as np

url = "http://10.144.155.162/stream"

print("Connecting to ESP32...")
r = requests.get(url, stream=True, timeout=(10, 20))
print("HTTP STATUS:", r.status_code)

buffer = bytearray()

for chunk in r.iter_content(chunk_size=2048):
    buffer.extend(chunk)

    start = buffer.find(b'\xff\xd8')
    end = buffer.find(b'\xff\xd9', start + 2) if start >= 0 else -1

    if start >= 0 and end >= 0:
        jpg = bytes(buffer[start:end + 2])
        frame = cv2.imdecode(
            np.frombuffer(jpg, dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        print("FRAME:", None if frame is None else frame.shape)
        break
else:
    print("No JPEG frame received.")

r.close()
