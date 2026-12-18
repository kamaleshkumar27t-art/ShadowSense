import cv2
import requests
import numpy as np

camera_url = "http://10.83.31.162/stream"

print("Connecting to ShadowSense camera...")

response = None

try:
    response = requests.get(
        camera_url,
        stream=True,
        timeout=(10, None)
    )

    response.raise_for_status()

    print("Connected! Waiting for video frames...")

    bytes_data = bytearray()

    for chunk in response.iter_content(chunk_size=1024):

        if not chunk:
            continue

        bytes_data.extend(chunk)

        while True:
            start = bytes_data.find(b"\xff\xd8")

            if start == -1:
                bytes_data.clear()
                break

            end = bytes_data.find(b"\xff\xd9", start + 2)

            if end == -1:
                if start > 0:
                    del bytes_data[:start]
                break

            jpg = bytes(bytes_data[start:end + 2])
            del bytes_data[:end + 2]

            frame = cv2.imdecode(
                np.frombuffer(jpg, dtype=np.uint8),
                cv2.IMREAD_COLOR
            )

            if frame is not None:
                cv2.imshow(
                    "ShadowSense - Live Camera",
                    frame
                )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

except KeyboardInterrupt:
    print("\nCamera stopped by user.")

except requests.exceptions.RequestException as e:
    print("Camera connection error:", e)

except Exception as e:
    print("Unexpected error:", e)

finally:
    if response is not None:
        response.close()

    cv2.destroyAllWindows()

    print("Camera test finished.")