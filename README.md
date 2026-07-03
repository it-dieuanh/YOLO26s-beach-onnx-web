# YOLO26 ONNX iPhone Demo

A Vite app that runs a custom YOLO26s beach-person detector locally in Safari with ONNX Runtime Web and single-threaded WebAssembly.

The validated model is already bundled at `public/models/best.onnx`:

- Model: YOLO26s detection
- Class: `{0: "Person"}`
- Input: `[1, 3, 640, 640]`
- Output: `[1, 300, 6]`
- ONNX size: about 38 MB

The deployed server only sends the static app and model to Safari. Image preprocessing and inference happen on the iPhone; the selected image is not uploaded.

## Use on iPhone 15

There are two ways to open the app on the iPhone.

### Option 1: Test from your Windows PC over Wi-Fi

Use this for quick testing without deploying the app.

1. Connect the Windows PC and iPhone to the same Wi-Fi network.
2. On the PC, open PowerShell in this project folder.
3. Install dependencies and start Vite on the local network:

```powershell
npm install
npm run dev -- --host 0.0.0.0
```

4. Vite should print a `Network` address such as `http://192.168.1.20:5173/`.
5. If it does not, run `ipconfig`, find the Wi-Fi adapter's `IPv4 Address`, and construct the URL as `http://YOUR_PC_IP:5173/`.
6. Allow Node.js through Windows Firewall for **Private networks** if Windows asks.
7. Open that network URL in Safari on the iPhone.

Do not open `http://127.0.0.1:5173/` on the iPhone. On the phone, `127.0.0.1` means the phone itself, not the Windows PC. Keep the PC awake and the Vite terminal running during this test.

### Option 2: Deploy for access anywhere

This is the recommended setup. It gives the iPhone a stable HTTPS URL and does not require the PC to remain on.

#### Vercel

1. Push this project, including `public/models/best.onnx`, to a Git repository.
2. Import the repository in Vercel.
3. Select the Vite framework preset if it is not detected automatically.
4. Use `npm run build` as the build command.
5. Use `dist` as the output directory.
6. Deploy and open the generated HTTPS URL in iPhone Safari.

#### Netlify

1. Push this project to a Git repository and import it in Netlify.
2. Use `npm run build` as the build command.
3. Use `dist` as the publish directory.
4. Deploy and open the generated HTTPS URL in iPhone Safari.

## Run a detection in Safari

1. Open the app URL in Safari.
2. Wait until the status changes from **Loading model...** to **Model ready. Select an image.** The app automatically loads `public/models/best.onnx`.
3. Under **Image**, tap **Choose File**.
4. Choose **Photo Library** for a photo or **Choose File** for an image stored in the Files app. There is no need to choose the camera option.
5. Leave **Confidence** at `0.25` initially.
6. Tap **Run detection**.
7. Wait for the bounding boxes, inference time, and number of people to appear.

The model is fixed for this demo; there is no model upload control. Its first automatic load can be noticeably slower because Safari must download the ONNX model and initialize the WASM runtime. Inference is local after the model has loaded.

If the model misses small people, try reducing the confidence threshold to `0.15` or `0.20`. Lower thresholds can also produce more false detections.

## Add a Home Screen shortcut

After opening the deployed app in Safari:

1. Tap Safari's **Share** button.
2. Tap **Add to Home Screen**.
3. Open the shortcut like a normal app icon.

This creates a shortcut only. The project is not configured as a fully offline PWA, so network access may still be needed to load the page and model.

## Troubleshooting on iPhone

### The local network URL does not open

- Confirm the PC and iPhone are on the same Wi-Fi network.
- Use the PC's IPv4 address, not `127.0.0.1`.
- Start Vite with `--host 0.0.0.0`.
- Allow Node.js through Windows Firewall on Private networks.
- Disable a VPN temporarily if it prevents devices on the local network from communicating.

### Model loading takes a long time

- Use a stable Wi-Fi connection.
- Keep Safari in the foreground while the model loads.
- Close unused Safari tabs to free memory.
- Reload the page and wait for the automatic model load to finish.

### Safari reloads or closes the page

This usually indicates memory pressure.

- Close other Safari tabs and apps.
- Use a cropped or lower-resolution source image instead of a full 48 MP photo.
- Reopen Safari and load the model again.

### No people are detected

- Lower confidence from `0.25` to `0.20` or `0.15`.
- Confirm the image contains visible people similar to the UAV training data.
- Remember that only output class `0` is drawn as `person`.

### Unsupported output layout

The app only accepts an end-to-end YOLO26 output whose final dimension is `6`. Re-export the model with `end2end=True` if this error appears.

## Local development on Windows

```powershell
npm install
npm run dev
```

Open the local URL printed by Vite on the Windows PC. Test the production bundle with:

```powershell
npm run build
npm run preview
```

## Export another `best.pt` to ONNX

Export a fixed 640 x 640, batch-size-one model with the YOLO26 end-to-end detection head:

```python
!pip install -U ultralytics onnx onnxslim

from ultralytics import YOLO

model = YOLO("/content/drive/MyDrive/path/to/best.pt")
model.export(
    format="onnx",
    imgsz=640,
    batch=1,
    dynamic=False,
    simplify=True,
    end2end=True,
    max_det=300,
    opset=19,
)
```

Copy the resulting file to `public/models/best.onnx` and run `npm run build` again.

Each end-to-end output row is `[x1, y1, x2, y2, confidence, class_id]`. The expected output shape is `[1, 300, 6]`, so no browser-side NMS is required.

## Limitations

- Browser WASM inference is slower than native Core ML running on Apple's Neural Engine.
- Large models and high-resolution source photos can hit Safari's memory limits.
- The app does not implement traditional YOLO output parsing or NMS.
- A native iOS/Core ML app requires access to macOS and Xcode, or a compatible cloud build service.
- The app is not configured as a fully offline PWA.

## Privacy

- The selected image stays inside the browser and is not sent to an inference server.
- A bundled `best.onnx` is downloaded like any other static website asset, then executed locally.
