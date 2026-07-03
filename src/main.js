import * as ort from "onnxruntime-web";
import "./style.css";
import {
  MODEL_SIZE,
  canvasToNchwFloat32,
  drawDetections,
  drawLetterboxedImage,
  loadImage,
  parseEndToEndDetections,
} from "./yolo.js";

ort.env.wasm.wasmPaths = "/ort-wasm/";
ort.env.wasm.numThreads = 1;

const elements = {
  imageFile: document.querySelector("#image-file"),
  imageName: document.querySelector("#image-name"),
  confidence: document.querySelector("#confidence"),
  confidenceValue: document.querySelector("#confidence-value"),
  runButton: document.querySelector("#run-button"),
  status: document.querySelector("#status"),
  inferenceTime: document.querySelector("#inference-time"),
  detectionCount: document.querySelector("#detection-count"),
  canvas: document.querySelector("#output-canvas"),
  canvasPlaceholder: document.querySelector("#canvas-placeholder"),
};

const sessionOptions = {
  executionProviders: ["wasm"],
  graphOptimizationLevel: "all",
};

let session = null;
let selectedImage = null;
let isBusy = false;

async function loadBundledModel() {
  const modelUrl = `${import.meta.env.BASE_URL}models/best.onnx`;
  await loadModel(async () => {
    const response = await fetch(modelUrl, { cache: "no-store" });
    const contentType = response.headers.get("content-type") ?? "";

    if (!response.ok || contentType.includes("text/html")) {
      throw new Error("Bundled model is not available.");
    }

    return response.arrayBuffer();
  });
}

elements.imageFile.addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;

  setBusy(true, "Preparing image...");
  resetMetrics();

  try {
    selectedImage = await loadImage(file);
    drawLetterboxedImage(selectedImage, elements.canvas);
    elements.imageName.textContent = file.name;
    elements.canvasPlaceholder.hidden = true;
    setStatus("Image ready.", "success");
  } catch (error) {
    selectedImage = null;
    elements.imageName.textContent = "No image selected";
    setStatus(error.message, "error");
    console.error(error);
  } finally {
    setBusy(false);
  }
});

elements.confidence.addEventListener("input", () => {
  elements.confidenceValue.value = Number(elements.confidence.value).toFixed(2);
});

elements.runButton.addEventListener("click", runDetection);

async function loadModel(sourceFactory) {
  setBusy(true, "Loading model...");
  resetMetrics();

  try {
    const modelSource = await sourceFactory();
    const nextSession = await ort.InferenceSession.create(modelSource, sessionOptions);

    if (session) {
      await session.release();
    }

    session = nextSession;

    console.log("Model input names:", session.inputNames);
    console.log("Model output names:", session.outputNames);
    console.log("Input metadata:", session.inputMetadata);
    console.log("Output metadata:", session.outputMetadata);

    setStatus("Model ready. Select an image.", "success");
  } catch (error) {
    session = null;
    setStatus("Bundled model could not be loaded. Reload the page to try again.", "error");
    console.error(error);
  } finally {
    setBusy(false);
  }
}

async function runDetection() {
  if (!session || !selectedImage || isBusy) return;

  setBusy(true, "Running inference...");
  resetMetrics();

  try {
    drawLetterboxedImage(selectedImage, elements.canvas);
    const tensorData = canvasToNchwFloat32(elements.canvas);
    const inputTensor = new ort.Tensor("float32", tensorData, [
      1,
      3,
      MODEL_SIZE,
      MODEL_SIZE,
    ]);
    const inputName = session.inputNames[0];
    const feeds = { [inputName]: inputTensor };

    const startedAt = performance.now();
    const outputs = await session.run(feeds);
    const elapsed = performance.now() - startedAt;
    const outputName = session.outputNames[0];
    const outputTensor = outputs[outputName] ?? Object.values(outputs)[0];

    console.log("Inference input:", inputName, inputTensor.dims);
    console.log("Inference output:", outputName, outputTensor?.dims);

    const detections = parseEndToEndDetections(
      outputTensor,
      Number(elements.confidence.value),
    );

    drawDetections(elements.canvas, detections);
    elements.inferenceTime.textContent = elapsed.toFixed(1);
    elements.detectionCount.textContent = String(detections.length);
    setStatus(
      detections.length === 0
        ? "Done. No people matched the current threshold."
        : `Done. Found ${detections.length} ${detections.length === 1 ? "person" : "people"}.`,
      "success",
    );
  } catch (error) {
    setStatus(error.message, "error");
    console.error(error);
  } finally {
    setBusy(false);
  }
}

function setBusy(busy, message) {
  isBusy = busy;
  elements.imageFile.disabled = busy;
  elements.confidence.disabled = busy;
  elements.runButton.disabled = busy || !session || !selectedImage;
  elements.runButton.textContent = busy ? "Working..." : "Run detection";

  if (message) {
    setStatus(message, "working");
  }
}

function setStatus(message, state = "neutral") {
  elements.status.textContent = message;
  elements.status.dataset.state = state;
}

function resetMetrics() {
  elements.inferenceTime.textContent = "--";
  elements.detectionCount.textContent = "0";
}

loadBundledModel();
