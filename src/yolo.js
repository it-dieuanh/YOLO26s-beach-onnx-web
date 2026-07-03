export const MODEL_SIZE = 640;
export const UNSUPPORTED_OUTPUT_MESSAGE =
  "Unsupported output layout. Please export YOLO26 with end2end=True so the output is [1,300,6].";

const PERSON_CLASS_ID = 0;
const LETTERBOX_COLOR = 114;

export function loadImage(file) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    const objectUrl = URL.createObjectURL(file);

    image.onload = () => {
      URL.revokeObjectURL(objectUrl);
      resolve(image);
    };
    image.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      reject(new Error("The selected image could not be opened."));
    };
    image.src = objectUrl;
  });
}

export function drawLetterboxedImage(image, canvas) {
  const context = canvas.getContext("2d", {
    alpha: false,
    willReadFrequently: true,
  });
  const scale = Math.min(MODEL_SIZE / image.width, MODEL_SIZE / image.height);
  const resizedWidth = Math.round(image.width * scale);
  const resizedHeight = Math.round(image.height * scale);
  const padX = Math.floor((MODEL_SIZE - resizedWidth) / 2);
  const padY = Math.floor((MODEL_SIZE - resizedHeight) / 2);

  context.save();
  context.fillStyle = `rgb(${LETTERBOX_COLOR}, ${LETTERBOX_COLOR}, ${LETTERBOX_COLOR})`;
  context.fillRect(0, 0, MODEL_SIZE, MODEL_SIZE);
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.drawImage(image, padX, padY, resizedWidth, resizedHeight);
  context.restore();

  return { scale, resizedWidth, resizedHeight, padX, padY };
}

export function canvasToNchwFloat32(canvas) {
  const context = canvas.getContext("2d", {
    alpha: false,
    willReadFrequently: true,
  });
  const rgba = context.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE).data;
  const planeSize = MODEL_SIZE * MODEL_SIZE;
  const tensorData = new Float32Array(3 * planeSize);

  for (let pixel = 0, rgbaIndex = 0; pixel < planeSize; pixel += 1, rgbaIndex += 4) {
    tensorData[pixel] = rgba[rgbaIndex] / 255;
    tensorData[planeSize + pixel] = rgba[rgbaIndex + 1] / 255;
    tensorData[2 * planeSize + pixel] = rgba[rgbaIndex + 2] / 255;
  }

  return tensorData;
}

export function parseEndToEndDetections(outputTensor, confidenceThreshold) {
  const dimensions = outputTensor?.dims;
  const data = outputTensor?.data;

  if (
    !Array.isArray(dimensions) ||
    dimensions.length < 2 ||
    dimensions.at(-1) !== 6 ||
    !data ||
    data.length % 6 !== 0
  ) {
    throw new Error(UNSUPPORTED_OUTPUT_MESSAGE);
  }

  const detections = [];

  for (let index = 0; index < data.length; index += 6) {
    const x1 = data[index];
    const y1 = data[index + 1];
    const x2 = data[index + 2];
    const y2 = data[index + 3];
    const confidence = data[index + 4];
    const classId = Math.round(data[index + 5]);

    if (
      classId !== PERSON_CLASS_ID ||
      !Number.isFinite(confidence) ||
      confidence < confidenceThreshold
    ) {
      continue;
    }

    if (![x1, y1, x2, y2].every(Number.isFinite)) {
      continue;
    }

    const left = clamp(Math.min(x1, x2), 0, MODEL_SIZE);
    const top = clamp(Math.min(y1, y2), 0, MODEL_SIZE);
    const right = clamp(Math.max(x1, x2), 0, MODEL_SIZE);
    const bottom = clamp(Math.max(y1, y2), 0, MODEL_SIZE);

    if (right <= left || bottom <= top) {
      continue;
    }

    detections.push({
      x1: left,
      y1: top,
      x2: right,
      y2: bottom,
      confidence,
      classId,
    });
  }

  return detections;
}

export function drawDetections(canvas, detections) {
  const context = canvas.getContext("2d", { alpha: false });
  context.save();
  context.font = "600 16px system-ui, -apple-system, sans-serif";
  context.textBaseline = "middle";
  context.lineJoin = "round";

  for (const detection of detections) {
    const width = detection.x2 - detection.x1;
    const height = detection.y2 - detection.y1;
    const label = `person ${detection.confidence.toFixed(2)}`;
    const textWidth = context.measureText(label).width;
    const labelWidth = textWidth + 14;
    const labelHeight = 26;
    const labelY = detection.y1 >= labelHeight ? detection.y1 - labelHeight : detection.y1;

    context.strokeStyle = "#00e0a4";
    context.lineWidth = 3;
    context.strokeRect(detection.x1, detection.y1, width, height);

    context.fillStyle = "#063e35";
    context.fillRect(detection.x1, labelY, labelWidth, labelHeight);
    context.fillStyle = "#ffffff";
    context.fillText(label, detection.x1 + 7, labelY + labelHeight / 2);
  }

  context.restore();
}

function clamp(value, minimum, maximum) {
  return Math.min(Math.max(value, minimum), maximum);
}
