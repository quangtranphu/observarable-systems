from io import BytesIO
import os
import tempfile
import zipfile

from dotenv import load_dotenv
import easyocr
import numpy as np
from loguru import logger
from time import time
from fastapi import FastAPI, File, UploadFile
from opentelemetry import metrics
from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.metrics import set_meter_provider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from PIL import Image
from prometheus_client import start_http_server
from minio import Minio

# ---- Load .env ----
load_dotenv()

# ---- Start Prometheus client ----
start_http_server(port=8099, addr="0.0.0.0")
resource = Resource(attributes={SERVICE_NAME: "ocr-service"})
reader_metrics = PrometheusMetricReader()
provider = MeterProvider(resource=resource, metric_readers=[reader_metrics])
set_meter_provider(provider)
meter = metrics.get_meter("myocr", "0.1.2")
counter = meter.create_counter(
    name="ocr_request_counter",
    description="Number of OCR requests"
)
histogram = meter.create_histogram(
    name="ocr_response_histogram",
    description="OCR response histogram",
    unit="seconds",
)

app = FastAPI()

# ---- MinIO config from .env ----
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT")  # e.g., http://minio:9000
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
MODEL_PATH = os.getenv("MODEL_PATH")  # e.g., minio://mybucket/easyocr_model.zip

minio_client = Minio(
    MINIO_ENDPOINT.replace("http://", "").replace("https://", ""),
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False,
)

def download_model_folder_from_minio(model_path: str) -> str:
    """Download all objects in a 'folder' from MinIO and return local path."""
    if not model_path.startswith("minio://"):
        raise ValueError("MODEL_PATH must start with minio://")
    path = model_path[len("minio://"):]
    bucket, *prefix_parts = path.split("/")
    prefix = "/".join(prefix_parts)
    if prefix and not prefix.endswith("/"):
        prefix += "/"

    tmp_dir = tempfile.mkdtemp()
    local_model_path = os.path.join(tmp_dir, "model")
    os.makedirs(local_model_path, exist_ok=True)

    # List objects in folder and download each
    objects = minio_client.list_objects(bucket, prefix=prefix)
    for obj in objects:
        file_name = obj.object_name.split("/")[-1]
        local_file_path = os.path.join(local_model_path, file_name)
        minio_client.fget_object(bucket, obj.object_name, local_file_path)
        # Nếu là zip, giải nén tự động
        if file_name.endswith(".zip"):
            with zipfile.ZipFile(local_file_path, "r") as zip_ref:
                zip_ref.extractall(local_model_path)
    return local_model_path

# Tải model 1 lần lúc startup
LOCAL_MODEL_PATH = download_model_folder_from_minio(MODEL_PATH)

@app.post("/ocr")
async def ocr(file: UploadFile = File(...)):
    starting_time = time()

    reader = easyocr.Reader(
        ["vi", "en"],
        gpu=True,
        detect_network="craft",
        model_storage_directory=LOCAL_MODEL_PATH,
        download_enabled=False,
    )

    request_object_content = await file.read()
    pil_image = Image.open(BytesIO(request_object_content))
    detection = reader.readtext(pil_image)

    result = {"bboxes": [], "texts": [], "probs": []}
    for bbox, text, prob in detection:
        bbox = np.array(bbox).tolist()
        result["bboxes"].append(bbox)
        result["texts"].append(text)
        result["probs"].append(prob)

    label = {"api": "/ocr"}
    counter.add(1, label)

    elapsed_time = time() - starting_time
    logger.info(f"elapsed time: {elapsed_time}")
    histogram.record(elapsed_time, label)

    return result
