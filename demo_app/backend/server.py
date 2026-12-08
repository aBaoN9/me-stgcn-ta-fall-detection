import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
import torch

from .catalog import ROOT, SAMPLES, catalog
from .pipeline import MODELS, VideoError, analyze

MAX_BYTES = 50 * 1024 * 1024
FORMATS = {".mp4", ".m4v", ".mov", ".webm"}
busy = Lock()
torch.set_num_threads(2)
app = FastAPI(title="Video analysis", docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/api/samples")
def list_samples():
    return catalog()


@app.get("/api/external-evaluation")
def external_evaluation():
    report = ROOT / "experiments" / "external_evaluation.json"
    if not report.is_file():
        raise HTTPException(404, "Chưa có kết quả đánh giá ngoài.")
    return json.loads(report.read_text(encoding="utf-8"))


@app.post("/api/analyze")
def run_analysis(model: str = Form(...), sample: str | None = Form(None),
                 video: UploadFile | None = File(None)):
    if model not in ("all", *MODELS) or (bool(sample) == (video is not None)):
        raise HTTPException(400, "Chọn một clip và một cấu hình hợp lệ.")
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "Một clip khác đang được phân tích. Hãy thử lại sau.")
    try:
        if sample:
            match = next((item for item in catalog() if item["id"] == sample), None)
            if match is None:
                raise HTTPException(404, "Không tìm thấy clip mẫu.")
            return analyze(SAMPLES / match["file"], model)
        suffix = Path(video.filename or "").suffix.lower()
        if suffix not in FORMATS:
            raise HTTPException(415, "Định dạng video không hỗ trợ. Hãy thử MP4 (H.264).")
        if video.size is not None and video.size > MAX_BYTES:
            raise HTTPException(413, "Video vượt giới hạn 50 MB.")
        with TemporaryDirectory(prefix="pose-demo-") as temp:
            copy = Path(temp) / ("input" + suffix)
            with copy.open("wb") as output:
                total = 0
                while chunk := video.file.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise HTTPException(413, "Video vượt giới hạn 50 MB.")
                    output.write(chunk)
                if not total:
                    raise HTTPException(400, "Tệp video trống.")
            return analyze(copy, model)
    except VideoError as error:
        raise HTTPException(422, str(error)) from error
    except HTTPException:
        raise
    except Exception as error:
        logging.exception("Analysis failed")
        raise HTTPException(500, "Không thể phân tích video. Hãy kiểm tra checkpoint hoặc thử clip khác.") from error
    finally:
        busy.release()


app.mount("/samples", StaticFiles(directory=SAMPLES), name="samples")
dist = ROOT / "frontend" / "dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
