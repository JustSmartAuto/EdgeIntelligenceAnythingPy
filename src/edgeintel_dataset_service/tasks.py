from __future__ import annotations

import io
import json
import os
import re
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .app_log import log_error, log_info
from .database import DatasetStore, gzip_text, now_ms
from .image_utils import (
    animated_frame_count,
    ensure_storable_image,
    image_size,
    is_image_file,
    iter_animated_frames,
    mime_from_header,
    mime_from_path,
    resolve_camera,
    sha256_bytes,
)


def start_background(target, *args) -> None:
    thread = threading.Thread(target=target, args=args, daemon=True, name="DatasetTask")
    thread.start()


def _parse_date(value: str) -> Optional[float]:
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt).timestamp()
        except ValueError:
            continue
    return None


def _date_filter_ok(path: Path, date_from: str, date_to: str) -> bool:
    ts = path.stat().st_mtime
    start = _parse_date(date_from)
    end = _parse_date(date_to)
    if start is not None and ts < start:
        return False
    if end is not None and ts > end + 86400:
        return False
    return True


def run_scan(store: DatasetStore, config, dataset_id: int, task_id: int, body: dict[str, Any]) -> None:
    root = (body.get("rootFolder") or config.image_scan_root or "").strip()
    recursive = bool(body.get("recursive", True))
    date_from = body.get("dateFrom") or ""
    date_to = body.get("dateTo") or ""
    camera_override = body.get("camera") or ""
    if not root:
        store.update_task(task_id, "failed", 0, "扫描目录为空", finished=True)
        return
    root_path = Path(root)
    if not root_path.exists():
        store.update_task(task_id, "failed", 0, f"扫描目录不存在：{root}", finished=True)
        return
    candidates: list[Path] = []
    iterator = root_path.rglob("*") if recursive else root_path.iterdir()
    for path in iterator:
        if path.is_file() and is_image_file(path) and _date_filter_ok(path, date_from, date_to):
            candidates.append(path)
    store.update_task(task_id, "running", 0, "", total=len(candidates))
    added = duplicate = failed = frames_split = 0
    max_frames = int(getattr(config, "animated_max_frames", 0) or 0)
    frame_quality = int(getattr(config, "animated_frame_quality", 88) or 88)
    for idx, path in enumerate(candidates, 1):
        try:
            raw = path.read_bytes()
            mime = mime_from_header(raw, mime_from_path(path))
            camera = camera_override or resolve_camera(str(path), config.camera_names)
            frame_total = animated_frame_count(raw) if mime == "image/avif" else 1
            if frame_total > 1:
                # 动画 AVIF：逐帧还原成独立图片入库，容器本身不再单独保存
                limit = frame_total if max_frames <= 0 else min(frame_total, max_frames)
                if limit < frame_total:
                    log_info(f"动画拆帧截断 {path} 共 {frame_total} 帧，按上限 {limit} 帧导入")
                width = height = 0
                stored = 0
                for frame_no, frame in iter_animated_frames(raw, limit, frame_quality):
                    if not width:
                        width, height = image_size(frame)
                    image_id = store.add_image(
                        dataset_id,
                        f"{path}#f{frame_no:04d}",
                        sha256_bytes(frame),
                        frame,
                        "image/jpeg",
                        width,
                        height,
                        camera,
                    )
                    if image_id:
                        added += 1
                        frames_split += 1
                        stored += 1
                    else:
                        duplicate += 1
                if not stored:
                    # 拆帧失败时退回按单张图保存，避免整条数据丢失
                    data, mime, width, height = ensure_storable_image(path, raw, mime, config.max_blob_bytes)
                    image_id = store.add_image(dataset_id, str(path), sha256_bytes(raw), data, mime, width, height, camera)
                    if image_id:
                        added += 1
                    else:
                        duplicate += 1
            else:
                data, mime, width, height = ensure_storable_image(path, raw, mime, config.max_blob_bytes)
                image_id = store.add_image(dataset_id, str(path), sha256_bytes(raw), data, mime, width, height, camera)
                if image_id:
                    added += 1
                else:
                    duplicate += 1
        except Exception as exc:  # noqa: BLE001
            failed += 1
            log_error(f"扫描导入失败 {path}", exc)
        if idx % 10 == 0:
            store.update_task(task_id, "running", idx, "")
    summary = f"新增 {added}，重复 {duplicate}，失败 {failed}"
    if frames_split:
        summary += f"，动画拆帧 {frames_split}"
    store.update_task(task_id, "done", len(candidates), summary, finished=True)
    log_info(
        f"扫描导入完成 dataset={dataset_id} added={added} duplicate={duplicate} "
        f"failed={failed} frames={frames_split}"
    )


def run_import_report(store: DatasetStore, dataset_id: int, task_id: int, body: dict[str, Any]) -> None:
    store.update_task(task_id, "failed", 0, "当前独立服务未配置检测记录数据库，暂不支持检测记录导入", finished=True)


def _export_dir(config, dataset: dict[str, Any], fmt: str) -> Path:
    base = config.resolved_export_root()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = base / f"{dataset.get('name','dataset')}_{fmt}_{stamp}"
    target.mkdir(parents=True, exist_ok=True)
    return target


def run_export(store: DatasetStore, config, dataset_id: int, task_id: int, body: dict[str, Any]) -> None:
    fmt = (body.get("format") or "xanylabeling").lower()
    if fmt not in {"xanylabeling", "yolo", "coco"}:
        store.update_task(task_id, "failed", 0, f"不支持的导出格式：{fmt}", finished=True)
        return
    dataset = store.get_dataset(dataset_id)
    if not dataset:
        store.update_task(task_id, "failed", 0, "数据集不存在", finished=True)
        return
    images = store.list_image_metas(dataset_id, False)
    target = _export_dir(config, dataset, fmt)
    store.update_task(task_id, "running", 0, "", target_dir=str(target), total=len(images))
    try:
        if fmt == "xanylabeling":
            _export_xany(store, images, target, task_id)
        elif fmt == "yolo":
            _export_yolo(store, images, target, task_id, body)
        else:
            _export_coco(store, dataset, images, target, task_id)
        _write_summary(target, dataset, store.list_classes(dataset_id), images, fmt)
        store.update_task(task_id, "done", len(images), f"导出完成：{target}", finished=True, target_dir=str(target))
    except Exception as exc:  # noqa: BLE001
        log_error("数据集导出失败", exc)
        store.update_task(task_id, "failed", 0, str(exc), finished=True, target_dir=str(target))


def _file_stem(index: int) -> str:
    return f"img_{index:05d}"


def _ext_of(mime: str, source_path: str) -> str:
    ext = Path(source_path or "").suffix.lower()
    if ext and len(ext) <= 5:
        return ext
    return {
        "image/png": ".png",
        "image/bmp": ".bmp",
        "image/webp": ".webp",
        "image/tiff": ".tif",
    }.get((mime or "").lower(), ".jpg")


def _safe_dir_name(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", str(name or "").strip())
    return cleaned or "未分类"


def _export_xany(store: DatasetStore, images: list[dict[str, Any]], target: Path, task_id: int) -> None:
    sub = target / "xanylabeling"
    sub.mkdir(parents=True, exist_ok=True)
    done = 0
    for idx, img in enumerate(images, 1):
        json_text, _, classify_label = store.get_annotation_json(int(img["id"]))
        if json_text:
            try:
                data, mime = store.get_image_data(int(img["id"]))
                obj = json.loads(json_text)
                if data:
                    import base64

                    obj["imageData"] = base64.b64encode(data).decode("ascii")
                    obj["imageHeight"] = img.get("height")
                    obj["imageWidth"] = img.get("width")
                obj["imagePath"] = ""
                stem = _file_stem(idx)
                # 分类数据集：按类别写入子目录（TrainingWeb 分类按父目录取类别名）
                if classify_label:
                    cls_dir = sub / _safe_dir_name(classify_label)
                    cls_dir.mkdir(parents=True, exist_ok=True)
                    if data:
                        (cls_dir / (stem + _ext_of(mime, img.get("source_path") or ""))).write_bytes(data)
                    (cls_dir / f"{stem}.json").write_text(
                        json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                else:
                    (sub / f"{stem}.json").write_text(
                        json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
            except Exception as exc:  # noqa: BLE001
                log_error(f"导出 X-Any 失败 image={img.get('id')}", exc)
        done += 1
        if done % 10 == 0:
            store.update_task(task_id, "running", done, "")


def _bbox_norm(points: list[Any], width: int, height: int) -> Optional[tuple[float, float, float, float]]:
    if not points or width <= 0 or height <= 0:
        return None
    xs, ys, n = [], [], 0
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            continue
        x, y = float(p[0]), float(p[1])
        if x < -1 or y < -1 or x > width + 1 or y > height + 1:
            return None
        xs.append(x); ys.append(y); n += 1
    if n == 0:
        return None
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    bw, bh = max_x - min_x, max_y - min_y
    if bw <= 0 or bh <= 0:
        return None
    return ((min_x + max_x) / 2 / width, (min_y + max_y) / 2 / height, bw / width, bh / height)


def _export_yolo(store: DatasetStore, images: list[dict[str, Any]], target: Path, task_id: int, body: dict[str, Any]) -> None:
    classes = store.list_classes(images[0]["dataset_id"] if images else 0)
    class_index = {c["name"]: i for i, c in enumerate(classes)}
    label_map = {k.strip(): (v or "").strip() for k, v in (body.get("labelMap") or {}).items() if k}
    train = int(body.get("train") or 70)
    val = int(body.get("val") or 20)
    test = int(body.get("test") or 10)
    if train + val + test <= 0:
        train, val, test = 70, 20, 10
    total_ratio = train + val + test
    include_bg = bool(body.get("includeBackground"))
    for split in ("train", "val", "test"):
        (target / "images" / split).mkdir(parents=True, exist_ok=True)
        (target / "labels" / split).mkdir(parents=True, exist_ok=True)
    done = 0
    for idx, img in enumerate(images, 1):
        try:
            bucket = (idx * 100) / max(1, len(images))
            split = "train"
            if bucket >= train * 100 / total_ratio and bucket < (train + val) * 100 / total_ratio:
                split = "val"
            elif bucket >= (train + val) * 100 / total_ratio:
                split = "test"
            data, mime = store.get_image_data(int(img["id"]))
            if not data:
                continue
            stem = _file_stem(idx)
            ext = _ext_of(mime, img.get("source_path") or "")
            (target / "images" / split / f"{stem}{ext}").write_bytes(data)
            lines = []
            json_text, _, _ = store.get_annotation_json(int(img["id"]))
            if json_text:
                obj = json.loads(json_text)
                for shape in obj.get("shapes") or []:
                    label = (shape.get("label") or "").strip()
                    ci = class_index.get(label)
                    if ci is None and label in label_map:
                        ci = class_index.get(label_map[label])
                    if ci is None:
                        continue
                    box = _bbox_norm(shape.get("points") or [], int(img.get("width") or 0), int(img.get("height") or 0))
                    if not box:
                        continue
                    x, y, w, h = box
                    lines.append(f"{ci} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            if lines or include_bg:
                (target / "labels" / split / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            log_error(f"导出 YOLO 失败 image={img.get('id')}", exc)
        done += 1
        if done % 10 == 0:
            store.update_task(task_id, "running", done, "")
    names = "\n".join(f"  {i}: {c['name']}" for i, c in enumerate(classes)) or "  0: object"
    yaml = (
        f"path: {str(target).replace(chr(92), '/')}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {len(classes)}\nnames:\n{names}\n"
    )
    (target / "data.yaml").write_text(yaml, encoding="utf-8")


def _export_coco(store: DatasetStore, dataset: dict[str, Any], images: list[dict[str, Any]], target: Path, task_id: int) -> None:
    img_dir = target / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    classes = store.list_classes(int(dataset["id"]))
    class_index = {c["name"]: i + 1 for i, c in enumerate(classes)}
    coco_images, coco_annotations, coco_categories = [], [], []
    for i, c in enumerate(classes, 1):
        coco_categories.append({"id": i, "name": c["name"], "supercategory": "seatbelt"})
    ann_id = 1
    done = 0
    for idx, img in enumerate(images, 1):
        try:
            data, mime = store.get_image_data(int(img["id"]))
            if not data:
                continue
            file_name = f"images/{_file_stem(idx)}{_ext_of(mime, img.get('source_path') or '')}"
            (target / file_name).write_bytes(data)
            coco_images.append({"id": idx, "file_name": file_name, "width": img.get("width"), "height": img.get("height")})
            json_text, _, _ = store.get_annotation_json(int(img["id"]))
            if not json_text:
                done += 1
                continue
            obj = json.loads(json_text)
            for shape in obj.get("shapes") or []:
                label = (shape.get("label") or "").strip()
                ci = class_index.get(label)
                if not ci:
                    continue
                box = _bbox_norm(shape.get("points") or [], int(img.get("width") or 0), int(img.get("height") or 0))
                if not box:
                    continue
                x, y, w, h = box
                seg = []
                for p in shape.get("points") or []:
                    if isinstance(p, (list, tuple)) and len(p) >= 2:
                        seg.extend([float(p[0]), float(p[1])])
                coco_annotations.append({
                    "id": ann_id,
                    "image_id": idx,
                    "category_id": ci,
                    "bbox": [round(x * img["width"], 2), round(y * img["height"], 2), round(w * img["width"], 2), round(h * img["height"], 2)],
                    "area": round(w * img["width"] * h * img["height"], 2),
                    "iscrowd": 0,
                    "segmentation": [seg],
                })
                ann_id += 1
        except Exception as exc:  # noqa: BLE001
            log_error(f"导出 COCO 失败 image={img.get('id')}", exc)
        done += 1
        if done % 10 == 0:
            store.update_task(task_id, "running", done, "")
    root = {"images": coco_images, "annotations": coco_annotations, "categories": coco_categories,
            "info": {"description": dataset.get("name"), "version": "1.0"}}
    (target / "annotations.json").write_text(json.dumps(root, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_summary(target: Path, dataset: dict[str, Any], classes: list[dict[str, Any]], images: list[dict[str, Any]], fmt: str) -> None:
    (target / "classes.txt").write_text("\n".join(c["name"] for c in classes), encoding="utf-8")
    summary = {
        "dataset": dataset.get("name"),
        "format": fmt,
        "exportedAt": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "imageTotal": len(images),
        "imageExported": len(images),
        "classCount": len(classes),
        "classes": [{"name": c.get("name"), "tool": c.get("tool"), "color": c.get("color")} for c in classes],
    }
    (target / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
