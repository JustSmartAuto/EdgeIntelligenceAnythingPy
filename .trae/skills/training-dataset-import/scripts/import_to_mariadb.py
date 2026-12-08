#!/usr/bin/env python3
"""
将生成的 X-AnyLabeling 合成数据写入工控机 MariaDB 数据集库（training_* 表）

规范：
- 图片二进制写入 training_image.data（BLOB），按 (dataset_id, sha256) 去重
- 标注 JSON 完整写入 training_annotation.xany_json_gz（gzip），**必须保留 imageData 字段**
- 同步维护 training_dataset_class（每个字符一个类别）与 training_dataset.image_count

用法：
    python import_to_mariadb.py --input output --dataset-name "ViT合成字符_20261208"
    python import_to_mariadb.py --input output --dataset-name xxx --include-augment
"""

import argparse
import base64
import gzip
import hashlib
import io
import json
import os
import sys
import time

import pymysql
from PIL import Image

DEFAULT_TOOL = "locate"
DEFAULT_COLOR = "#2c78ed"

DDL = """
CREATE TABLE IF NOT EXISTS training_dataset (
  id            BIGINT PRIMARY KEY AUTO_INCREMENT,
  name          VARCHAR(191) NOT NULL UNIQUE,
  description   TEXT,
  default_tool  VARCHAR(32) NOT NULL DEFAULT 'locate',
  image_count   INT NOT NULL DEFAULT 0,
  created_at    BIGINT NOT NULL,
  updated_at    BIGINT NOT NULL,
  deleted       TINYINT NOT NULL DEFAULT 0,
  INDEX idx_ds_deleted (deleted, updated_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS training_dataset_class (
  id          BIGINT PRIMARY KEY AUTO_INCREMENT,
  dataset_id  BIGINT NOT NULL,
  name        VARCHAR(191) NOT NULL,
  tool        VARCHAR(32) NOT NULL,
  color       VARCHAR(32) NOT NULL,
  sort_order  INT NOT NULL DEFAULT 0,
  UNIQUE KEY uk_class_ds_name (dataset_id, name),
  INDEX idx_class_ds (dataset_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS training_image (
  id           BIGINT PRIMARY KEY AUTO_INCREMENT,
  dataset_id   BIGINT NOT NULL,
  source_path  VARCHAR(1024),
  sha256       CHAR(64) NOT NULL,
  width        INT,
  height       INT,
  size_bytes   BIGINT NOT NULL,
  mime         VARCHAR(64) NOT NULL DEFAULT 'image/jpeg',
  data         LONGBLOB NOT NULL,
  imported_at  BIGINT NOT NULL,
  annotated    TINYINT NOT NULL DEFAULT 0,
  split        VARCHAR(16),
  camera       VARCHAR(128) NOT NULL DEFAULT '',
  UNIQUE KEY uk_img_ds_sha (dataset_id, sha256),
  INDEX idx_img_ds (dataset_id, annotated),
  INDEX idx_img_sha (sha256),
  INDEX idx_img_cam (dataset_id, camera)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS training_annotation (
  id             BIGINT PRIMARY KEY AUTO_INCREMENT,
  image_id       BIGINT NOT NULL UNIQUE,
  dataset_id     BIGINT NOT NULL,
  xany_json_gz   LONGBLOB NOT NULL,
  shape_count    INT NOT NULL DEFAULT 0,
  classify_label TEXT,
  saved_at       BIGINT NOT NULL,
  saved_by       VARCHAR(128),
  INDEX idx_ann_ds (dataset_id, saved_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS training_image_thumb (
  image_id  BIGINT PRIMARY KEY,
  width     INT NOT NULL,
  height    INT NOT NULL,
  data      MEDIUMBLOB NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS training_task (
  id           BIGINT PRIMARY KEY AUTO_INCREMENT,
  dataset_id   BIGINT NOT NULL,
  kind         VARCHAR(32) NOT NULL,
  format       VARCHAR(32),
  target_dir   VARCHAR(1024),
  status       VARCHAR(32) NOT NULL,
  image_total  INT,
  image_done   INT,
  error        TEXT,
  created_at   BIGINT NOT NULL,
  finished_at  BIGINT,
  INDEX idx_task_ds (dataset_id, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""


def now_ms():
    return int(time.time() * 1000)


def collect_files(input_dir, include_augment, suffix=""):
    files = []
    for name in sorted(os.listdir(input_dir)):
        if not name.endswith(".json"):
            continue
        if suffix and not name.endswith(suffix + ".json"):
            continue
        if not include_augment and ("_brightness" in name or "_blur" in name):
            continue
        files.append(os.path.join(input_dir, name))
    return files


def main():
    parser = argparse.ArgumentParser(description="把合成数据写入 MariaDB 数据集库")
    parser.add_argument("--input", default="output", help="生成的 JSON 目录")
    parser.add_argument("--dataset-name", default="", help="数据集名称（默认按日期生成）")
    parser.add_argument("--description", default="合成字符数据（Pillow排版+OpenCV连通域）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8306)
    parser.add_argument("--user", default="justsmart")
    parser.add_argument("--password", default="justsmart")
    parser.add_argument("--database", default="seatbelt_inspection")
    parser.add_argument("--include-augment", action="store_true", help="一并导入亮度/模糊扰动文件")
    parser.add_argument("--suffix", default="", help="只导入指定后缀的 JSON（如 _cleaned）")
    parser.add_argument("--camera", default="", help="camera 字段（合成数据一般留空）")
    args = parser.parse_args()

    if not args.dataset_name:
        args.dataset_name = "ViT合成字符_" + time.strftime("%Y%m%d_%H%M%S")

    files = collect_files(args.input, args.include_augment, args.suffix)
    if not files:
        print("没有找到可导入的 JSON 文件：" + args.input)
        return 1

    conn = pymysql.connect(
        host=args.host, port=args.port, user=args.user,
        password=args.password, database=args.database,
        charset="utf8mb4", autocommit=False,
    )
    cur = conn.cursor()
    for stmt in [s.strip() for s in DDL.split(";") if s.strip()]:
        cur.execute(stmt)
    conn.commit()

    # 数据集：同名复用，否则新建
    cur.execute("SELECT id FROM training_dataset WHERE name=%s AND deleted=0", (args.dataset_name,))
    row = cur.fetchone()
    if row:
        dataset_id = row[0]
        print("复用已有数据集 id=%d 名称=%s" % (dataset_id, args.dataset_name))
    else:
        ts = now_ms()
        cur.execute(
            "INSERT INTO training_dataset(name, description, default_tool, image_count, created_at, updated_at, deleted) "
            "VALUES (%s,%s,%s,0,%s,%s,0)",
            (args.dataset_name, args.description, DEFAULT_TOOL, ts, ts),
        )
        dataset_id = cur.lastrowid
        print("新建数据集 id=%d 名称=%s" % (dataset_id, args.dataset_name))

    added = dup = failed = 0
    labels = []

    for path in files:
        try:
            with open(path, "r", encoding="utf-8") as f:
                xany = json.load(f)

            b64 = xany.get("imageData") or ""
            if not b64:
                print("  跳过（无 imageData）：" + path)
                failed += 1
                continue

            raw = base64.b64decode(b64)
            img = Image.open(io.BytesIO(raw))
            width, height = img.size
            sha = hashlib.sha256(raw).hexdigest()

            cur.execute(
                "INSERT IGNORE INTO training_image(dataset_id, source_path, sha256, width, height, "
                "size_bytes, mime, data, imported_at, annotated, split, camera) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,0,'',%s)",
                (dataset_id, path, sha, width, height, len(raw), "image/png", raw, now_ms(), args.camera),
            )
            if cur.rowcount <= 0:
                dup += 1
                continue
            image_id = cur.lastrowid

            # 标注 JSON：保留 imageData（强制规范）
            payload = json.dumps(xany, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            gz = gzip.compress(payload, mtime=0)
            shape_count = len(xany.get("shapes") or [])

            cur.execute(
                "REPLACE INTO training_annotation(image_id, dataset_id, xany_json_gz, shape_count, "
                "classify_label, saved_at, saved_by) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (image_id, dataset_id, gz, shape_count, "", now_ms(), "vit-dataset-gen"),
            )
            cur.execute("UPDATE training_image SET annotated=1 WHERE id=%s", (image_id,))

            for s in xany.get("shapes") or []:
                lab = (s.get("label") or "").strip()
                if lab:
                    labels.append(lab)

            added += 1
            print("  导入 %s -> image_id=%d shapes=%d" % (os.path.basename(path), image_id, shape_count))
        except Exception as ex:
            failed += 1
            print("  失败 %s: %s" % (path, ex))
            conn.rollback()
            continue

    # 类别：去重后补齐
    uniq = []
    for lab in labels:
        if lab not in uniq:
            uniq.append(lab)
    for i, lab in enumerate(uniq):
        cur.execute(
            "INSERT IGNORE INTO training_dataset_class(dataset_id, name, tool, color, sort_order) "
            "VALUES (%s,%s,%s,%s,%s)",
            (dataset_id, lab, DEFAULT_TOOL, DEFAULT_COLOR, i),
        )

    cur.execute("SELECT COUNT(*) FROM training_image WHERE dataset_id=%s", (dataset_id,))
    total = cur.fetchone()[0]
    cur.execute(
        "UPDATE training_dataset SET image_count=%s, updated_at=%s WHERE id=%s",
        (total, now_ms(), dataset_id),
    )
    conn.commit()

    cur.execute("SELECT COUNT(*) FROM training_annotation WHERE dataset_id=%s", (dataset_id,))
    ann = cur.fetchone()[0]

    print("\n完成：新增 %d，重复 %d，失败 %d" % (added, dup, failed))
    print("数据集 id=%d 名称=%s 图片总数=%d 标注数=%d 类别数=%d"
          % (dataset_id, args.dataset_name, total, ann, len(uniq)))
    cur.close()
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
