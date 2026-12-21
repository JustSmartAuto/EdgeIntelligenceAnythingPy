#!/usr/bin/env python3
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

IMAGE_PATTERN = re.compile(
    r"^LineAVI_(?P<date>\d{8})_(?P<time>\d{6})_(?P<camera>[^/\\]+)\.jpg$",
    re.IGNORECASE,
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def format_size(size):
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024


def find_image_groups(root):
    camera_groups = defaultdict(list)
    folder_groups = defaultdict(list)
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        match = IMAGE_PATTERN.match(path.name)
        if match:
            camera_groups[match["camera"]].append(path)
            continue
        parent = path.parent
        if parent.name.isdigit() and "ground_truth" in parent.parent.parts:
            parent = parent.parent
        folder_groups[parent.relative_to(root)].append(path)

    groups = camera_groups if camera_groups else folder_groups
    for paths in groups.values():
        paths.sort(key=lambda path: path.name)
    return dict(sorted(groups.items(), key=lambda item: str(item[0])))


def output_name(root, group):
    if isinstance(group, str):
        return f"{group}.avif"
    return f"{root.name}_{'_'.join(group.parts)}.avif"


def probe_avif(path, expected_frames):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-show_entries",
            "stream=codec_type,codec_name,width,height,nb_read_frames:format=format_name",
            "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    info = json.loads(result.stdout)
    video_streams = [stream for stream in info["streams"] if stream["codec_type"] == "video"]
    stream = next(
        (stream for stream in video_streams
         if int(stream.get("nb_read_frames", 0)) == expected_frames),
        None,
    )
    if stream is None or stream["codec_name"] != "av1":
        frames = [int(item.get("nb_read_frames", 0)) for item in video_streams]
        raise RuntimeError(f"校验失败：{path.name}，未找到 {expected_frames} 帧的 AV1 动画流（{frames}）")
    return stream["width"], stream["height"]


def encode_group(name, images, output, args):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_name(output.stem + ".part.avif")
    temporary_output.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory(prefix="avif_frames_") as temp_dir:
        file_list = Path(temp_dir) / "frames.txt"
        duration = 1 / args.fps
        with file_list.open("w", encoding="utf-8", newline="\n") as list_file:
            for image in images:
                escaped_path = str(image.resolve()).replace("'", "'\\''")
                list_file.write(f"file '{escaped_path}'\nduration {duration:.9f}\n")
            escaped_path = str(images[-1].resolve()).replace("'", "'\\''")
            list_file.write(f"file '{escaped_path}'\n")

        command = [
            args.ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
            "-f", "concat", "-safe", "0", "-i", str(file_list),
            "-map", "0:v:0", "-an", "-sn", "-dn",
            "-vf", f"fps={args.fps},format=yuv420p",
            "-frames:v", str(len(images)),
            "-c:v", "libaom-av1", "-crf", str(args.crf), "-b:v", "0",
            "-cpu-used", str(args.cpu_used), "-row-mt", "1",
            "-g", str(max(1, round(args.fps * 10))),
            "-f", "avif", "-loop", "0", str(temporary_output),
        ]
        print(f"[{name}] 正在编码 {len(images)} 帧……", flush=True)
        subprocess.run(command, check=True)

    width, height = probe_avif(temporary_output, len(images))
    temporary_output.replace(output)
    print(f"[{name}] 完成：{width}×{height}，{format_size(output.stat().st_size)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="按文件夹或相机将 JPG/PNG 图像序列压缩为动画 AVIF")
    parser.add_argument("root", type=Path, help="数据集图片根目录")
    parser.add_argument("-o", "--output", type=Path, default=Path("avif_by_folder"),
                        help="输出目录（默认：根目录下的 avif_by_folder）")
    parser.add_argument("--fps", type=float, default=1, help="动画帧率，默认 1")
    parser.add_argument("--crf", type=int, default=28, choices=range(0, 64), metavar="0-63",
                        help="质量参数，越小越清晰且文件越大，默认 28")
    parser.add_argument("--cpu-used", type=int, default=6, choices=range(0, 9), metavar="0-8",
                        help="编码速度，越大越快，默认 6")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg 可执行文件路径")
    parser.add_argument("--overwrite", action="store_true", help="重新生成已存在的 AVIF")
    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps 必须大于 0")
    args.root = args.root.resolve()
    if not args.root.is_dir():
        parser.error(f"图片根目录不存在：{args.root}")
    args.output = args.output if args.output.is_absolute() else args.root / args.output
    for executable in (args.ffmpeg, "ffprobe"):
        if shutil.which(executable) is None:
            parser.error(f"找不到 {executable}，请安装 FFmpeg 并加入 PATH")

    groups = find_image_groups(args.root)
    if not groups:
        parser.error("未找到 JPG、JPEG 或 PNG 文件")

    total_input = 0
    total_output = 0
    failures = []
    for group, images in groups.items():
        filename = output_name(args.root, group)
        output = args.output / filename
        total_input += sum(path.stat().st_size for path in images)
        try:
            if output.exists() and not args.overwrite:
                probe_avif(output, len(images))
                print(f"[{filename}] 跳过已存在文件：{output}", flush=True)
            else:
                encode_group(filename, images, output, args)
        except (subprocess.CalledProcessError, RuntimeError) as error:
            failures.append((filename, str(error)))
            print(f"[{filename}] 错误：{error}", file=sys.stderr, flush=True)
            continue
        total_output += output.stat().st_size

    print(f"\n原始图片：{format_size(total_input)}")
    print(f"动画 AVIF：{format_size(total_output)}")
    if total_output:
        print(f"AVIF/原始图片大小比：{total_output / total_input:.1%}")
    print(f"输出目录：{args.output}")
    if failures:
        print(f"失败 {len(failures)} 个分组：{', '.join(name for name, _ in failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
