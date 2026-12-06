import argparse
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import spandrel_extra_arches
import torch
from spandrel import ImageModelDescriptor, MAIN_REGISTRY, ModelLoader

# Daftarkan arsitektur tambahan (wajib untuk CodeFormer di mode potret)
MAIN_REGISTRY.add(*spandrel_extra_arches.EXTRA_REGISTRY)

MODEL_CONFIG = {
    "hd": {
        "file": "hd_realesr_general_x4v3.pth",
        "cas": 0.15,
    },
    "hd_plus": {
        "file": "hdplus_4x_UltraSharp.pth",
        "cas": 0.22,
    },
    "potret": {
        "file": "hdplus_4x_UltraSharp.pth",
        "face_model": "potret_codeformer.pth",
        "cas": 0.15,
    },
    "uhd_ai": {
        "file": "uhd_RealESRGAN_x4plus.pth",
        "cas": 0.20,
    },
    "anime": {
        "file": "anime_RealESRGAN_x4plus_anime_6B.pth",
        "cas": 0.18,
    },
    "blur": {
        "file": "blur_4x_ClearRealityV1.pth",
        "cas": 0.25,
    },
    "teks": {
        "file": "teks_4x_AnimeSharp.pth",
        "cas": 0.35,
    },
}

NR_FILTERS = {
    "off": "",
    "1x": "hqdn3d=1.5:1.5:3:3,",
    "2x": "hqdn3d=3.0:3.0:6:6,",
    "3x": "hqdn3d=5.0:5.0:9:9,",
}


def tile_process(model, img_tensor, tile_size=512, tile_pad=32):
    """Memproses gambar per kotak (tiling) agar RAM stabil saat render 5K."""
    batch, channel, height, width = img_tensor.shape
    scale = model.scale
    output_shape = (batch, channel, height * scale, width * scale)
    output = img_tensor.new_zeros(output_shape)

    tiles_x = max(1, (width + tile_size - 1) // tile_size)
    tiles_y = max(1, (height + tile_size - 1) // tile_size)

    for y in range(tiles_y):
        for x in range(tiles_x):
            ofs_x = x * tile_size
            ofs_y = y * tile_size

            input_start_x = ofs_x
            input_end_x = min(ofs_x + tile_size, width)
            input_start_y = ofs_y
            input_end_y = min(ofs_y + tile_size, height)

            input_start_x_pad = max(input_start_x - tile_pad, 0)
            input_end_x_pad = min(input_end_x + tile_pad, width)
            input_start_y_pad = max(input_start_y - tile_pad, 0)
            input_end_y_pad = min(input_end_y + tile_pad, height)

            input_tile = img_tensor[
                :, :, input_start_y_pad:input_end_y_pad, input_start_x_pad:input_end_x_pad
            ]

            with torch.no_grad():
                output_tile = model(input_tile)

            output_start_x = input_start_x * scale
            output_end_x = input_end_x * scale
            output_start_y = input_start_y * scale
            output_end_y = input_end_y * scale

            output_start_x_tile = (input_start_x - input_start_x_pad) * scale
            output_end_x_tile = output_start_x_tile + (input_end_x - input_start_x) * scale
            output_start_y_tile = (input_start_y - input_start_y_pad) * scale
            output_end_y_tile = output_start_y_tile + (input_end_y - input_start_y) * scale

            output[:, :, output_start_y:output_end_y, output_start_x:output_end_x] = (
                output_tile[
                    :, :, output_start_y_tile:output_end_y_tile, output_start_x_tile:output_end_x_tile
                ]
            )
    return output


def restore_faces_haar(bgr_img, codeformer_model, fidelity=0.75):
    """Deteksi dan restorasi wajah khusus mode potret dengan feathered blending."""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(48, 48))

    if len(faces) == 0:
        return bgr_img

    result = bgr_img.copy()
    h_img, w_img = result.shape[:2]

    for (x, y, w, h) in faces:
        pad = int(max(w, h) * 0.25)
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w_img, x + w + pad), min(h_img, y + h + pad)

        crop = result[y1:y2, x1:x2]
        crop_512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(crop_512, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_norm = (rgb - 0.5) / 0.5
        tensor = torch.from_numpy(rgb_norm).permute(2, 0, 1).unsqueeze(0)

        with torch.no_grad():
            try:
                out = codeformer_model(tensor, w=fidelity, adain=True)
            except TypeError:
                out = codeformer_model(tensor)

        if isinstance(out, tuple):
            out = out[0]

        out_rgb = (out.squeeze(0).permute(1, 2, 0).clamp(-1, 1).cpu().numpy() * 0.5) + 0.5
        out_rgb = np.nan_to_num(out_rgb, nan=0.0, posinf=1.0, neginf=0.0)
        out_bgr = cv2.cvtColor((out_rgb * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        restored_crop = cv2.resize(out_bgr, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LANCZOS4)

        mask = np.zeros((y2 - y1, x2 - x1), dtype=np.float32)
        border = max(4, min(x2 - x1, y2 - y1) // 8)
        mask[border:-border, border:-border] = 1.0
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=border / 2.0)
        mask_3c = mask[:, :, None]

        result[y1:y2, x1:x2] = (
            restored_crop.astype(np.float32) * mask_3c
            + crop.astype(np.float32) * (1.0 - mask_3c)
        ).round().astype(np.uint8)

    return result


def upscale_frame_array(bgr_img, model, fidelity=0.85, face_model=None, adaptive_multi_pass=False):
    if face_model is not None:
        bgr_img = restore_faces_haar(bgr_img, face_model, fidelity=fidelity)

    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)

    # Pass 1
    out_tensor = tile_process(model, tensor)

    # Adaptive Pass 2: jika input sangat kecil (< 800px), jalankan 1x lagi sebelum scale 5K
    if adaptive_multi_pass and max(bgr_img.shape[:2]) < 800:
        out_tensor = tile_process(model, out_tensor.clamp(0, 1))

    out_rgb = out_tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    # Pengaman anti-black screen dari piksel NaN/Inf
    out_rgb = np.nan_to_num(out_rgb, nan=0.0, posinf=1.0, neginf=0.0)

    h_out, w_out = out_rgb.shape[:2]
    if fidelity < 0.999:
        base_up = cv2.resize(rgb, (w_out, h_out), interpolation=cv2.INTER_CUBIC)
        out_rgb = np.clip((out_rgb * fidelity) + (base_up * (1.0 - fidelity)), 0.0, 1.0)

    return (out_rgb * 255.0).round().astype(np.uint8)


def process_image(args, model, face_model, cfg):
    img = cv2.imread(args.input, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Gagal membaca gambar: {args.input}")

    has_alpha = len(img.shape) == 3 and img.shape[2] == 4
    if has_alpha:
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
    else:
        bgr = img if len(img.shape) == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        alpha = None

    final_rgb = upscale_frame_array(
        bgr, model, fidelity=args.fidelity, face_model=face_model, adaptive_multi_pass=True
    )
    h_out, w_out = final_rgb.shape[:2]

    # Hanya aktifkan RGBA jika memang ada area transparan (mencegah layar hitam di galeri)
    if has_alpha and np.any(alpha < 255):
        alpha_up = cv2.resize(alpha, (w_out, h_out), interpolation=cv2.INTER_LANCZOS4)
        raw_bytes = np.dstack((final_rgb, alpha_up)).tobytes()
        pix_fmt = "rgba"
    else:
        raw_bytes = final_rgb.tobytes()
        pix_fmt = "rgb24"

    # Adaptive 5K Longest-Edge (5120px) + Sharpening CAS
    vf = (
        f"scale='if(gte(iw,ih),5120,-2)':'if(gte(iw,ih),-2,5120)':flags=lanczos,"
        f"cas={cfg['cas']}"
    )

    # Header sRGB standar Android + kompresi lossless efisien (~5-18 MB)
    cmd = [
        args.ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{w_out}x{h_out}", "-r", "1", "-i", "pipe:0",
        "-vf", vf,
        "-map_metadata", "-1",
        "-color_range", "pc", "-color_primaries", "bt709",
        "-color_trc", "iec61966-2-1", "-colorspace", "bt709",
        "-frames:v", "1", "-c:v", "png", "-compression_level", "8", "-pred", "mixed",
        args.output,
    ]
    subprocess.run(cmd, input=raw_bytes, check=True)
    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"[SUKSES FOTO] {args.output} ({pix_fmt.upper()}, 5K Adaptive, {size_mb:.2f} MB)")


def process_video(args, model, face_model, cfg):
    probe_cmd = [
        args.ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1", args.input,
    ]
    fps_str = subprocess.check_output(probe_cmd, text=True).strip() or "30/1"

    tmp_in = "/tmp/ai_vid_in"
    tmp_out = "/tmp/ai_vid_out"
    shutil.rmtree(tmp_in, ignore_errors=True)
    shutil.rmtree(tmp_out, ignore_errors=True)
    os.makedirs(tmp_in, exist_ok=True)
    os.makedirs(tmp_out, exist_ok=True)

    try:
        subprocess.run(
            [args.ffmpeg, "-y", "-v", "error", "-i", args.input, f"{tmp_in}/frame_%06d.png"],
            check=True,
        )
        frames = sorted(os.listdir(tmp_in))
        total = len(frames)
        print(f"[VIDEO] Total {total} frame ({fps_str} FPS). Memulai AI Repair...")

        torch.set_num_threads(1)

        def handle_single_frame(idx_name):
            idx, fname = idx_name
            bgr = cv2.imread(os.path.join(tmp_in, fname), cv2.IMREAD_COLOR)
            rgb = upscale_frame_array(
                bgr, model, fidelity=args.fidelity, face_model=face_model, adaptive_multi_pass=False
            )
            bgr_out = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(tmp_out, fname), bgr_out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if (idx + 1) % 30 == 0 or (idx + 1) == total:
                print(f"Progress AI: {idx + 1}/{total} frame selesai")

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(handle_single_frame, enumerate(frames)))

        nr_filter = NR_FILTERS.get(args.nr, "")
        target_h = args.video_res
        vf = f"{nr_filter}scale=-2:{target_h}:flags=lanczos,cas={cfg['cas']}"

        cmd = [
            args.ffmpeg, "-y", "-v", "error",
            "-framerate", fps_str, "-i", f"{tmp_out}/frame_%06d.png",
            "-i", args.input,
            "-map", "0:v:0", "-map", "1:a?",
            "-vf", vf,
            "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-g", "30",
            "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709",
            "-movflags", "+faststart",
            "-c:a", "copy",
            args.output,
        ]
        if args.mode == "anime":
            cmd.insert(cmd.index("-preset") + 2, "-tune")
            cmd.insert(cmd.index("-tune") + 1, "animation")

        subprocess.run(cmd, check=True)
        size_mb = os.path.getsize(args.output) / (1024 * 1024)
        print(f"[SUKSES VIDEO] {args.output} ({target_h}p, NR={args.nr}, {size_mb:.2f} MB)")
    finally:
        shutil.rmtree(tmp_in, ignore_errors=True)
        shutil.rmtree(tmp_out, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Custom AI Photo & Video Upscaler Engine")
    parser.add_argument("--mode", required=True, choices=MODEL_CONFIG.keys())
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fidelity", type=float, default=0.85, help="Ketelitian AI 0.1 - 1.0")
    parser.add_argument("--nr", default="off", choices=["off", "1x", "2x", "3x"])
    parser.add_argument("--video-res", default="1080", choices=["1080", "1440", "2160"])
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--ffprobe", required=True)
    args = parser.parse_args()

    cfg = MODEL_CONFIG[args.mode]
    loader = ModelLoader(device=torch.device("cpu"))

    main_model_path = os.path.join(args.models_dir, cfg["file"])
    model = loader.load_from_file(main_model_path)
    assert isinstance(model, ImageModelDescriptor), f"Model utama invalid: {main_model_path}"
    model.eval()

    face_model = None
    if "face_model" in cfg:
        face_path = os.path.join(args.models_dir, cfg["face_model"])
        face_model = loader.load_from_file(face_path)
        face_model.eval()

    ext = os.path.splitext(args.input)[1].lower()
    is_video = ext in {".mp4", ".mkv", ".mov", ".webm", ".avi"}

    if is_video:
        process_video(args, model, face_model, cfg)
    else:
        process_image(args, model, face_model, cfg)


if __name__ == "__main__":
    main()
