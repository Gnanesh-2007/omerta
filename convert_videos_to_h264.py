import os
import subprocess
import imageio_ffmpeg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEOS_DIR = os.path.join(BASE_DIR, "annotated_videos")
WEB_VIDEOS_DIR = os.path.join(BASE_DIR, "web_videos")
os.makedirs(WEB_VIDEOS_DIR, exist_ok=True)

ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
print(f"Using FFmpeg: {ffmpeg_exe}")

for f in sorted(os.listdir(VIDEOS_DIR)):
    if not f.endswith(".mp4"):
        continue

    input_path = os.path.join(VIDEOS_DIR, f)
    output_path = os.path.join(WEB_VIDEOS_DIR, f)

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i", input_path,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "28",
        "-preset", "veryfast",
        "-movflags", "+faststart",
        "-vf", "scale=640:-2",
        output_path
    ]

    print(f"Converting {f} to H.264 HTML5 MP4...")
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.path.exists(output_path):
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"  -> Done: {output_path} ({size_mb:.2f} MB)")

print("All surveillance videos successfully converted to HTML5 H.264 MP4 format!")
