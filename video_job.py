"""
Chạy:
    python video_job.py duongdan\\video.mp4
    python video_job.py duongdan\\video.mp4 --every 2      (2 giây lấy 1 khung, nhanh hơn)
Nhấn Ctrl+C để dừng
"""
import argparse
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Nhận diện phương tiện và biển số trong video ngắn")
    ap.add_argument("video", help="đường dẫn file video")
    ap.add_argument("--every", type=float, default=None,
                    help="lấy 1 khung mỗi bấy nhiêu giây (mặc định 1.0)")
    args = ap.parse_args()

    src = Path(args.video)
    if not src.is_file():
        sys.exit(f"Không tìm thấy file: {src}")

    import video as V   # nạp model (mất một lúc)

    job_dir = V.make_job_dir(src.name)
    print(f"[VIDEO] Kết quả sẽ nằm trong: {job_dir}")
    try:
        summary = V.run_video_job(src, job_dir, video_name=src.name,
                                  every=args.every or V.EVERY_SECONDS)
    except KeyboardInterrupt:
        print("\n[VIDEO] Đã dừng. Các khung đã xong vẫn nằm trong thư mục job.")
        return

    print(f"\n[VIDEO] {summary['status']}: {summary['frames_done']} khung trong "
          f"{summary['seconds_elapsed']} giây")
    print("Số xe nhiều nhất trong một khung:", summary["counts"])
    for p in summary["plates"]:
        print(f"  {p['plate']:12s} {p['type']:11s} giây {p['first_t']:>5}  "
              f"thấy {p['frames_seen']} khung  tin cậy {int(p['plate_conf'] * 100)}%")
    print(f"\nXem kết quả: {job_dir}")


if __name__ == "__main__":
    main()