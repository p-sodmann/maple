"""Run inside SeedVR2's venv. Keep its CLI and model cache, replacing 8-bit still-image I/O."""
import sys
from pathlib import Path


def main():
    # The first argument names the local CLI selected by --seedvr2-dir.
    cli_path = Path(sys.argv.pop(1))
    sys.path.insert(0, str(cli_path.parent))
    import inference_cli as cli
    import cv2
    import numpy as np
    import torch

    def process_image(input_path, args, device_list, output_path=None,
                      format_auto_detected=False, runner_cache=None):
        frame = cv2.imread(str(input_path), cv2.IMREAD_UNCHANGED)
        if frame is None or frame.dtype != np.uint16 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected a 16-bit RGB PNG at {input_path}")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 65535
        frames = torch.from_numpy(rgb[None]).half()
        if len(device_list) > 1:
            result = cli._gpu_processing(frames, device_list, args)
        else:
            result = cli._single_gpu_direct_processing(frames, args, device_list[0], runner_cache)
        pixels = result[0].float().cpu().numpy()
        bgr = cv2.cvtColor(np.clip(pixels, 0, 1), cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(output_path), np.rint(bgr * 65535).astype(np.uint16)):
            raise OSError(f"Could not write {output_path}")
        return 1

    cli.process_single_file = process_image
    cli.main()


if __name__ == "__main__":
    main()
