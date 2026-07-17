import argparse
import time
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--prompt", default="A simple wooden cube")
    parser.add_argument("--output", default="/tmp/sage-trellis-smoke.glb")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()

    health = requests.get(f"{args.url}/health", timeout=10)
    health.raise_for_status()
    print("Health:", health.json(), flush=True)

    response = requests.post(
        f"{args.url}/generate",
        json={"input_text": args.prompt, "seed": 1},
        timeout=15,
    )
    response.raise_for_status()
    job_id = response.json()["job_id"]
    print("Job:", job_id, flush=True)

    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        result = requests.get(f"{args.url}/job/{job_id}", timeout=30)
        if result.status_code == 202:
            print(".", end="", flush=True)
            time.sleep(5)
            continue
        result.raise_for_status()
        if result.content[:4] != b"glTF":
            raise RuntimeError("TRELLIS response is not a binary GLB")
        output = Path(args.output)
        output.write_bytes(result.content)
        print(f"\nGLB: {output} ({output.stat().st_size} bytes)")
        return
    raise TimeoutError(f"TRELLIS job {job_id} exceeded {args.timeout}s")


if __name__ == "__main__":
    main()
