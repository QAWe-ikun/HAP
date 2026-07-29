# Holodeck native reproduction

This procedure runs the pinned official Holodeck tree without changing its
generation algorithm. The target artifact is the native house JSON (including
object asset IDs, positions, and rotations) plus the top-down image rendered by
the released AI2-THOR pipeline. No local evaluation metric is introduced.

## Pinned source and storage

- Source: `baselines/upstreams/holodeck`
- Revision: `362b8ed948b867b69a72f1f9491f4caa88419bfc`
- Objathor data: `/mnt/f/3D_Datasets/HAP_baselines/holodeck/objathor`
- Model caches: `/mnt/f/models/HAP`
- Outputs: `/mnt/f/outputs/HAP/baselines/holodeck`

The released code uses Objathor version `2023_09_23`. Its downloads are about
22.0 GiB in total: 21.58 GiB assets, 370 MiB retrieval features, 73 MiB
Holodeck base data, and 9 MiB annotations.

This is a **pinned released-code reproduction**, not a paper-exact API-model
reproduction. The paper reports `gpt-4-1106-preview`, whereas revision
`362b8ed948b867b69a72f1f9491f4caa88419bfc` sets `LLM_MODEL_NAME` to
`gpt-4o-2024-05-13`. Do not silently substitute a current model and report the
result as either the native released baseline or the paper-exact baseline.

## WSL Conda environment

```bash
cd /mnt/e/project/HAP
source baselines/scripts/activate_storage.sh

conda create -y -n holodeck python=3.10 pip
conda activate holodeck

cd baselines/upstreams/holodeck
pip install attrs
pip install -r requirements.txt
pip install --extra-index-url https://ai2thor-pypi.allenai.org \
  ai2thor==0+8524eadda94df0ab2dbb2ef5a577e4d37c712897
pip install \
  numpy==1.26.4 opencv-python==4.10.0.84 moviepy==1.0.3 \
  transformers==4.44.2 sentence-transformers==3.0.1 \
  huggingface-hub==0.24.6 open-clip-torch==2.26.1
pip install -e . --no-deps
```

The second install command is an environment compatibility lock, not an
algorithm change. The upstream file leaves those packages unpinned; current
2026 releases otherwise install NumPy 2.x, MoviePy 2.x, and Transformers 5.x,
which cannot import with the official PyTorch 1.13.1 stack.

If WSL cannot reach PyPI while a Windows proxy listens on port 7890, export the
WSL default gateway as the proxy only for installation. For the current WSL NAT
configuration that address is `172.17.160.1`:

```bash
export HTTP_PROXY=http://172.17.160.1:7890
export HTTPS_PROXY=http://172.17.160.1:7890
```

Do not store the OpenAI key in this repository. The official program reads
`OPENAI_API_KEY` from the environment.

Cache the two retrieval encoders on F: before the first generation run:

```bash
python /mnt/e/project/HAP/baselines/scripts/cache_holodeck_models.py
```

Check that the account can still call the exact released model through the
exact legacy LangChain wrapper (the request is limited to one output token):

```bash
python /mnt/e/project/HAP/baselines/scripts/check_holodeck_api.py
```

## Official data

```bash
conda activate holodeck
export OBJATHOR_ASSETS_BASE_DIR=/mnt/f/3D_Datasets/HAP_baselines/holodeck/objathor
export TMPDIR=/mnt/f/outputs/HAP/baselines/holodeck/tmp
mkdir -p "$TMPDIR"

python -m objathor.dataset.download_holodeck_base_data \
  --version 2023_09_23 --path "$OBJATHOR_ASSETS_BASE_DIR"
python -m objathor.dataset.download_assets \
  --version 2023_09_23 --path "$OBJATHOR_ASSETS_BASE_DIR"
python -m objathor.dataset.download_annotations \
  --version 2023_09_23 --path "$OBJATHOR_ASSETS_BASE_DIR"
python -m objathor.dataset.download_features \
  --version 2023_09_23 --path "$OBJATHOR_ASSETS_BASE_DIR"

unset TMPDIR
```

The checked-out code reads `OBJATHOR_ASSETS_BASE_DIR`. This is the effective
variable name in `ai2holodeck/constants.py`; the upstream README's
`OBJAVERSE_ASSETS_DIR` wording does not match that implementation.

Keep `TMPDIR` on F: when using the official downloader. Objathor 0.0.8 extracts
to a temporary directory and then calls `os.rename`; the default WSL `/tmp` and
the `/mnt/f` destination are different filesystems, for which that rename
fails. Pointing the temporary directory to F: preserves the released extraction
logic without editing upstream code. Restore the Linux default before starting
AI2-THOR because its FIFO server needs `mkfifo`, which is unsupported on a
Windows-mounted F: path.

## Generate and load one native scene

The official release selects `gpt-4o-2024-05-13`. Keep that model unchanged for
the native baseline. If the API account can no longer call that dated model,
record the upstream API failure; a different model is an adapted protocol.

```bash
cd /mnt/e/project/HAP/baselines/upstreams/holodeck
conda activate holodeck

export OBJATHOR_ASSETS_BASE_DIR=/mnt/f/3D_Datasets/HAP_baselines/holodeck/objathor
export HF_HOME=/mnt/f/models/HAP/huggingface
export HF_HUB_CACHE=/mnt/f/models/HAP/huggingface/hub
export TORCH_HOME=/mnt/f/models/HAP/torch

python -m ai2holodeck.main \
  --query "a small living room with a sofa, a coffee table, and a floor lamp" \
  --save_dir /mnt/f/outputs/HAP/baselines/holodeck \
  --generate_image True \
  --generate_video False \
  --use_milp False \
  --single_room True
```

The same command is available as a repository wrapper. It changes no model or
generation setting and stops before any API request if the key is absent:

```bash
export OPENAI_API_KEY='...'
bash /mnt/e/project/HAP/baselines/scripts/run_holodeck_smoke.sh
```

`--use_milp False` selects the official DFS layout solver recommended by the
release. With `--generate_image True`, Holodeck loads the generated house and
its procedural assets through AI2-THOR before saving the top-down PNG. A
successful run therefore provides both the requested native pose output and an
AI2-THOR load/render smoke test.

The released base data also includes example scene JSON files. To test the
native JSON-to-AI2-THOR path independently of the OpenAI API, render one with
the thin wrapper below; it calls Holodeck's released `get_top_down_frame`
function unchanged:

```bash
python /mnt/e/project/HAP/baselines/scripts/render_holodeck_scene.py \
  --scene "$OBJATHOR_ASSETS_BASE_DIR/holodeck/2023_09_23/scenes/a_living_room-2023-12-09-23-47-35-318800/a_living_room.json" \
  --asset-dir "$OBJATHOR_ASSETS_BASE_DIR/2023_09_23/assets" \
  --output /mnt/f/outputs/HAP/baselines/holodeck/official-example-top-down.png
```

This real-asset smoke test was completed successfully on 2026-07-28. The
official living-room JSON loaded its Objathor assets and produced a 1024 x 1024
top-down image at the output path above. This verifies scene JSON loading and
native asset poses, but it does not replace the remaining text-to-scene API
generation run.

Holodeck's native simulator is AI2-THOR/Unity. The locally installed Isaac Sim
is not involved in this baseline; importing a Holodeck result into Isaac Sim
would be a separate adaptation.

## Qwen3.7-Max provider adaptation

This optional track replaces only the obsolete LLM transport with Alibaba
Cloud Model Studio's OpenAI-compatible Chat Completions API. It must be named
`Holodeck-Qwen3.7-Max`; it is not the native or paper-exact Holodeck baseline.
The adapter keeps all released prompts, parsers, retrieval encoders, DFS layout
settings, and AI2-THOR output unchanged.

Model Studio API keys and endpoints are region/workspace specific. Copy the
`compatible-mode/v1` base URL shown for the workspace rather than committing it
or the key to this repository:

```bash
conda activate holodeck
export DASHSCOPE_API_KEY='...'
export HOLODECK_QWEN_BASE_URL='https://<WorkspaceId>.cn-beijing.maas.aliyuncs.com/compatible-mode/v1'
python /mnt/e/project/HAP/baselines/scripts/check_holodeck_qwen_api.py
bash /mnt/e/project/HAP/baselines/scripts/run_holodeck_qwen.sh
```

For the current workstation, the existing SAGE environment file already
contains `DASHSCOPE_API_KEY` and `API_URL_QWEN`. Load it explicitly without
copying credentials into HAP:

```bash
HOLODECK_ENV_FILE=/mnt/e/project/SAGE/.env \
  bash /mnt/e/project/HAP/baselines/scripts/run_holodeck_qwen.sh
```

The default model is `qwen3.7-max`. The default explicitly sets
`enable_thinking=false` so Holodeck receives only the requested strict-format
answer within its original 2048-token limit. The adapter preserves the released
LangChain sampling defaults (`temperature=0.7`, `top_p=1.0`) and retry budget.
A snapshot can be selected with `HOLODECK_QWEN_MODEL`, but it must be recorded
with the result.

The wrapper defaults object selection to sequential execution because the
released `multiprocessing.Pool(4)` can fork after PyTorch/OpenCLIP has created
threads and deadlock under WSL. For the single-room smoke test this calls the
same `plan_room` once, changing scheduling only. Set
`HOLODECK_OBJECT_SELECTION_MULTIPROCESSING=true` only on a platform where the
released pool is known to work.

The released small-object stage creates another four-process pool after the
same model initialization and has the same WSL deadlock. The adapter schedules
that pool's original `map` calls sequentially by default. Override with
`HOLODECK_SMALL_OBJECT_MULTIPROCESSING=true` only after validating the native
pool on the target platform.

The Qwen-adapted end-to-end smoke test completed successfully on 2026-07-28.
It generated a native one-room Holodeck JSON, loaded the selected Objathor
assets in AI2-THOR, rendered the top-down PNG, and passed the required
`assetId`/`position`/`rotation` checks. The verified artifacts are under:

`/mnt/f/outputs/HAP/baselines/holodeck-qwen3.7-max/a_small_living_room_with_a_sof-2026-07-28-17-31-09-960266/`
