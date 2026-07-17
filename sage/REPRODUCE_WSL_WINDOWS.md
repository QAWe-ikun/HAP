# Reproducing SAGE with WSL and Windows Isaac Sim

This checkout supports Isaac Sim 6.0.1 on Windows while the SAGE Python
processes run in WSL. The repository originally targeted Isaac Sim 4.2.0.

## 1. Start Isaac Sim on Windows

Run PowerShell from the integrated workspace root:

```powershell
Set-Location E:\project\HAP
.\scripts\start_hap_sim_windows.ps1
```

The launcher loads the repository extension directly and listens on TCP 18080.
The Windows firewall should allow this port only on the Private/WSL network.

The Isaac Sim Python environment needs `xatlas`:

```powershell
E:\isaac-sim-standalone-6.0.1-windows-x86_64\python.bat -m pip install xatlas
```

## 2. Configure WSL

From the repository root in WSL:

```bash
cd /mnt/e/project/HAP
source scripts/setup_wsl.sh
cd sage
source scripts/windows_isaac_wsl.env.example
bash scripts/preflight_wsl.sh
```

The example discovers the Windows host address from WSL's default route and
sets port 18080. Test the socket after Isaac Sim reports that the MCP server is
running:

```bash
python -c 'import os,socket; socket.create_connection((os.environ["ISAAC_MCP_HOST"], int(os.environ["ISAAC_MCP_PORT"])), 10); print("connected")'
```

If `conda` is not installed, install Miniconda and create the Python 3.10
environment before running the preflight:

```bash
wget -O /tmp/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda create -n simgen python=3.10 pip -y
conda activate simgen
```

## 3. Model services

Keep all heavyweight model caches on `F:` and install the TRELLIS runtime:

```bash
cd /mnt/e/project/HAP/sage
bash scripts/install_wsl_model_cache.sh
bash scripts/install_wsl_trellis.sh
bash scripts/start_wsl_trellis_background.sh
curl http://127.0.0.1:8080/health
```

The default paths are under `/mnt/f/models/SAGE`, including Hugging Face,
MatFuse, OpenCLIP, Taming Transformers, and TRELLIS. The background launcher
uses WSL systemd; inspect and stop it with:

```bash
journalctl --user -u sage-trellis.service -f
bash scripts/stop_wsl_trellis.sh
```

`client/key.json` must point at an OpenAI-compatible Qwen3-VL service. The
general-purpose LLM is configured separately and defaults to the hosted
`qwen3.7-max` model:

```json
{
  "API_TOKEN": "<VLM API key>",
  "API_URL_QWEN": "https://dashscope.aliyuncs.com/compatible-mode/v1",
  "MODEL_NAME": "qwen3-vl-plus",
  "LLM_API_TOKEN": "<DashScope key; may be empty when API_TOKEN is the same key>",
  "LLM_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
  "LLM_MODEL": "qwen3.7-max"
}
```

The same values may instead be supplied through `QWEN_API_KEY`,
`DASHSCOPE_API_KEY`, `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` environment
variables. Environment variables take precedence. TRELLIS must likewise be
configured as a reachable service.

For a single DashScope account, the simplest WSL configuration is:

```bash
export DASHSCOPE_API_KEY="sk-..."
export API_URL_QWEN="https://dashscope.aliyuncs.com/compatible-mode/v1"
export QWEN_VLM_MODEL="qwen3-vl-plus"
export QWEN_MAX_TOKENS="32768"
export LLM_MODEL="qwen3.7-max"
```

Persist the currently exported WSL settings (including the DashScope key) in
the Git-ignored repository `.env` file:

```bash
bash scripts/save_wsl_env.sh
```

Download the minimum Holodeck door/material data required by room generation.
It is stored on F: under `/mnt/f/models/SAGE/objathor-assets`:

```bash
bash scripts/install_objathor_base_data.sh
```

## 4. Generate a room

After the WSL Python environment, model endpoints, TRELLIS, and Objathor data
are ready:

```bash
bash client/scripts/generate_from_room_desc.sh "A small modern bedroom."
```

The launcher activates `simgen`, enables the Windows proxy, selects the F-drive
model cache, discovers the Windows host address, and connects to Isaac Sim on
port 18080. Run it from the WSL shell where `DASHSCOPE_API_KEY` is exported.

The standalone `bpy` package exported by the authors is not available from
PyPI for Linux/Python 3.10. It is only imported by offline evaluation and
Blender rendering scripts, not by the room-generation MCP path. Run those
scripts through a matching Blender installation if they are needed later.

The generation scripts no longer assume that the repository is located at
`~/SAGE`.
