source ~/.bashrc
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

conda activate "${CONDA_ENV_NAME:-simgen}"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export LIBRARY_PATH=$CONDA_PREFIX/lib:$LIBRARY_PATH
export CPATH=$CONDA_PREFIX/include:$CPATH
export PKG_CONFIG_PATH=$CONDA_PREFIX/lib/pkgconfig:$PKG_CONFIG_PATH

if [ "${ISAAC_SIM_ON_WINDOWS:-0}" != "1" ]; then
    while true; do echo "Starting at $(date)..."; ./client/isaac_sim_conda.sh --no-window omni.isaac.sim --enable isaac.sim.mcp_extension; echo "Crashed at $(date), restarting..."; done &
else
    echo "Using Windows-hosted Isaac Sim at ${ISAAC_MCP_HOST}:${ISAAC_MCP_PORT:-18080}"
fi
cd ./client


layout_id=layout_xxxxxxxx # to be filled
python client_generation_scene_aug.py \
    --base_layout_dict_path ../server/results/${layout_id}/${layout_id}.json \
    --from_task_required_objects \
    --server_paths ../server/layout_wo_robot_scene_aug.py
