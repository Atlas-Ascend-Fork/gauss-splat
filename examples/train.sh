export ASCEND_RT_VISIBLE_DEVICES=0
export TASK_QUEUE_ENABLE=2

# 3dgs / cbs 冒烟：各跑 20 步，确认训练链路可拉通、loss 有限。
# 用法：bash train.sh [3dgs|cbs|all]，默认 all（依次跑两条）。
# 数据集：examples/data/360_v2/garden（python datasets/download_dataset.py）

# 1) 3dgs 后端冒烟（A2/A3/A5）
run_3dgs() {
    python train.py --data_dir data/360_v2/garden --result_dir results/smoke_3dgs --max_steps 20 --eval_steps -1
}

# 2) cbs 后端冒烟（仅 A5；固定 tile_size 16 / 初始不透明度 1.0）
run_cbs() {
    python train.py --render-backend cbs --is-channel-first \
        --data_dir data/360_v2/garden --result_dir results/smoke_cbs --max_steps 20 --eval_steps -1
}

case "${1:-all}" in
    3dgs) run_3dgs ;;
    cbs)  run_cbs ;;
    all)  run_3dgs; run_cbs ;;
    *)    echo "usage: bash train.sh [3dgs|cbs|all]"; exit 1 ;;
esac
