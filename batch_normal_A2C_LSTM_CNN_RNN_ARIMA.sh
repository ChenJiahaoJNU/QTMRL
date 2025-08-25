#!/bin/bash

# 定义基础参数
SCRIPT="normal_A2C_LSTM_CNN_RNN_ARIMA.py"  # 您的主Python脚本名称
GPU_DEVICES=(3 4 5)  # 仅使用5、6、7号GPU
timesteps=1000000  # 训练总步数


# 创建实验日志和结果根目录
LOG_ROOT="./normal_A2C_LSTM_CNN_RNN_ARIMA"
RESULT_ROOT="./results_normal_A2C_LSTM_CNN_RNN_ARIMA"
mkdir -p $LOG_ROOT
mkdir -p $RESULT_ROOT

# 跟踪当前使用的GPU索引
gpu_index=0

# 函数：运行单个实验
run_experiment() {
    local script=$1
    local train_start=$2
    local train_end=$3
    local test_start=$4
    local test_end=$5
    local period=$6
    local test_year=$7

    # 构建实验名称
    local exp_name="all_models_period_${period}y_test_${test_year}"
    local log_file="${LOG_ROOT}/${exp_name}.log"
    local output_dir="${RESULT_ROOT}/${exp_name}2"
    
    # 创建结果目录
    mkdir -p $output_dir
    
    # 获取当前要使用的GPU（5、6、7号卡循环分配）
    local current_gpu=${GPU_DEVICES[$gpu_index]}
    
    echo "开始实验: $exp_name (使用GPU $current_gpu)"
    echo "训练时间: $train_start 至 $train_end"
    echo "测试时间: $test_start 至 $test_end"
    echo "日志文件: $log_file"
    
    # 在指定GPU上运行实验，后台执行
    CUDA_VISIBLE_DEVICES=$current_gpu python $script \
        --train-start "$train_start" \
        --train-end "$train_end" \
        --test-start "$test_start" \
        --test-end "$test_end" \
        --output-dir "$output_dir" \
        --total-timesteps "$timesteps" > "$log_file" 2>&1 &
    
    # 切换到下一个GPU（循环使用5→6→7→5...）
    gpu_index=$(( (gpu_index + 1) % ${#GPU_DEVICES[@]} ))
    
    # 延迟启动，避免资源竞争
    sleep 10
}

# 实验部分：2019-2021三个测试年份，分别对应5、6、7号GPU
echo "===== 开始实验（使用GPU 5、6、7） ====="
for test_year in {2019..2021}; do
    period=10  # 10年训练周期
    
    # 计算训练/测试时间范围
    train_end_year=$((test_year - 1))
    train_end="${train_end_year}-12-31"
    train_start_year=$((train_end_year - period + 1))
    train_start="${train_start_year}-01-01"
    test_start="${test_year}-01-01"
    test_end="${test_year}-12-31"
    
    # 运行实验（自动分配到5、6、7号卡）
    run_experiment "$SCRIPT" "$train_start" "$train_end" "$test_start" "$test_end" "$period" "$test_year"
done

echo "所有实验已启动，GPU分配情况："
echo "2019年测试 → GPU 5"
echo "2020年测试 → GPU 6"
echo "2021年测试 → GPU 7"
echo "日志文件位于：$LOG_ROOT"
echo "结果文件位于：$RESULT_ROOT"
    