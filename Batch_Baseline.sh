#!/bin/bash

echo "=========================================="
echo "股票交易策略批量分析脚本"
echo "=========================================="

# 配置参数
DATA_FILE="./Data4Fin.csv"
PYTHON_SCRIPT="Baseline.py"
RESULT_DIR="batch_Baseline"
# 图表生成年份：只生成2021和2022年的图表
CHART_YEARS=(2021 2022)
# 汇总表年份：包含所有年份的数据
SUMMARY_START_YEAR=2010
SUMMARY_END_YEAR=2022

# 获取数据中的所有股票代码
get_available_symbols() {
    echo "读取数据文件中的股票代码..."
    if [ -f "$DATA_FILE" ]; then
        SYMBOLS=($(tail -n +2 "$DATA_FILE" | cut -d',' -f1 | sort | uniq))
        echo "找到股票代码: ${SYMBOLS[@]}"
    else
        echo "数据文件不存在，使用默认股票代码"
        SYMBOLS=("AAPL" "AXP" "BAC" "CCL" "CVX" "JNJ" "MRO" "MSFT" "NVDA" "OXY" "RCL")
    fi
}

# 检查文件和环境
echo "检查文件..."
if [ ! -f "$DATA_FILE" ]; then
    echo "找不到数据文件: $DATA_FILE"
    exit 1
fi

if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "找不到Python脚本: $PYTHON_SCRIPT"
    exit 1
fi

echo "文件检查通过"

# 检查Python环境
echo "检查Python环境..."
if command -v python &> /dev/null; then
    PYTHON_CMD="python"
elif command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
else
    echo "Python未找到，请安装Python"
    exit 1
fi

echo "Python: $($PYTHON_CMD --version)"

# 获取可用股票代码
get_available_symbols

# 计算预计生成的图表数量
CHART_COUNT=$((${#SYMBOLS[@]} * ${#CHART_YEARS[@]} * 9))

echo ""
echo "批量分析配置："
echo "   数据文件：$DATA_FILE"
echo "   Python脚本：$PYTHON_SCRIPT"
echo "   结果目录：$RESULT_DIR"
echo "   目标股票：${SYMBOLS[@]}"
echo "   图表年份：${CHART_YEARS[@]}"
echo "   汇总年份：$SUMMARY_START_YEAR - $SUMMARY_END_YEAR"
echo "   预计图表：约 $CHART_COUNT 个PNG文件"
echo ""

read -p "开始批量分析？[y/N]: " -n 1 -r
echo ""
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "已取消"
    exit 0
fi

# 创建结果目录
mkdir -p "$RESULT_DIR"
echo "创建结果目录: $RESULT_DIR"

echo ""
echo "开始批量分析..."
echo "=========================================="

# 统计变量
TOTAL_TASKS=$((${#SYMBOLS[@]} * ${#CHART_YEARS[@]}))
COMPLETED_TASKS=0
GENERATED_CHARTS=0
START_TIME=$(date +%s)

echo "第一阶段：生成图表（${#CHART_YEARS[@]}年数据）"
echo "预计总任务数：$TOTAL_TASKS"
echo ""

# 主循环：处理每个股票的每个年份（只生成图表）
for symbol in "${SYMBOLS[@]}"; do
    echo "处理股票：$symbol"
    echo "----------------------------------------"
    
    for year in "${CHART_YEARS[@]}"; do
        echo "  处理 $symbol $year年..."
        
        # 执行单个股票年份的分析（显示错误信息）
        if $PYTHON_CMD "$PYTHON_SCRIPT" \
            --symbol "$symbol" \
            --year "$year" \
            --data-file "$DATA_FILE" \
            --result-dir "$RESULT_DIR"; then
            
            echo "    成功完成"
            GENERATED_CHARTS=$((GENERATED_CHARTS + 9))
        else
            echo "    处理失败 - 错误代码: $?"
            echo "    跳过此股票年份，继续处理..."
        fi
        
        # 删除可能生成的单个汇总文件（防止干扰最终汇总）
        rm -f "$RESULT_DIR/trading_summary_all.csv" 2>/dev/null
        
        # 更新进度
        COMPLETED_TASKS=$((COMPLETED_TASKS + 1))
        PROGRESS=$((COMPLETED_TASKS * 100 / TOTAL_TASKS))
        echo "    总进度：$PROGRESS% ($COMPLETED_TASKS/$TOTAL_TASKS)"
        echo ""
    done
done

echo "=========================================="
echo "第二阶段：生成统一汇总表（${SUMMARY_START_YEAR}-${SUMMARY_END_YEAR}年数据）"

# 使用新的 --summary-only 模式生成统一汇总表
$PYTHON_CMD "$PYTHON_SCRIPT" \
    --summary-only \
    --start-year "$SUMMARY_START_YEAR" \
    --end-year "$SUMMARY_END_YEAR" \
    --data-file "$DATA_FILE" \
    --result-dir "$RESULT_DIR"

# 计算总耗时
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
MINUTES=$((DURATION / 60))
SECONDS=$((DURATION % 60))

echo ""
echo "=========================================="
echo "🎉 批量分析完成！"
echo "=========================================="
echo "📊 执行统计："
echo "   ⏱️  总耗时：${MINUTES}分${SECONDS}秒"
echo "   🏢 处理股票：${#SYMBOLS[@]} 个"
echo "   📅 图表年份：${#CHART_YEARS[@]} 年 (${CHART_YEARS[*]})"
echo "   📊 汇总年份：$SUMMARY_START_YEAR-$SUMMARY_END_YEAR"
echo "   🖼️  生成图表：约 $GENERATED_CHARTS 个"
echo "   📁 结果目录：$RESULT_DIR"
echo ""
echo "📂 输出文件："
echo "   🖼️  PNG图表：$RESULT_DIR/*.png"
echo "   📊 统一汇总表：$RESULT_DIR/trading_summary_all.csv"
echo ""

# 检查最终结果
FINAL_SUMMARY="$RESULT_DIR/trading_summary_all.csv"
if [ -f "$FINAL_SUMMARY" ]; then
    SUMMARY_LINES=$(wc -l < "$FINAL_SUMMARY" 2>/dev/null || echo "0")
    echo "✅ 统一汇总表生成成功！"
    echo "   📊 汇总表行数：$((SUMMARY_LINES - 1)) 条记录"
else
    echo "❌ 统一汇总表生成失败！"
fi

echo ""
echo "🎯 脚本执行完毕"
read -p "按任意键关闭..." -n 1