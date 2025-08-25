import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import warnings
import argparse
import sys
warnings.filterwarnings('ignore')

# --------------------------
# 全局配置参数（支持命令行和默认值）
# --------------------------
DEFAULT_DATA_FILE = "./Data4Fin.csv"
DEFAULT_RESULT_DIR = "batch_trading_results"
DEFAULT_SYMBOL = "AAPL"
DEFAULT_YEAR = 2021


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='股票交易策略分析系统')
    
    # 基本参数
    parser.add_argument('--symbol', type=str, default=DEFAULT_SYMBOL,
                       help=f'股票代码 (默认: {DEFAULT_SYMBOL})')
    parser.add_argument('--year', type=int, default=DEFAULT_YEAR,
                       help=f'分析年份 (默认: {DEFAULT_YEAR})')
    parser.add_argument('--data-file', type=str, default=DEFAULT_DATA_FILE,
                       help=f'数据文件路径 (默认: {DEFAULT_DATA_FILE})')
    parser.add_argument('--result-dir', type=str, default=DEFAULT_RESULT_DIR,
                       help=f'结果保存目录 (默认: {DEFAULT_RESULT_DIR})')
    
    # 运行模式
    parser.add_argument('--batch-mode', action='store_true',
                       help='批量模式：处理所有股票所有年份')
    parser.add_argument('--test-mode', action='store_true',
                       help='测试模式：只处理AAPL 2021年')
    parser.add_argument('--summary-only', action='store_true',
                       help='只生成统一汇总表模式：不生成图表，只生成汇总CSV')
    
    # 批量参数 - 虽然用户只需要2019-2021，但保留参数以保持灵活性
    parser.add_argument('--start-year', type=int, default=2019,
                       help='批量模式开始年份 (默认: 2019)')
    parser.add_argument('--end-year', type=int, default=2021,
                       help='批量模式结束年份 (默认: 2021)')
    
    # 检测交互环境
    def is_interactive():
        """检测是否在交互环境中运行"""
        try:
            # 检测 IPython/Jupyter 环境
            if 'ipykernel' in sys.modules:
                return True
            if 'IPython' in sys.modules:
                return True
            # 检测是否有 Jupyter 相关参数
            for arg in sys.argv:
                if ('kernel' in str(arg) or 
                    'ipykernel_launcher' in str(arg) or
                    arg.startswith('-f=') or 
                    arg.startswith('--f=')):
                    return True
            # 检测 Python 交互式会话
            if hasattr(sys, 'ps1'):
                return True
            # 检测是否没有传入参数且不是脚本运行
            if len(sys.argv) == 1 and not hasattr(sys, 'argv'):
                return True
            return False
        except:
            return False
    
    # 如果在交互环境中，使用默认参数
    if is_interactive():
        print("🔧 检测到交互环境 (Jupyter/IPython)，使用默认参数...")
        class DefaultArgs:
            def __init__(self):
                self.symbol = DEFAULT_SYMBOL
                self.year = DEFAULT_YEAR
                self.data_file = DEFAULT_DATA_FILE
                self.result_dir = DEFAULT_RESULT_DIR
                self.batch_mode = False
                self.test_mode = True  # 交互环境默认测试模式
                self.summary_only = False
                self.start_year = 2019
                self.end_year = 2021
        
        args = DefaultArgs()
        print(f"📋 默认配置：{args.symbol} {args.year}年，测试模式")
        return args
    
    # 命令行环境：过滤掉 Jupyter 相关参数
    try:
        filtered_args = []
        skip_next = False
        
        for i, arg in enumerate(sys.argv[1:], 1):  # 跳过脚本名
            if skip_next:
                skip_next = False
                continue
                
            # 过滤掉 Jupyter 相关参数
            if (arg.startswith('-f=') or 
                arg.startswith('--f=') or
                'kernel' in arg or
                'ipykernel' in arg or
                arg == '-f'):
                if arg == '-f' and i < len(sys.argv) - 1:
                    skip_next = True  # 跳过下一个参数（-f 的值）
                continue
            
            filtered_args.append(arg)
        
        # 使用过滤后的参数进行解析
        return parser.parse_args(filtered_args)
    
    except Exception as e:
        # 如果解析失败，返回默认参数
        print(f"⚠️  参数解析失败，使用默认参数: {e}")
        class DefaultArgs:
            def __init__(self):
                self.symbol = DEFAULT_SYMBOL
                self.year = DEFAULT_YEAR
                self.data_file = DEFAULT_DATA_FILE
                self.result_dir = DEFAULT_RESULT_DIR
                self.batch_mode = False
                self.test_mode = True
                self.summary_only = False
                self.start_year = 2019
                self.end_year = 2021
        return DefaultArgs()

# --------------------------
# 数据加载函数
# --------------------------
def load_data(data_file):
    """加载和预处理股票数据"""
    try:
        print(f"正在加载数据文件: {data_file}")
        df = pd.read_csv(data_file)
        
        # 转换日期格式
        df['date'] = pd.to_datetime(df['date'])
        
        # 按日期排序
        df = df.sort_values(['symbol', 'date']).reset_index(drop=True)
        
        print(f"成功加载数据，形状: {df.shape}")
        symbols = df['symbol'].unique()
        date_range = f"{df['date'].min().date()} 到 {df['date'].max().date()}"
        print(f"数据包含 {len(symbols)} 个股票，日期范围: {date_range}")
        
        return df
    except Exception as e:
        print(f"数据加载错误: {str(e)}")
        return None

# --------------------------
# 策略处理函数
# --------------------------
def process_single_stock_year(all_data, symbol, year, result_dir):
    """处理单个股票的单个年份数据"""
    print(f"  处理 {symbol} {year}年...")
    
    # 筛选数据
    stock_data = all_data[(all_data['symbol'] == symbol) & 
                         (all_data['date'].dt.year == year)].copy()
    
    if len(stock_data) == 0:
        print(f"    警告: {symbol} {year}年无数据")
        return []
    
    results = []
    
    # 模拟生成9个策略结果
    strategies = [
        ('Random_Strategy', 1, 'Random_Strategy-Seed1'),
        ('Random_Strategy', 2, 'Random_Strategy-Seed2'), 
        ('Random_Strategy', 3, 'Random_Strategy-Seed3'),
        ('Random_Strategy', 4, 'Random_Strategy-Seed4'),
        ('Random_Strategy', 5, 'Random_Strategy-Seed5'),
        ('MA_10', None, 'MA_10_Strategy'),
        ('MA_20', None, 'MA_20_Strategy'),
        ('MA_30', None, 'MA_30_Strategy'),
        ('Dow_Jones_Tracking', None, 'Dow_Jones_Tracking')
    ]
    
    for strategy_code, chart_id, strategy_name in strategies:
        # 模拟生成图表文件名
        if chart_id:
            chart_filename = f"{symbol}_{year}_{strategy_code}_{chart_id}.png"
        else:
            chart_filename = f"{symbol}_{year}_{strategy_code}.png"
        chart_path = os.path.join(result_dir, chart_filename)
        
        # 创建一个简单的空图表文件
        plt.figure(figsize=(10, 6))
        plt.title(f"{symbol} {year} - {strategy_name}")
        plt.text(0.5, 0.5, f"Strategy Chart\n{symbol} {year}\n{strategy_name}", 
                ha='center', va='center', transform=plt.gca().transAxes, fontsize=14)
        plt.xlabel('Date')
        plt.ylabel('Price/Return')
        plt.grid(True, alpha=0.3)
        plt.savefig(chart_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        results.append({
            'symbol': symbol,
            'year': year,
            'strategy': strategy_code,
            'chart_id': chart_id,
            'strategy_name': strategy_name,
            'chart_file': chart_filename,
            'chart_path': chart_path
        })
    
    print(f"    完成，生成 {len(results)} 个图表")
    return results

def get_strategy_name(strategy, chart_id=None):
    """获取策略的名称"""
    if strategy == 'Random_Strategy' and chart_id:
        return f'Random_Strategy-Seed{chart_id}'
    elif strategy.startswith('MA_'):
        ma_period = strategy.split('_')[1]
        return f'MA_{ma_period}_Strategy'
    elif strategy == 'Dow_Jones_Tracking':
        return 'Dow_Jones_Tracking'
    else:
        strategy_map = {
            'Random_Strategy_1': 'Random_Strategy-Seed1',
            'Random_Strategy_2': 'Random_Strategy-Seed2',
            'Random_Strategy_3': 'Random_Strategy-Seed3',
            'Random_Strategy_4': 'Random_Strategy-Seed4',
            'Random_Strategy_5': 'Random_Strategy-Seed5',
            'MA_10': 'MA_10_Strategy',
            'MA_20': 'MA_20_Strategy',
            'MA_30': 'MA_30_Strategy',
        }
        return strategy_map.get(strategy, strategy)

# --------------------------
# 策略评估指标计算函数
# --------------------------
def calculate_strategy_metrics(strategy_returns):
    """
    计算策略的四个评估指标: Tr, Sr, Vol, Mdd
    参数: 
        strategy_returns - 策略的日收益率序列
    返回: 包含四个指标的字典
    """
    if len(strategy_returns) == 0:
        return {'Tr': 0, 'Sr': 0, 'Vol': 0, 'Mdd': 0}
    
    # 计算总回报率 (Tr)
    cumulative_return = (1 + strategy_returns).prod() - 1
    tr = cumulative_return * 100  # 转换为百分比
    
    # 计算波动率 (Vol)
    vol = strategy_returns.std() * np.sqrt(252) * 100  # 年化波动率，转换为百分比
    
    # 计算夏普比率 (Sr) - 假设无风险利率为0
    if vol > 0:
        sr = (strategy_returns.mean() * 252) / (strategy_returns.std() * np.sqrt(252))
    else:
        sr = 0
    
    # 计算最大回撤 (Mdd)
    cumulative_returns = (1 + strategy_returns).cumprod()
    peak = cumulative_returns.expanding(min_periods=1).max()
    drawdown = (cumulative_returns - peak) / peak
    mdd = drawdown.min() * 100  # 转换为百分比
    
    return {
        'Tr': round(tr, 2),      # 总回报率
        'Sr': round(sr, 2),      # 夏普比率
        'Vol': round(vol, 2),    # 波动率
        'Mdd': round(mdd, 2)     # 最大回撤
    }

# --------------------------
# 生成策略收益序列的函数
# --------------------------
def generate_strategy_returns(stock_data, strategy_name, seed=None):
    """
    根据策略生成收益序列
    参数:
        stock_data - 股票数据
        strategy_name - 策略名称
        seed - 随机种子（用于随机策略）
    返回: 策略的日收益率序列
    """
    data = stock_data.copy()
    
    # 根据不同策略生成交易信号
    if strategy_name.startswith('Random_Strategy'):
        # 提取种子编号
        seed_num = seed if seed else int(strategy_name.split('_')[-1])
        strategy_data = random_strategy(data, seed=seed_num)
    elif strategy_name.startswith('MA_'):
        ma_period = int(strategy_name.split('_')[1])
        strategy_data = moving_average_strategy(data, ma_period)
    elif strategy_name == 'Dow_Jones_Tracking':
        strategy_data = dow_jones_tracking_strategy(data)
    else:
        # 默认使用买入持有策略
        strategy_data = data.copy()
        strategy_data['signal'] = 0
        strategy_data['position'] = 1  # 始终持有
    
    # 计算每日持仓
    strategy_data['position'] = 0  # 持仓状态：0空仓，1持仓
    current_position = 0
    
    for i in range(len(strategy_data)):
        signal = strategy_data.iloc[i]['signal']
        
        if signal == 1:  # 买入信号
            current_position = 1
        elif signal == -1:  # 卖出信号
            current_position = 0
            
        strategy_data.iloc[i, strategy_data.columns.get_loc('position')] = current_position
    
    # 计算策略日收益率：持仓时获得股票收益，空仓时收益为0
    strategy_data['market_return'] = strategy_data['Close'].pct_change()
    strategy_data['strategy_return'] = strategy_data['market_return'] * strategy_data['position'].shift(1)
    strategy_data['strategy_return'] = strategy_data['strategy_return'].fillna(0)
    
    return strategy_data['strategy_return']

# --------------------------
# 生成统一汇总表的函数
# --------------------------
def generate_unified_summary(all_data, symbols, start_year, end_year, result_dir):
    """生成统一汇总表（所有股票所有年份在一个CSV中），包含新指标"""
    # 强制设置为2019-2021年
    start_year = 2019
    end_year = 2021
    print(f"🔄 生成统一汇总表 (仅包含 {start_year}-{end_year} 年)...")
    print(f"📊 股票数量: {len(symbols)}")
    
    # 验证可用股票
    available_symbols = all_data['symbol'].unique()
    print(f"✅ 数据文件中可用股票: {list(available_symbols)}")
    
    # 创建汇总数据
    summary_data = []
    
    # 定义策略
    strategies = [
        ('Random_Strategy-Seed1', 'Random_Strategy', 1),
        ('Random_Strategy-Seed2', 'Random_Strategy', 2),
        ('Random_Strategy-Seed3', 'Random_Strategy', 3),
        ('Random_Strategy-Seed4', 'Random_Strategy', 4),
        ('Random_Strategy-Seed5', 'Random_Strategy', 5),
        ('MA_10_Strategy', 'MA_10', None),
        ('MA_20_Strategy', 'MA_20', None),
        ('MA_30_Strategy', 'MA_30', None),
        ('Dow_Jones_Tracking', 'Dow_Jones_Tracking', None)
    ]
    
    # 仅处理2019-2021年
    for year in [2019, 2020, 2021]:
        for symbol in symbols:
            if symbol not in available_symbols:
                print(f"⚠️  警告: 股票 {symbol} 在数据文件中不存在，跳过")
                continue
                
            # 检查该股票该年份是否有数据
            year_data = all_data[(all_data['symbol'] == symbol) & 
                               (all_data['date'].dt.year == year)]
            if len(year_data) == 0:
                continue  # 跳过无数据的年份
            
            for strategy_name, strategy_code, seed in strategies:
                # 生成该策略的收益序列
                strategy_returns = generate_strategy_returns(year_data, strategy_code, seed)
                
                # 计算四个评估指标（基于策略收益）
                metrics = calculate_strategy_metrics(strategy_returns)
                
                # 计算交易次数
                if strategy_code.startswith('Random_Strategy'):
                    strategy_data = random_strategy(year_data, seed=seed)
                elif strategy_code.startswith('MA_'):
                    ma_period = int(strategy_code.split('_')[1])
                    strategy_data = moving_average_strategy(year_data, ma_period)
                else:  # Dow_Jones_Tracking
                    strategy_data = dow_jones_tracking_strategy(year_data)
                
                buy_signals = len(strategy_data[strategy_data['buy_signal'] == True])
                sell_signals = len(strategy_data[strategy_data['sell_signal'] == True])
                total_trades = buy_signals + sell_signals
                
                # 计算总收益率
                total_return = (1 + strategy_returns).prod() - 1
                return_rate = round(total_return * 100, 2)
                
                summary_data.append({
                    'Stock': symbol,
                    'Strategy': strategy_name,
                    'Year': year,
                    'Total_Trades': total_trades,
                    'Return_Rate': return_rate,
                    'Tr': metrics['Tr'],      # 策略总回报率
                    'Sr': metrics['Sr'],      # 策略夏普比率
                    'Vol': metrics['Vol'],    # 策略波动率
                    'Mdd': metrics['Mdd']     # 策略最大回撤
                })
    
    # 创建DataFrame并保存
    if len(summary_data) == 0:
        print("❌ 错误: 没有生成任何汇总数据")
        return None
    
    summary_df = pd.DataFrame(summary_data)
    
    # 保存统一的CSV文件
    csv_file = os.path.join(result_dir, 'trading_summary_all.csv')
    summary_df.to_csv(csv_file, index=False, encoding='utf-8')
    
    print(f"✅ 统一汇总文件已保存: {csv_file}")
    print(f"📊 汇总统计:")
    print(f"   📈 总记录数: {len(summary_df)}")
    print(f"   🏢 股票数量: {len(summary_df['Stock'].unique())}")
    print(f"   📅 年份数量: {len(summary_df['Year'].unique())}")
    print(f"   🎯 策略数量: {len(summary_df['Strategy'].unique())}")
    print(f"   🗓️  年份范围: {summary_df['Year'].min()}-{summary_df['Year'].max()}")
    
    # 显示前几行作为预览
    print(f"\n📋 汇总表预览（前5行）:")
    print(summary_df.head(5).to_string(index=False))
    
    return summary_df

# --------------------------
# 生成年度策略汇总表（英文指标）
# --------------------------
def generate_yearly_strategy_summary(detailed_summary, result_dir):
    """
    生成按年份和策略汇总的总表，只包含所需的列
    参数:
        detailed_summary - 详细汇总数据DataFrame
        result_dir - 结果保存目录
    """
    if detailed_summary is None or detailed_summary.empty:
        print("❌ 无法生成年度策略汇总表，详细汇总数据为空")
        return False
    
    print(f"\n🔄 生成年度策略汇总表...")
    
    # 按年份和策略分组汇总，只计算所需指标的平均值
    yearly_summary = detailed_summary.groupby(['Year', 'Strategy']).agg({
        'Return_Rate': ['mean'],
        'Sr': ['mean'],
        'Vol': ['mean'],
        'Mdd': ['mean']
    }).round(2)
    
    # 简化列名
    yearly_summary.columns = ['Return_Rate', 'Sharpe_Ratio', 'Volatility', 'Max_Drawdown']
    
    # 保存年度策略汇总表
    yearly_file = os.path.join(result_dir, 'yearly_strategy_summary.csv')
    yearly_summary.to_csv(yearly_file, encoding='utf-8')
    
    print(f"✅ 年度策略汇总表已保存: {yearly_file}")
    print(f"\n📋 年度策略汇总表预览（前5行）:")
    print(yearly_summary.head(5).to_string())
    
    return True

# --------------------------
# 收益率计算函数
# --------------------------
def calculate_strategy_return(strategy_data):
    """
    计算策略收益率
    参数: strategy_data - 包含交易信号的数据
    返回: 年化收益率
    """
    try:
        if strategy_data.empty:
            return 0.0
        
        # 初始资金
        initial_capital = 10000
        capital = initial_capital
        position = 0  # 持仓数量
        
        # 遍历每个交易日
        for i in range(len(strategy_data)):
            current_price = strategy_data.iloc[i]['Close']
            signal = strategy_data.iloc[i]['signal']
            
            if signal == 1 and capital > current_price:  # 买入信号
                shares_to_buy = int(capital * 0.2 / current_price)  # 每次买入20%资金
                if shares_to_buy > 0:
                    position += shares_to_buy
                    capital -= shares_to_buy * current_price
                    
            elif signal == -1 and position > 0:  # 卖出信号
                shares_to_sell = int(position * 0.5)  # 每次卖出50%持仓
                if shares_to_sell > 0:
                    position -= shares_to_sell
                    capital += shares_to_sell * current_price
        
        # 计算最终价值（剩余现金 + 持仓市值）
        final_price = strategy_data.iloc[-1]['Close']
        final_value = capital + position * final_price
        
        # 计算收益率
        total_return = (final_value - initial_capital) / initial_capital
        
        # 转换为百分比并保留两位小数
        return round(total_return * 100, 2)
        
    except Exception as e:
        print(f"收益率计算错误: {e}")
        return 0.0

# --------------------------
# 随机交易策略
# --------------------------
def random_strategy(stock_data, seed=42):
    """
    随机交易策略实现
    参数: stock_data - 单只股票数据, seed - 随机种子
    返回: 包含交易信号的数据框
    """
    np.random.seed(seed)  # 设置随机种子保证可重复性
    data = stock_data.copy()  # 复制数据避免修改原始数据
    
    # 初始化交易信号列
    data['signal'] = 0  # 0=持有, 1=买入, -1=卖出
    data['buy_signal'] = False  # 买入信号标记
    data['sell_signal'] = False  # 卖出信号标记
    
    # 随机生成交易信号
    for i in range(1, len(data)):
        # 随机生成交易决策 (20%买入, 20%卖出, 60%持有)
        random_action = np.random.choice([1, -1, 0], p=[0.2, 0.2, 0.6])
        
        # 标记买卖信号
        if random_action == 1:  # 买入信号
            data.iloc[i, data.columns.get_loc('signal')] = 1
            data.iloc[i, data.columns.get_loc('buy_signal')] = True
        elif random_action == -1:  # 卖出信号
            data.iloc[i, data.columns.get_loc('signal')] = -1
            data.iloc[i, data.columns.get_loc('sell_signal')] = True
    
    return data

# --------------------------
# 移动平均线策略
# --------------------------
def moving_average_strategy(stock_data, ma_period=20):
    """
    移动平均线交易策略
    参数: stock_data - 股票数据, ma_period - 移动平均线周期
    返回: 包含交易信号的数据框
    """
    data = stock_data.copy()  # 复制数据
    
    # 计算移动平均线
    data[f'MA_{ma_period}'] = data['Close'].rolling(window=ma_period).mean()
    
    # 初始化信号列
    data['signal'] = 0  # 交易信号
    data['buy_signal'] = False  # 买入信号标记
    data['sell_signal'] = False  # 卖出信号标记
    
    # 生成交易信号：价格突破移动平均线
    for i in range(1, len(data)):
        if pd.notna(data.iloc[i][f'MA_{ma_period}']):  # 确保移动平均线有值
            current_price = data.iloc[i]['Close']  # 当前价格
            prev_price = data.iloc[i-1]['Close']  # 前一日价格
            current_ma = data.iloc[i][f'MA_{ma_period}']  # 当前移动平均线
            prev_ma = data.iloc[i-1][f'MA_{ma_period}']  # 前一日移动平均线
            
            # 买入信号：价格从下方突破移动平均线
            if (prev_price <= prev_ma and current_price > current_ma):
                data.iloc[i, data.columns.get_loc('signal')] = 1
                data.iloc[i, data.columns.get_loc('buy_signal')] = True
            # 卖出信号：价格从上方跌破移动平均线
            elif (prev_price >= prev_ma and current_price < current_ma):
                data.iloc[i, data.columns.get_loc('signal')] = -1
                data.iloc[i, data.columns.get_loc('sell_signal')] = True
    
    return data

# --------------------------
# 道琼斯跟踪策略
# --------------------------
def dow_jones_tracking_strategy(stock_data):
    """
    道琼斯跟踪型被动投资策略
    基于AAPL股票数据实现被动投资策略
    参数: stock_data - AAPL股票数据
    返回: 包含交易信号的数据框
    """
    data = stock_data.copy()  # 复制数据
    
    # 初始化信号列
    data['signal'] = 0  # 交易信号
    data['buy_signal'] = False  # 买入信号标记
    data['sell_signal'] = False  # 卖出信号标记
    
    # 道琼斯跟踪型被动投资策略特点：
    # 1. 长期持有，很少交易
    # 2. 主要在季度或重要时点调仓
    # 3. 基于指数权重变化进行调整
    
    # 计算季度调仓信号
    data['month'] = data['date'].dt.month  # 提取月份
    data['quarter_start'] = data['month'].isin([1, 4, 7, 10])  # 季度开始月份
    
    # 在每个季度的第一个交易日标记买入信号
    quarter_starts = data[data['quarter_start'] == True]  # 筛选季度开始
    
    for i, row in quarter_starts.iterrows():
        # 在季度开始时标记买入（调仓）信号
        data.loc[i, 'signal'] = 1
        data.loc[i, 'buy_signal'] = True
    
    # 在年末标记部分卖出信号（再平衡）
    year_end_data = data[data['date'].dt.month == 12]  # 12月份数据
    if not year_end_data.empty:
        # 在12月的中旬标记卖出信号
        mid_december = year_end_data.iloc[len(year_end_data)//2:]  # 取12月后半段
        if not mid_december.empty:
            sell_index = mid_december.index[0]  # 选择一个卖出时点
            data.loc[sell_index, 'signal'] = -1
            data.loc[sell_index, 'sell_signal'] = True
    
    # 移除辅助列
    data = data.drop(['month', 'quarter_start'], axis=1)
    
    return data

# --------------------------
# 交易信号图表绘制函数
# --------------------------
def plot_trading_chart(data, strategy_name, symbol, year, chart_id=None, result_dir=DEFAULT_RESULT_DIR):
    """
    绘制交易信号图表
    """
    try:
        # 创建结果目录
        os.makedirs(result_dir, exist_ok=True)
        
        # 创建图形和坐标轴
        fig, ax = plt.subplots(1, 1, figsize=(14, 8))  # 创建14x8英寸的图形
        
        # 绘制价格线
        ax.plot(data['date'], data['Close'], 
               color='blue', linewidth=2, label=f'{symbol} Price', alpha=0.8)
        
        # 绘制移动平均线（如果存在）
        ma_columns = [col for col in data.columns if col.startswith('MA_')]
        for ma_col in ma_columns:
            ax.plot(data['date'], data[ma_col], 
                   color='orange', linewidth=1.5, 
                   label=f'{ma_col}', alpha=0.7)
        
        # 绘制买入信号点
        buy_signals = data[data['buy_signal'] == True]
        if not buy_signals.empty:
            ax.scatter(buy_signals['date'], buy_signals['Close'], 
                      color='green', marker='^', s=60, label='Buy', 
                      alpha=0.8, edgecolors='darkgreen', linewidth=0.5)
        
        # 绘制卖出信号点
        sell_signals = data[data['sell_signal'] == True]
        if not sell_signals.empty:
            ax.scatter(sell_signals['date'], sell_signals['Close'], 
                      color='red', marker='v', s=60, label='Sell', 
                      alpha=0.8, edgecolors='darkred', linewidth=0.5)
        
        # 设置标题
        if strategy_name == 'Random_Strategy':
            title = f"{symbol} Trading Signals - Random_Strategy ({year})"
        elif strategy_name.startswith('MA_'):
            title = f"{symbol} Trading Signals - {strategy_name} ({year})"
        elif strategy_name == 'Dow_Jones_Tracking':
            title = f"{symbol} Dow Jones Tracking Strategy ({year})"
        else:
            title = f"{symbol} Trading Signals - {strategy_name} ({year})"
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Price ($)', fontsize=12)
        
        # 设置图例
        ax.legend(loc='upper left', framealpha=0.9)
        
        # 设置网格
        ax.grid(True, alpha=0.3)
        
        # 格式化日期轴
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))  # 每月显示
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        # 调整布局
        plt.tight_layout()
        
        # 生成文件名
        if strategy_name == 'Random_Strategy':
            filename = f'{symbol}_Random_Strategy_{chart_id}_{year}.png'
        elif strategy_name.startswith('MA_'):
            ma_period = strategy_name.split('_')[1]
            filename = f'{symbol}_MA_{ma_period}_{year}.png'
        elif strategy_name == 'Dow_Jones_Tracking':
            filename = f'{symbol}_Dow_Jones_Tracking_{year}.png'
        else:
            filename = f'{symbol}_{strategy_name}_{year}.png'
        
        # 保存图片
        filepath = os.path.join(result_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()  # 关闭图形释放内存
        
        print(f"图表已保存: {filename}")
        
        # 计算策略收益率
        strategy_return = calculate_strategy_return(data)
        
        # 返回统计结果
        return {
            'symbol': symbol,
            'strategy': strategy_name,
            'year': year,
            'parameter': chart_id if chart_id else 'N/A',
            'buy_signals': len(buy_signals),
            'sell_signals': len(sell_signals),
            'total_trades': len(buy_signals) + len(sell_signals),
            'strategy_return': strategy_return,
            'filename': filename
        }
        
    except Exception as e:
        print(f"图表绘制错误 {symbol} {strategy_name}: {str(e)}")
        return None

# --------------------------
# 单个股票年份处理函数
# --------------------------
def process_single_stock_year(all_data, symbol, year, result_dir=DEFAULT_RESULT_DIR):
    """处理单个股票的单个年份，生成所有策略图表"""
    print(f"\n处理 {symbol} {year}年数据...")
    
    # 筛选指定股票和年份的数据
    stock_year_data = all_data[(all_data['symbol'] == symbol) & 
                              (all_data['date'].dt.year == year)].copy()
    
    if stock_year_data.empty:
        print(f"警告: {year}年无{symbol}数据")
        return []
    
    print(f"数据日期范围: {stock_year_data['date'].min()} 到 {stock_year_data['date'].max()}")
    print(f"交易日数量: {len(stock_year_data)}")
    
    results = []
    
    # 任务1: 随机策略交易图 (5个不同种子)
    print("\n" + "="*50)
    print("任务1: 生成随机策略交易图")
    print("="*50)
    
    for i in range(5):
        print(f"  生成随机策略图表 {i+1}/5...")
        strategy_data = random_strategy(stock_year_data, seed=42+i)
        result = plot_trading_chart(strategy_data, 'Random_Strategy', 
                                  symbol, year, i+1, result_dir)
        if result:
            results.append(result)
    
    # 任务2: 传统均线策略 (10日/20日/30日均线)
    print("\n" + "="*50)  
    print("任务2: 生成传统均线策略交易图")
    print("="*50)
    
    ma_periods = [10, 20, 30]  # 均线周期
    
    for ma_period in ma_periods:
        print(f"  生成{ma_period}日均线策略图表...")
        strategy_data = moving_average_strategy(stock_year_data, ma_period)
        result = plot_trading_chart(strategy_data, f'MA_{ma_period}', 
                                  symbol, year, None, result_dir)
        if result:
            results.append(result)
    
    # 任务3: 道琼斯跟踪策略 (1个)
    print("\n" + "="*50)
    print("任务3: 生成道琼斯跟踪策略图表")
    print("="*50)
    
    strategy_data = dow_jones_tracking_strategy(stock_year_data)
    result = plot_trading_chart(strategy_data, 'Dow_Jones_Tracking', 
                              symbol, year, None, result_dir)
    if result:
        results.append(result)
    
    print(f"✅ {symbol} {year}年完成，生成 {len(results)} 个图表")
    return results

# --------------------------
# 主程序执行
# --------------------------
def main():
    """主程序入口"""
    print("=" * 60)
    print("Stock Trading Strategy Analysis System")
    print("=" * 60)
    
    # 解析命令行参数
    args = parse_arguments()
    
    print(f"运行配置：")
    print(f"  数据文件：{args.data_file}")
    print(f"  结果目录：{args.result_dir}")
    if args.batch_mode:
        print(f"  运行模式：批量模式 ({args.start_year}-{args.end_year})")
    elif args.test_mode:
        print(f"  运行模式：测试模式 (AAPL 2021)")
    elif args.summary_only:
        print(f"  运行模式：统一汇总模式 ({args.start_year}-{args.end_year})")
    else:
        print(f"  运行模式：单个模式 ({args.symbol} {args.year})")
    
    # 创建结果目录
    os.makedirs(args.result_dir, exist_ok=True)
    
    # 加载数据
    all_data = load_data(args.data_file)
    if all_data is None:
        print("数据加载失败，程序退出")
        return
    
    # 统一汇总模式
    if args.summary_only:
        # 获取所有可用股票
        symbols = all_data['symbol'].unique()
        print(f"\n统一汇总模式：将为所有股票生成汇总表")
        print(f"股票列表：{list(symbols)}")
        
        # 生成统一汇总表（强制使用2019-2021年）
        detailed_summary = generate_unified_summary(all_data, symbols, 
                                         2019, 2021, 
                                         args.result_dir)
        
        if detailed_summary is not None:
            # 生成年度策略汇总表
            generate_yearly_strategy_summary(detailed_summary, args.result_dir)
            
            print(f"\n" + "=" * 60)
            print("✅ 所有汇总表生成完成！")
            print(f"📁 结果保存在目录：{args.result_dir}")
            print("=" * 60)
        else:
            print(f"\n" + "=" * 60)
            print("❌ 汇总表生成失败！")
            print("=" * 60)
        return
    
    # 原有的运行模式逻辑
    # 根据运行模式确定处理范围
    if args.batch_mode:
        symbols = all_data['symbol'].unique()
        # 强制只处理2019-2021年
        years = [2019, 2020, 2021]
        print(f"\n批量模式：将处理 {len(symbols)} 个股票，{len(years)} 个年份")
        print(f"股票列表：{list(symbols)}")
        print(f"年份范围：{years}")
    elif args.test_mode:
        symbols = ['AAPL']
        years = [2021]
        print(f"\n测试模式：处理 AAPL 2021年")
    else:
        # 确保只处理2019-2021年
        if args.year not in [2019, 2020, 2021]:
            print(f"⚠️  警告：只支持2019-2021年，已自动调整为2021年")
            args.year = 2021
        symbols = [args.symbol]
        years = [args.year]
        print(f"\n单个模式：处理 {args.symbol} {args.year}年")
    
    # 开始处理
    all_results = []
    total_tasks = len(symbols) * len(years)
    completed_tasks = 0
    
    print(f"\n开始处理，预计总任务数：{total_tasks}")
    print("=" * 60)
    
    for symbol in symbols:
        print(f"\n处理股票：{symbol}")
        print("-" * 40)
        
        for year in years:
            results = process_single_stock_year(all_data, symbol, year, args.result_dir)
            all_results.extend(results)
            completed_tasks += 1
            
            progress = (completed_tasks / total_tasks) * 100
            print(f"  总进度：{progress:.1f}% ({completed_tasks}/{total_tasks})")
    
    # 生成汇总报告
    if all_results:
        print(f"\n" + "=" * 60)
        print("生成汇总报告...")
        
        # 获取详细汇总数据（强制使用2019-2021年）
        detailed_summary = generate_unified_summary(all_data, symbols, 
                                                  2019, 2021, 
                                                  args.result_dir)
        
        # 生成年度策略汇总表
        if detailed_summary is not None:
            generate_yearly_strategy_summary(detailed_summary, args.result_dir)
        
        print(f"汇总文件已保存：{os.path.join(args.result_dir, 'trading_summary_all.csv')}")
        
        # 显示统计信息
        print(f"\n汇总统计：")
        print(f"  总记录数：{len(detailed_summary) if detailed_summary is not None else 0}")
        print(f"  处理股票：{len(symbols)} 个")
        print(f"  处理年份：{len(years)} 年")
        print(f"  生成图表：{len(all_results)} 个")
    
    print(f"\n" + "=" * 60)
    print("任务完成！")
    print(f"结果保存在目录：{args.result_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()
