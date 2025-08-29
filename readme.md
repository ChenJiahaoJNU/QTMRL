# 安装

conda create -n QRL python=3.7.16

conda init

conda activate QRL

pip install -r requirements.txt

# 多指标数据集下载

huggingface-cli download --repo-type dataset Changahou/Data4Fin Data4Fin.csv --local-dir ./

# 基线指标生成（非多指标）

chmod +x ./Batch_Baseline.sh

./Batch_Baseline.sh

# 模型指标生成（非多指标）

chmod +x ./batch_normal_A2C_LSTM_CNN_RNN_ARIMA.sh

./batch_normal_A2C_LSTM_CNN_RNN_ARIMA.sh



# 模型指标生成（多指标）

chmod +x ./batch_QTMRT_A2C_LSTM_CNN_RNN_ARIMA.sh

./batch_QTMRT_A2C_LSTM_CNN_RNN_ARIMA.sh


# citation

@article{Chenjh2025QTMRL,
  title={QTMRL: An Agent for Quantitative Trading Decision-Making Based on Multi-Indicator Guided Reinforcement Learning},
  author={Xiangdong Liu, Jiahao Chen},
  journal={arXiv preprint arXiv:2508.20467},
  year={2025}
}
