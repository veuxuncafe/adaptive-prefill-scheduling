# 助教复现速查

解压后进入包含 README.md 的目录，使用 Python 3.12 执行以下命令。无需显卡、网络或第三方 Python 包。

    python reproduce.py

看到 PASS 和 45 runs | 9000 observations 即表示归档核验通过。结果位于 results/data/。程序读取两份压缩包中的逐请求记录和调度日志，重新计算 A800 指标，再与论文汇总表核对。T4 只有历史汇总和逐轮表，可以核验样本数及达标情况。

- summary.csv 中 main 表示主实验，tail 表示独立收尾实验。D 的两次测量不能混用。
- 15 请求/秒时主实验 D 的短请求 TTFT p95 应为 71.6 ms。长、短请求完成时间的配对差见 main_pairs.csv。
- events.csv 的 long tail 共 10 条，9 条提前。种子 401 的请求 176 最终晚 5.64 ms。before_tail.csv 记录干预前的差异。
- 运行 python -m unittest -v 可以离线检查调度回放流程。安装 requirements-plot.txt 后运行 python plot.py 可生成两张论文图和两张 LaTeX 表。
- 需要实际重新测量时按 [GPU.md](GPU.md) 配置独立 Linux A800 环境。先运行 smoke，再运行 all。每张卡同时只跑一个任务。新测量存入 runs/，不会覆盖论文原始数据。

历史结果可以按记录重新计算。实际 GPU 的延迟、触发次数和吞吐量会随环境变化。这里没有承诺在另一台机器上获得相同毫秒数。
