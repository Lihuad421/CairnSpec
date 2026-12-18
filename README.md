# CairnSpec

**A speculative decoding engine with a transactional KV cache and delayed feedback on pruned branches.**

PyTorch · C++17 · CPU · SmolLM2 / Qwen3 · [Design & proofs](DESIGN.md) · [Experiments](EXPERIMENTS.md)

一棵候选树只验证了前两层，下一轮模型恰好补全了第三层。先前被裁掉的预测究竟对不对？CairnSpec 会保留当时的候选，等真实输出到达再结算。推理引擎用这些反馈估计分支命中率，结合本机实测的前向成本选择下一棵树。

![逐提示配对的解码速度比，误差线表示 95% 区间](evidence/throughput.svg)

## 先复核，再下载模型

Python 3.11 或 3.12，推荐独立虚拟环境。下面的命令在仓库根目录执行。安装后，这四个子命令都可以离线运行。

```bash
python -m pip install ".[test,server]"
cairnspec demo
cairnspec inspect evidence/smol/ferry.json --html trace.html
cairnspec audit evidence/smol
cairnspec audit evidence/qwen
```

打开 `trace.html`，点击“下一处分叉”，再勾选“展开未验证分支”。这是一次真实的 SmolLM2 运行，产生 80 个 token、10 轮验证。绿色路径写入缓存。新输出的最后一个 token 留到下一轮才进入缓存。`demo` 则使用随机初始化的小模型独立检查顺序解码和树解码的一致性。

## 哪些地方值得读

| 想排查的问题 | 实现 |
| --- | --- |
| 同层的兄弟节点能否看到对方？ | [树掩码与位置](cairnspec/layout.py) · [手写的 Llama / Qwen3 前向](cairnspec/model.py) |
| 取消或回退时会不会污染已发布的 KV？ | [事务与路径压紧](cairnspec/cache.py) · [验证与提交顺序](cairnspec/engine.py) |
| 裁剪后怎样获得监督？ | [后缀索引与延迟标签](cairnspec/draft.py) · [固定决策时刻的对照](cairnspec/feedback.py) |
| 7 行比 6 行便宜时该如何选？ | [逐宽度扫描](cairnspec/budget.py) · [穷举对拍](tests/test_budget.py) |
| 能否避免复制分组查询的 KV 头？ | [分块在线 Softmax](native/branch_attention.cpp) · [形状与步幅检查](cairnspec/native.py) |
| 一个慢客户端能否拖住其他人？ | [有容量限制的轮转调度](cairnspec/broker.py) · [SSE 接口](cairnspec/api.py) |

## 跑一次真实生成

默认数据目录是 `.cairnspec`。只有 `fetch` 会访问已列入[清单](cairnspec/assets.json)的上游地址。权重按固定版本和 SHA-256 校验。请先确认上游条款和可用磁盘空间。

```bash
cairnspec fetch smol
cairnspec --model smol profile --out cpu.json
cairnspec --model smol generate "Copy exactly: one lime, two pears, one lime, two pears." --profile cpu.json --html trace.html
cairnspec --model smol serve --profile cpu.json --kv-mib 512 --port 8013
```

```bash
curl -N http://127.0.0.1:8013/v1/stream -H "Content-Type: application/json" -d '{"prompt":"Describe a tidal pool in one sentence.","max_tokens":48}'
```

`block` 事件中的 `ids` 是增量，`snapshot` 是整个已解码前缀，用它替换屏幕内容可避免字节级 BPE 切分导致乱码。每条请求有自己的后缀索引、采样序列和估计表。服务只监听回环地址，没有身份认证，适用于本机实验。导出的 HTML 或 JSON 可能包含输入片段和生成内容。

## 读结果时要区分的两件事

在本机的 48 个模型与提示配对上，五种策略、各三次运行的输出哈希均与各自的逐词基线一致。相对逐词前向，自适应策略在 SmolLM2 上的解码速度比为 **1.68×**，在 Qwen3 上为 **2.27×**。同一实验中，简单的查找策略分别为 **1.79×**、**2.33×**。更多 token 通过验证，不一定抵消更大的矩阵乘法和树管理成本。

这些速度比排除了预填充。编辑任务有大量可直接复用的文本，数学题的增益小得多。输出相同只说明保留了目标模型的行为，不能说明它算对了题。详见[逐任务结果、首词延迟、反例与复现命令](EXPERIMENTS.md)。

## 测试与原生内核

```bash
python -m pytest -q
python tools/build_kernel.py build/attention.so --portable
CAIRNSPEC_KERNEL="$PWD/build/attention.so" python -m pytest tests/test_native.py -q
cairnspec --kernel build/attention.so demo
```

Linux 示例使用 g++。Windows 可用 MinGW-w64 输出 `.dll`，在 PowerShell 设置 `$env:CAIRNSPEC_KERNEL`。未配置动态库时，内核测试会标为跳过，其他测试不依赖外部权重。仅加载自己编译或信任的本地库。

## 来源与范围

本项目从空目录独立实现，使用 AI 编程工具辅助开发。项目贡献包括裁剪后延迟监督的具体机制、验证路径事务、成本选择器、CPU 内核和配对评测。树形验证、后缀检索和分组查询注意力均有已有研究，相关关系和假设见[设计说明](DESIGN.md#prior-work)。没有移植第三方推理框架的源文件。

[MIT](LICENSE) 覆盖本仓库自编代码。上游模型、分词器和数据按各自条款获取，不随代码分发。
