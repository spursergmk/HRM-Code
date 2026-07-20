# S001：通过本地 VS Code Remote SSH 与 Codex 安全管理远程训练

## 灵感来源

当前训练主要依赖 AutoDL JupyterLab 内置终端，命令需要人工复制粘贴，代码理解、文件编辑、日志检查和错误恢复被切割在不同界面中。未来可以探索让本地 VS Code 通过 Remote SSH 打开远程实例，使 Codex 在明确权限和工作区边界内协助配置、启动、检查和恢复训练。

## 希望改善的问题

- 在本地熟悉的编辑器中阅读和修改远程代码；
- 减少终端命令的机械复制粘贴和路径错误；
- 让代码、配置、日志和 Git diff 位于同一工作流；
- 让 Codex 基于真实远程文件和日志诊断，而不是依赖转述；
- 保持 SSH 断开后训练继续运行；
- 建立比 JupyterLab 终端更清晰、可复现的实验控制面。

## 未来可能的系统结构

```text
MacBook + VS Code/Codex
        │ SSH key + host verification
        ▼
AutoDL SSH endpoint
        │
        ├── restricted project workspace
        ├── Git checkout and configuration
        ├── tmux/systemd-run training process
        ├── read-only monitoring commands
        └── checkpoints/results on data disk → Aliyun Drive
```

## 必须优先研究的安全边界

1. **主机真实性**：保存并核对 SSH host key，不能为了方便长期关闭 host-key checking。
2. **凭据隔离**：使用专用 SSH key；Hugging Face、W&B、GitHub 和云盘 token 不写入仓库、prompt 或日志。
3. **最小权限**：限制 Codex 的默认工作目录和可写范围；删除数据、停止训练、覆盖 checkpoint、推送 GitHub 等动作需要明确授权。
4. **命令可审计**：保留启动命令、Git commit、配置、PID/session、日志路径和操作记录。
5. **数据边界**：私有或许可证未知的数据不得被同步回 Mac、公开 GitHub 或第三方服务。
6. **端口暴露**：不直接向公网暴露 Jupyter、W&B、TensorBoard 或调试端口；需要时使用 SSH tunnel。

## 必须优先研究的稳定性边界

- AutoDL 的 SSH host/port 可能随实例变化，如何维护 `~/.ssh/config`；
- VS Code Server 安装、更新和远端磁盘占用；
- 网络中断后 Remote SSH 与 Codex 会话如何恢复；
- 训练进程如何与 VS Code/SSH 生命周期解耦；
- tmux、`nohup`、`systemd-run` 或调度器中哪种最适合临时 GPU 实例；
- 如何让监控默认只读，而训练控制操作显式确认；
- 如何检测进程假活、GPU 空转、磁盘临界、checkpoint 写入失败；
- 如何从最近的完整 checkpoint 安全恢复，而不是重复或覆盖实验。

## 未来调研问题

1. Codex Desktop 是否适合直接把 Remote SSH 工作区作为受控 workspace，权限模型如何表现？
2. VS Code Remote SSH 与本地 Codex/CLI 组合时，命令究竟在本地还是远端执行，如何直观确认？
3. 是否应在远端创建非 root 训练用户，并只为必要目录授予权限？
4. 是否需要一个只读 monitor 脚本和一个需要确认的 control 脚本？
5. AutoDL 关机、释放实例或网络重连时，哪些状态能够持久保存？
6. 如何将 Git、配置、数据 manifest、W&B 离线日志和 checkpoint 统一为一个可恢复实验记录？

## 可能的最小验证

未来若批准探索，可先做一个不启动昂贵训练的 30 分钟验证：

1. 使用一次性 AutoDL CPU/GPU 实例和专用 SSH key；
2. 配置 VS Code Remote SSH，核对 host key；
3. 只打开一个测试工作区；
4. 让 Codex 执行只读的 `pwd`、`git status`、`nvidia-smi`、`df` 和日志读取；
5. 在 tmux 中运行一个短 smoke 任务；
6. 主动断开 VS Code/SSH，再连接并验证任务和日志仍存在；
7. 检查本地、远端和 Git 历史中是否泄露凭据或私有数据。

## 当前状态

仅记录思维种子。当前 HRM-Code 训练继续使用已经验证的 JupyterLab/SSH 终端、tmux 和日志流程；本种子不改变正在运行的实验。

