# Linux部署入口

更新：2026年11月8日。远程服务当前将 `runtime/model-mode.txt` 设为 `cell-pretrained`，加载五个外部甲基化预训练与脱落细胞图像预训练的二分类多模态模型，各占20%汇总概率，模型编号为 `sysu-oral-cell-pretrained-mean5-seed42`。

安装依赖、领取模型、准备口令、启动和检查的最小步骤，统一维护在[组员最小部署指南](../../DEPLOYMENT.md)。当前依赖清单是 `requirements-binary-cpu.txt`。

直接启动：

```bash
.venv/bin/python apps/server/binary_linux_service.py
```

该入口监听 `127.0.0.1:8765`。`launch-linux.sh` 会根据 `runtime/model-mode.txt` 选择入口。值为 `cell-pretrained` 时加载外部预训练主力模型，值为 `binary` 时加载 `models/app/binary-mean/manifest.json`。文件缺失时仍会启动旧三分类服务。`models.example.json`、`requirements.txt`和`requirements.lock`是旧三分类入口的配置，不是当前二分类的部署步骤。
