# AARS-Platform 端口收敛、Tailscale 访问与 systemd 部署模板（P0.3）

> **安全原则**：所有无鉴权本地服务（FastAPI `8000`/`8765`、Streamlit `8514`/`8766`）默认仅绑定 **`127.0.0.1`**，零公网暴露。严禁直接将无鉴权服务绑定到 `0.0.0.0`。

## 1. 默认本地绑定端口清单
| 服务 | 默认监听地址 | 环境变量覆盖 | 模式 |
|---|---|---|---|
| PWB FastAPI 后端 | `127.0.0.1:8000` | `PWB_HOST` / `PWB_PORT` | `HYBRID` / Read-Only |
| Weather Dashboard | `127.0.0.1:8514` | `STREAMLIT_SERVER_ADDRESS` | 只读看板 |
| AARS Market Cloud API | `127.0.0.1:8765` | `AARS_HOST` / `AARS_PORT` | `PAPER_ONLY` / `READ_ONLY` |
| Weather Research Trial | `127.0.0.1:8766` | `STREAMLIT_SERVER_ADDRESS` | 只读研究 |

## 2. 通过 Tailscale 安全远程访问（零公网开放端口）
在宿主服务器安装并加入你的私有 Tailnet 后，仅向 Tailnet 内可信设备暴露 HTTPS 反向代理（不开放公网入站端口）：
```bash
# 示例（需人工在目标主机审核后执行）：
tailscale serve --bg --https=8514 http://127.0.0.1:8514
tailscale serve --bg --https=8765 http://127.0.0.1:8765
```
或使用 SSH 端口转发：
```bash
ssh -N -L 8514:127.0.0.1:8514 -L 8765:127.0.0.1:8765 <user>@<tailscale-host>
```

## 3. systemd 服务与定时器安装（需人工确认目标路径）
将本目录下的 `.service` 与 `.timer` 文件中的 `/opt/AARS-Platform` 替换为实际部署路径后：
```bash
sudo cp deploy/tailscale-systemd/*.service deploy/tailscale-systemd/*.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now aars-pwb-api.service aars-weather-dashboard.service aars-market-cloud-api.service aars-ops-sync.timer
```
> 注：若涉及修改线上云端防火墙/SSH 规则，必须先经人工审批确认后再执行。
