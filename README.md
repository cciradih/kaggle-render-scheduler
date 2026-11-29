# kaggle-render-scheduler

Render 免费实例上的 **调度器**：它不转发推理流量，只负责让 Kaggle 上的 llama-server 保持 7×24 在线。

```
客户端 ──https──> Cloudflare named tunnel (k.cciradih.eu.org) ──> Kaggle 内核 gateway:8080 ──> llama-server:18080
                                  ▲
Render (本仓库) 每 5 分钟被 UptimeRobot 唤醒 ──> Kaggle API：查状态/配额、推新内核、到点换班
```

## 它做什么

- `GET /healthz`：被 UptimeRobot 每 5 分钟调用，保活 Render 并触发一次调度检查（异步，立即返回 `ok`）。
- `GET /status`：当前活动内核、开始时间、最近健康检查结果、最近动作。
- 每 5 分钟检查一次 `TUNNEL_HOST/health`：
  - 健康：无事发生；活动会话满 10 小时 → 在**另一个账号**推新内核（双 connector 重叠，CF 自动分流）。
  - 连续 3 次失败且已持续 15 分钟 → 换账号重推。
- 启动后先用 `kaggle kernels status` 收养已在跑的内核，避免重启后重复推。
- 每账号最多 2 个 batch GPU 会话（RUNNING/QUEUED 都占槽），所以调度器对每个账号只推一个固定 slug，且**推之前先取消/等待旧会话**（Kaggle 无 API 取消时，用 UI 取消最稳）。

## 部署（Render Blueprint，免费）

1. 打开 <https://render.com/deploy?repo=https://github.com/cciradih/kaggle-render-scheduler>（或用 Render 控制台 New → Blueprint 选本仓库）。
2. 按提示填 4 个环境变量：
   - `API_KEY`：网关的 Bearer key（`sk-kg-...`）
   - `TUNNEL_TOKEN`：Cloudflare named tunnel 的 token（240 字符 JWT）
   - `ACCOUNTS`：12 个 Kaggle 账号的 JSON 数组，格式见下
   - `NTFY_TOPIC`：可选，换班/故障通知（ntfy.sh 主题）
3. 其余（`TUNNEL_HOST`、`DATASET`）已写在 `render.yaml`。
4. 部署完成后 Render 顶部会显示服务 URL（形如 `https://kaggle-scheduler-xxxx.onrender.com`）——这就是 UptimeRobot 要监控的“服务名称”。

`ACCOUNTS` 示例（顺序即换班优先级，剩余配额低于 3h 的会被跳过）：

```json
[
  {"user":"ax1rbuzu","key":"<32位key>","slug":"qwen-online"},
  {"user":"xzmavg4n","key":"<32位key>","slug":"qwen-online"},
  {"user":"wrt5mkpu","key":"<32位key>","slug":"qwen3-serve-v3"}
]
```

## UptimeRobot

1. 注册后 Add New Monitor → HTTP(s)。
2. URL 填 `https://<Render 给你的域名>/healthz`；名称随便写（例如 `kaggle-scheduler`），它不是 Render 服务名，只是监控显示名。
3. Monitoring Interval = 5 minutes，Timeout = 30s，Alert Contacts 选邮箱。

## 改代码

- `render/app.py`：调度器（Flask）。
- `serve/main.py`：Kaggle 内核里跑的服务模板（调度器会替换 `API_KEY`/`TUNNEL_TOKEN` 后推送）。
- `render.yaml`：Render Blueprint。

## 注意

- Render 免费实例 15 分钟无入站流量会休眠，靠 UptimeRobot 5 分钟一次 `/healthz` 保活；实例仍可能被平台重启（本服务无状态，重启后自动收养内核）。
- Kaggle 单次运行 12 小时硬上限；每周 GPU 配额浮动。请遵守 Kaggle Terms/AUP（个人、非商业）。
- 仓库里不要放 `ACCOUNTS`、`API_KEY`、`TUNNEL_TOKEN`。
