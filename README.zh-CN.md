<div align="center" markdown="1">

# AI 智能 Discord 机器人

[![PyPI version](https://img.shields.io/pypi/v/swebenchv2.svg)](https://pypi.org/project/swebenchv2/) [![python](https://img.shields.io/badge/-Python_%7C_3.12%7C_3.13%7C_3.14-blue?logo=python&logoColor=white)](https://www.python.org/downloads/source/) [![uv](https://img.shields.io/badge/-uv_dependency_management-2C5F2D?logo=python&logoColor=white)](https://docs.astral.sh/uv/) [![nextcord](https://img.shields.io/badge/-Nextcord-5865F2?logo=discord&logoColor=white)](https://github.com/nextcord/nextcord) [![openai](https://img.shields.io/badge/-OpenAI-412991?logo=openai&logoColor=white)](https://openai.com) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty) [![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/latest/contributing/#badges) [![tests](https://github.com/Mai0313/discordbot/actions/workflows/test.yml/badge.svg)](https://github.com/Mai0313/discordbot/actions/workflows/test.yml) [![code-quality](https://github.com/Mai0313/discordbot/actions/workflows/code-quality-check.yml/badge.svg)](https://github.com/Mai0313/discordbot/actions/workflows/code-quality-check.yml) [![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](https://github.com/Mai0313/discordbot/tree/main?tab=License-1-ov-file) [![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/Mai0313/discordbot/pulls) [![contributors](https://img.shields.io/github/contributors/Mai0313/discordbot.svg)](https://github.com/Mai0313/discordbot/graphs/contributors)

[**English**](./README.md) | [**繁體中文**](./README.zh-TW.md) | **简体中文**

</div>

一个自托管 Discord 机器人，提供 AI 聊天、图片与视频生成、Threads、Facebook、Instagram、Twitter、抖音、小红书与 TikTok 链接展开、视频下载、虚拟欢乐豆与赌场小游戏。

## 功能展示

标记机器人并问它会做什么。这里没有 help 指令，它会用你提问的语言回答。

![请机器人自我介绍](assets/showcase-ai-chat.png)

叫它画一张图，它会直接生成，并以自己的语气回复。

![请机器人生成图片](assets/showcase-image-generation.png)

再叫它把同一张图动起来，它会返回一小段视频。

![请机器人把生成的图片变成视频](assets/showcase-video-generation.png)

## 一条回复是怎么跑的

```mermaid
flowchart TD
    U(["标记机器人 · DM · 排程"]) --> UP & RT & CX

    UP["上传附件"]
    RT["路由 + 思考强度 + 记忆挑选"]
    CX["频道历史 · 语气"]

    RT --> R{"分派路线"}

    R -->|QA| LF["抓用户在问的链接帖子"]
    LF --> Y{"在问贴上的 YouTube 视频？"}
    Y -->|是| YT["Interactions 流式：<br/>Gemini 自己看视频"]
    Y -->|否| QS["Responses 流式"]
    YT & QS --> Q2["内嵌标记：<br/>语音 · 图片 · 音乐<br/>视频 · 研究 · 记忆 · 排程"]

    R -->|IMAGE| I1["扩写提示词，<br/>生成或编辑图片"]
    I1 --> I2["先发出，<br/>再以自己的语气回复"]
    R -->|VIDEO| V1["扩写提示词，<br/>编辑视频时跳过"]
    V1 --> V2["生成或编辑视频"]
    V2 --> V3["先发出，看过再回复"]

    Q2 & I2 & V3 --> OUT(["回复上屏<br/>👍 · 👎 · 🔄"])
    Q2 -.->|"记忆标记"| MM["后台：整理记忆"]
    Q2 -.->|"研究标记"| DR["深度研究讨论串"]
    Q2 -.->|"排程标记"| SC["后台：排程器循环"]
    SC -.->|"到期 (QA)"| U
    OUT -.->|"🔄 重新生成 (QA)"| U

    classDef proxy fill:#12607a,stroke:#12607a,color:#ffffff
    classDef direct fill:#a8481b,stroke:#a8481b,color:#ffffff
    class RT,QS,I1,I2,V1,V3,MM proxy
    class UP,LF,YT,V2,DR direct
```

蓝色的步骤走 OpenAI-compatible proxy，橙色的直接调用供应商（Google 或 Anthropic）。附件上传和频道历史与路由同时开跑，等到写回复时才等它们。完成的回复会附带反馈按钮（`👍`/`👎`），服务器与 DM 的 QA 回复还会附带 `🔄` 供原提问者就地重新生成（新回复送达后才删除旧回复；在 `[global.models.slow].candidates` 配置多个候选模型时会在其间按权重抽样，填写 `display_name` 可遮蔽页尾与提示词中的模型名）。

## 功能

- **AI 聊天**：在服务器标记机器人或发送 DM。它可以回答问题、总结近期聊天、检查支持的附件、观看贴上的 YouTube 视频、开口念出一段话、创作并录制短歌、生成或编辑图片、用提示或附加图片生成短视频、编辑引用的视频、以接续回复消息延续长回复，并搜索网络。它还会在后台慢慢积累对你个人偏好与服务器社群的长期记忆（按来源做隐私隔离：在某个服务器说的私事不会出现在别的服务器，只有语气偏好与明显无害的一般事实会跨服务器沿用）。你也可以直接叫它记住某件事，或告诉它记错了，回复下方会有一行小字说明它记下了什么。
- **Threads 解析**：贴上 Threads.net 或 Threads.com 链接，机器人会展开贴文、媒体与回复串，引用别人或自己先前的贴文时也会一起带出被引用的那篇；改成 tag 机器人并附上链接，或在链接底下最多 2 层的回复链中 tag 机器人（含直接回复展开卡片），它会改为连底下的留言一起读过再回答。
- **Facebook 解析**：贴上公开的 Facebook 帖子链接，机器人会把帖子、图片与视频（体积过大或无法下载时回退为链接）以及互动数字展开到频道；链接若带 `comment_id`，底下会再显示那一则评论。改成 tag 机器人并附上链接，或在链接底下最多 2 层的回复链中 tag 它（含直接回复展开卡片），它会读帖子（包含观看视频）加上页面预先加载的那几则评论再回答。只读得到公开帖子。
- **Instagram 解析**：贴上公开的 Instagram 帖子链接，机器人会把帖子文字、轮播图片与视频（包含 Reel）以及互动数字展开到频道；链接若指向某一则评论，底下会再显示那一则。改成 tag 机器人并附上链接，或在链接底下最多 2 层的回复链中 tag 它（含直接回复展开卡片），它会读帖子（包含观看视频与 Reel）加上底下的评论再回答。只读得到公开账号。
- **Twitter 解析**：贴上 x.com 链接，机器人会把帖子、图片与视频、它上面的整串帖子和它引用的那一条一起展开到频道（视频无法附加时回退为缩略图与链接）。改成 tag 机器人并附上链接，或在链接底下最多 2 层的回复链中 tag 它（含直接回复展开卡片），它会连同视频与底下最热门的回复一起读过再回答。长帖子和它引用的长帖子都会读到全文。
- **抖音解析**：贴上抖音链接，机器人会直接把视频（或图文贴文的图片）传到频道；改成 tag 机器人并附上链接，或在链接底下最多 2 层的回复链中 tag 它（含直接回复展开卡片），它会改为看过视频再回答。
- **小红书解析**：贴上公开的小红书、RedNote 或 `xhslink.com` 笔记链接，机器人会把笔记正文、图片或视频与互动数字展开到频道；改成 tag 机器人并附上链接，或在链接底下最多 2 层的回复链中 tag 它（含直接回复展开卡片），它会读笔记、图片或视频以及页面预加载的评论再回答。
- **TikTok 解析**：贴上公开的 TikTok 视频链接（含 `vt.tiktok.com`、`vm.tiktok.com` 与 `/t/` 短网址），机器人会直接把视频与正文传到频道（图文、直播或列表会静默跳过）；改成 tag 机器人并附上链接，或在链接底下最多 2 层的回复链中 tag 它（含直接回复展开卡片），它会改为看过视频再回答。
- **不展开链接**：把链接包在剧透标记（`||链接||`）或尖括号（`<链接>`）里，上面这些解析都不会展开它。
- **Bilibili 问答**：tag 机器人并附上 B 站视频链接（或在链接底下最多 2 层的回复链中 tag 它），它会看过视频再回答。单独贴链接不会自动展开；`/download_video` 仍可下载文件。
- **视频下载**：`/download_video` 可从 YouTube、TikTok、Instagram、X、Facebook、Bilibili，以及其他 yt-dlp 支持的网站下载视频。抖音也支持，无水印且包含图文贴文。文件太大无法上传时会改以链接提供。
- **虚拟欢乐豆与金融系统**：用户可从消息获得虚拟欢乐豆，可转账、购买 VIP、使用长期个人信贷或央行借款，并查看排行榜。
- **赌场游戏**：多人 `/games blackjack` 与 `/games dragon_gate` 牌桌。Blackjack 由赌场系统发牌 (H17)，bot 本身只要钱包大于零就会以玩家身份入桌，`/casino` 与 `/pocat` 分别显示赌场账本与 bot 玩家钱包。
- **本地化指令**：斜线指令支持英文、繁体中文、日文，AI 回复也会跟随用户语言。

## 指令

| 指令                                        | 功能                                                                                                                                                               |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `@bot <message>`                            | 和 AI 聊天。需要机器人检查文件或图片时，可附上支持的附件。                                                                                                         |
| `/deep_research <topic>`                    | 在自己开的讨论串里产出一份附引用的长篇研究报告；只能在机器人所在服务器的普通文字频道使用。                                                                         |
| _Threads URL_                               | 自动展开 Threads 贴文与媒体；被 tag 时改为连留言一起读过再回答。                                                                                                   |
| _Facebook URL_                              | 自动展开公开帖子、图片与视频；被 tag 时改为读过帖子再回答。带 `comment_id` 的链接会多显示那则评论。                                                                |
| _Instagram URL_                             | 自动展开公开帖子、轮播图片与视频（含 Reel）；被 tag 时改为读过帖子再回答。指向评论的链接会多显示那则评论。                                                         |
| _Twitter URL_                               | 自动展开帖子、图片、视频与上面的整串；被 tag 时改为连同热门回复读过再回答。                                                                                        |
| _抖音 URL_                                  | 自动传回视频或图片；被 tag（或在回复链中 tag）时改为看过视频再回答。                                                                                               |
| _小红书 / RedNote URL_                      | 自动展开公开笔记的文字、图片或视频；被 tag（或在回复链中 tag）时改为读笔记、媒体与预加载评论后回答。                                                               |
| _TikTok URL_                                | 自动传回公开的 TikTok 视频与正文；被 tag（或在回复链中 tag）时改为看过视频再回答。                                                                                 |
| _Bilibili URL + tag_                        | 看过链接的视频（含回复链中的链接）后回答（单独贴链接不会自动展开）。                                                                                               |
| `/download_video <url> [quality]`           | 下载视频并传回 Discord。抖音的图文贴文会传回图片。                                                                                                                 |
| `/balance [member]`                         | 私密显示成员的虚拟欢乐豆余额、债务、净资产与 VIP 状态。                                                                                                            |
| `/vip`                                      | 购买永久 VIP 特权；重复购买只会扣款一次，并显示已有的 VIP 状态。                                                                                                   |
| `/leaderboard`                              | 显示全域余额排行榜。                                                                                                                                               |
| `/loss_leaderboard`                         | 显示今日赌场输钱累计排行榜。                                                                                                                                       |
| `/credit status\|borrow\|call\|repay`       | 处理个人信贷申请、180 秒批准/拒绝/取消按钮、还款、催收与状态。                                                                                                     |
| `/central_bank status\|borrow\|call\|repay` | 处理央行借款申请、180 秒批准/拒绝/取消按钮、还款、催收与可放贷额度。                                                                                               |
| `/give <member> <amount>`                   | 转账虚拟欢乐豆给其他成员或 bot。                                                                                                                                   |
| `/admin refund_tax\|collect_tax`            | 手动调整成员或 bot 余额；限定 `economy admin` 账号权限，不是 Discord 身份组。                                                                                      |
| `/games blackjack <bet>`                    | 开一个多人 Blackjack 牌桌；`bet` 可输入含逗号的数字，`0` 代表全下。                                                                                                |
| `/games dragon_gate`                        | 开一个由共享奖池支撑的多人射龙门桌。                                                                                                                               |
| `/games blackjack_history [member] [count]` | 显示某位玩家最近的 Blackjack 牌局：手牌、下注与结果（默认 10 局，最多 50 局）。                                                                                    |
| `/casino`                                   | 显示赌场系统的累积损益。                                                                                                                                           |
| `/pocat`                                    | 显示 bot 玩家自己的钱包：余额与累计流水。                                                                                                                          |
| `/memory show\|regenerate\|clear`           | 私密查看 bot 在这里用得到的、对你记住的内容，或重建、清除全部内容（regenerate 在后台执行，clear 会先要求确认）。                                                   |
| `/memory server show`                       | 私密查看机器人对这个服务器社群的记忆；只能在机器人所在的服务器使用。                                                                                               |
| `/memory server catchup`                    | 把这个频道上次整理后的聊天整理进服务器社群记忆，结果公开贴出；每个服务器 10 分钟一次。                                                                             |
| `/settings`                                 | 私密打开本服务器的社交链接自动展开开关面板（Twitter、Threads、Facebook、Instagram、Douyin、小红书、TikTok）；仅限服务器管理员。                                    |
| `/usage`                                    | 公开显示你当前的 AI 额度使用进度、本轮 token 消耗与重置时间。                                                                                                      |
| `/recap`                                    | 查看或生成你的个人年度回顾（服务器内始终私密）或当前服务器的群组年度大回顾（仅限机器人所在服务器，公开发送到频道；5 张视觉卡片与一图分享卡；每年 12 月开放生成）。 |
| `/ping`                                     | 检查机器人响应延迟。                                                                                                                                               |

## 快速开始

启动机器人仅需设置 `DISCORD_BOT_TOKEN`；若要启用 AI 对话与媒体生成，请在 `.env` 中一并填写 `OPENAI_BASE_URL`、`OPENAI_API_KEY` 与 `GEMINI_API_KEY`（详见 `.env.example`）。非机密的默认配置位于 `src/discordbot/config.toml`，部署时可通过 `./data/config.toml` 覆盖（修改后只需重启，无需重新构建）。

使用 [uv](https://docs.astral.sh/uv/) 在本地运行：

```bash
uv sync --all-groups
cp .env.example .env
# 编辑 .env 填入 DISCORD_BOT_TOKEN（以及可选的 AI 密钥）
uv run discordbot
```

或使用 Docker Compose 运行：

```bash
cp .env.example .env
mkdir -p data
docker compose up -d
```

## Cog 架构

入口点（`src/discordbot/cli.py`）与具体功能解耦，会自动加载 `src/discordbot/cogs/` 下每个包含 `__init__.py` 与 `cog.py` 的目录。可选 cog 各自在 `setup()` 中升级自己的 SQLite 数据库，可以干净地增删；在线状态与状态/回应表情在 `src/discordbot/config.toml` 中默认使用中性通用值（可通过 `./data/config.toml` 覆盖），全新部署无需配置自定义 Discord Application Emoji。

- `gen_reply`：AI 聊天（`@mention`、DM）、媒体生成、内嵌标记、反馈与 `🔄` 重新生成
- `memory`：`/memory` 指令与独立的长期记忆重启恢复生命周期
- `research`：`/deep_research` 深度研究讨论串
- `settings`：`/settings` 服务器级功能覆盖设置（`data/database/settings.db`）
- `parse_threads`、`parse_facebook`、`parse_instagram`、`parse_twitter`、`parse_douyin`、`parse_xiaohongshu`、`parse_tiktok`：社交链接自动展开
- `video`：`/download_video` 视频与抖音图文下载
- `economy`：虚拟欢乐豆、发言奖励、VIP、借贷与排行榜
- `games`：多人 Blackjack 与射龙门赌场牌桌
- `log_msg`：频道与 DM 消息记录（`data/database/messages.db`）
- `media_cleanup`：外部托管媒体目录的定期容量与过期清理
- `usage`：按指令、按回复与按链接展开的使用统计记录（`data/database/reply.db` 的 `feature_usage` 表）
- `template`：`/ping` 延迟检测与简单关键词回应

增删 cog 时的守卫约束与检查清单请见 [CONTRIBUTING.md](./.github/CONTRIBUTING.md) 中的 Adding or Removing a Cog 章节。

## 开发

开发环境设置、代码规范、测试与发布流程请见 [CONTRIBUTING.md](./.github/CONTRIBUTING.md)。

[文档](https://mai0313.github.io/discordbot/) | [报告问题](https://github.com/Mai0313/discordbot/issues) | [讨论](https://github.com/Mai0313/discordbot/discussions)

[![Contributors](https://contrib.rocks/image?repo=Mai0313/discordbot)](https://github.com/Mai0313/discordbot/graphs/contributors)
