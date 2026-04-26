# astrbot_plugin_gpt_image2

AstrBot 插件：调用 OpenAI `gpt-image-2` 进行生图和改图。

## 安装

把 `astrbot_plugin_gpt_image2` 放到 AstrBot 的插件目录，然后在 AstrBot 插件管理页启用插件并填写 `api_key`。也可以不填 `api_key`，改用环境变量：

```bash
OPENAI_API_KEY=sk-...
```

依赖：

```bash
pip install -r requirements.txt
```

## 命令

```text
/gptimg 一只赛博风格的猫，电影灯光
/生图 水彩风格的江南小镇

/gptedit 把背景改成雨夜霓虹城市
/改图 --image https://example.com/a.png 给人物换成红色外套
```

改图时可以直接在同一条消息里附带图片。为了避免聊天用户读取机器人本机文件，默认不允许 `--image` 传本地路径，只允许 URL；管理员可在配置里开启 `allow_local_image_paths`。

## 可选参数

```text
--size 1024x1024
--quality auto|low|medium|high
--format png|jpeg|webp
--n 1
--compression 90
--background auto|opaque
--moderation auto|low
```

`gpt-image-2` 不支持透明背景；`--size` 支持 `auto`，或满足 OpenAI 约束的分辨率：单边不超过 3840px，宽高均为 16 的倍数，长短边比例不超过 3:1，总像素在 655360 到 8294400 之间。

示例：

```text
/gptimg --size 1536x1024 --quality high --format webp 一张未来城市的宽幅海报
/gptedit --quality high --image https://example.com/input.png 保持人物姿势，把衣服换成黑色西装
```
