import asyncio
import base64
import json
import mimetypes
import os
import re
import shlex
import tempfile
import time
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star, register


IMAGE_EXTENSIONS = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}

FLAG_ALIASES = {
    "s": "size",
    "q": "quality",
    "f": "output_format",
    "fmt": "output_format",
    "format": "output_format",
    "c": "output_compression",
    "compression": "output_compression",
}


@register(
    "astrbot_plugin_gpt_image2",
    "Codex",
    "Use OpenAI gpt-image-2 to generate and edit images.",
    "1.0.0",
)
class GPTImage2Plugin(Star):
    def __init__(self, context: Context, config: Optional[Dict[str, Any]] = None):
        super().__init__(context)
        self.config = config or {}
        self.api_key = self._get_config("api_key") or os.getenv("OPENAI_API_KEY", "")
        self.base_url = self._normalize_base_url(
            self._get_config("base_url", "https://api.openai.com/v1")
        )
        self.model = self._get_config("model", "gpt-image-2")
        self.default_size = self._get_config("size", "1024x1024")
        self.default_quality = self._get_config("quality", "auto")
        self.default_format = self._get_config("output_format", "png")
        self.default_background = self._get_config("background", "auto")
        self.default_moderation = self._get_config("moderation", "auto")
        self.default_n = self._int_config("n", 1, minimum=1, maximum=4)
        self.default_compression = self._int_config(
            "output_compression", 100, minimum=0, maximum=100
        )
        self.timeout = self._int_config("timeout", 180, minimum=10, maximum=600)
        self.max_input_images = self._int_config(
            "max_input_images", 4, minimum=1, maximum=16
        )
        self.max_download_mb = self._int_config(
            "max_download_mb", 50, minimum=1, maximum=100
        )
        self.allow_external_urls = self._bool_config("allow_external_urls", True)
        self.allow_local_image_paths = self._bool_config("allow_local_image_paths", False)
        self.tmp_dir = Path(tempfile.gettempdir()) / "astrbot_gpt_image2"
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self._cleanup_old_outputs()

    @filter.command("gptimg", alias={"生图", "画图"})
    async def generate_image(self, event: AstrMessageEvent):
        """Generate images with gpt-image-2."""
        if not self.api_key:
            yield event.plain_result("请先在插件配置中填写 api_key，或设置 OPENAI_API_KEY。")
            return

        command_text = self._strip_command(event.message_str, {"gptimg", "生图", "画图"})
        prompt, options, error = self._parse_options(command_text, allow_image_flags=False)
        if error:
            yield event.plain_result(error)
            return
        if not prompt:
            yield event.plain_result(self._usage_text())
            return

        yield event.plain_result("正在生成图片，请稍等...")
        try:
            output_paths = await self._create_images(prompt, options)
        except Exception as exc:
            logger.exception("gpt-image-2 generation failed")
            yield event.plain_result(f"生图失败：{exc}")
            return

        async for result in self._send_images(event, output_paths):
            yield result

    @filter.command("gptedit", alias={"改图", "修图"})
    async def edit_image(self, event: AstrMessageEvent):
        """Edit images with gpt-image-2."""
        if not self.api_key:
            yield event.plain_result("请先在插件配置中填写 api_key，或设置 OPENAI_API_KEY。")
            return

        command_text = self._strip_command(event.message_str, {"gptedit", "改图", "修图"})
        prompt, options, error = self._parse_options(command_text, allow_image_flags=True)
        if error:
            yield event.plain_result(error)
            return
        if not prompt:
            yield event.plain_result(self._usage_text())
            return

        local_images = await self._collect_event_images(event)
        image_sources = options.pop("images", [])
        mask_source = options.pop("mask", None)

        try:
            local_images.extend(await self._resolve_user_image_sources(image_sources))
            mask_path = (
                (await self._resolve_user_image_sources([mask_source]))[0]
                if mask_source
                else None
            )
        except Exception as exc:
            yield event.plain_result(f"读取参考图失败：{exc}")
            return

        local_images = self._dedupe_paths(local_images)[: self.max_input_images]
        if not local_images:
            yield event.plain_result("改图需要在消息里附带图片，或使用 --image <图片URL>。")
            return

        yield event.plain_result("正在改图，请稍等...")
        try:
            output_paths = await self._edit_images(prompt, local_images, mask_path, options)
        except Exception as exc:
            logger.exception("gpt-image-2 edit failed")
            yield event.plain_result(f"改图失败：{exc}")
            return

        async for result in self._send_images(event, output_paths):
            yield result

    @filter.command("gptimg_help", alias={"图像帮助", "生图帮助"})
    async def help(self, event: AstrMessageEvent):
        """Show usage for gpt-image-2 commands."""
        yield event.plain_result(self._usage_text())

    async def _create_images(self, prompt: str, options: Dict[str, Any]) -> List[Path]:
        payload = self._build_payload(prompt, options)
        async with self._client() as client:
            response = await client.post(
                f"{self.base_url}/images/generations",
                headers=self._headers(),
                json=payload,
            )
        return await self._handle_image_response(response, payload["output_format"])

    async def _edit_images(
        self,
        prompt: str,
        image_paths: List[Path],
        mask_path: Optional[Path],
        options: Dict[str, Any],
    ) -> List[Path]:
        payload = self._build_payload(prompt, options)
        files = []
        handles = []
        try:
            for path in image_paths:
                handle = path.open("rb")
                handles.append(handle)
                files.append(
                    (
                        "image[]",
                        (path.name, handle, self._guess_mime_type(path)),
                    )
                )

            if mask_path:
                handle = mask_path.open("rb")
                handles.append(handle)
                files.append(
                    (
                        "mask",
                        (mask_path.name, handle, self._guess_mime_type(mask_path)),
                    )
                )

            async with self._client() as client:
                response = await client.post(
                    f"{self.base_url}/images/edits",
                    headers=self._headers(),
                    data={key: str(value) for key, value in payload.items()},
                    files=files,
                )
        finally:
            for handle in handles:
                handle.close()

        return await self._handle_image_response(response, payload["output_format"])

    def _build_payload(self, prompt: str, options: Dict[str, Any]) -> Dict[str, Any]:
        output_format = options.get("output_format", self.default_format)
        payload: Dict[str, Any] = {
            "model": options.get("model", self.model),
            "prompt": prompt,
            "size": options.get("size", self.default_size),
            "quality": options.get("quality", self.default_quality),
            "output_format": output_format,
            "n": int(options.get("n", self.default_n)),
        }

        background = options.get("background", self.default_background)
        if background:
            payload["background"] = background

        moderation = options.get("moderation", self.default_moderation)
        if moderation:
            payload["moderation"] = moderation

        compression = int(
            options.get("output_compression", self.default_compression)
        )
        if output_format in {"jpeg", "webp"}:
            payload["output_compression"] = compression

        return payload

    async def _handle_image_response(
        self, response: httpx.Response, output_format: str
    ) -> List[Path]:
        if response.status_code >= 400:
            raise RuntimeError(self._format_api_error(response))

        try:
            body = response.json()
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"OpenAI 返回了非 JSON 响应：{response.text[:200]}") from exc

        data = body.get("data") or []
        if not data:
            raise RuntimeError("OpenAI 响应中没有图片数据。")

        output_paths: List[Path] = []
        extension = ".jpg" if output_format == "jpeg" else f".{output_format}"
        for item in data:
            b64_json = item.get("b64_json")
            if b64_json:
                image_bytes = base64.b64decode(b64_json)
            elif item.get("url"):
                image_bytes = await self._download_bytes(item["url"])
            else:
                raise RuntimeError("OpenAI 图片结果缺少 b64_json/url 字段。")

            path = self.tmp_dir / f"gpt_image2_{int(time.time())}_{uuid.uuid4().hex}{extension}"
            path.write_bytes(image_bytes)
            output_paths.append(path)

        return output_paths

    async def _send_images(self, event: AstrMessageEvent, output_paths: List[Path]):
        for path in output_paths:
            yield event.image_result(str(path))

    async def _collect_event_images(self, event: AstrMessageEvent) -> List[Path]:
        message_obj = getattr(event, "message_obj", None)
        chain = getattr(message_obj, "message", []) if message_obj else []
        images: List[Path] = []
        for component in chain:
            images.extend(await self._extract_component_images(component))
        return self._dedupe_paths(images)

    async def _extract_component_images(self, component: Any) -> List[Path]:
        images: List[Path] = []

        component_type = component.__class__.__name__.lower()
        if component_type == "image":
            path = await self._component_to_path(component)
            if path:
                images.append(path)
            return images

        nested_chain = getattr(component, "chain", None) or getattr(component, "message", None)
        if (
            nested_chain
            and isinstance(nested_chain, Iterable)
            and not isinstance(nested_chain, (str, bytes))
        ):
            for nested in nested_chain:
                images.extend(await self._extract_component_images(nested))

        if isinstance(component, dict):
            if str(component.get("type", "")).lower() == "image":
                path = await self._dict_image_to_path(component)
                if path:
                    images.append(path)
            for value in component.values():
                if isinstance(value, list):
                    for nested in value:
                        images.extend(await self._extract_component_images(nested))

        return images

    async def _component_to_path(self, component: Any) -> Optional[Path]:
        converter = getattr(component, "convert_to_file_path", None)
        if callable(converter):
            path = converter()
            if asyncio.iscoroutine(path):
                path = await path
            if path:
                return Path(path)

        for attr in ("file", "path", "file_path", "local_path"):
            value = getattr(component, attr, None)
            if value and Path(str(value)).exists():
                return Path(str(value))

        url = getattr(component, "url", None)
        if url:
            return await self._download_image(url)

        return None

    async def _dict_image_to_path(self, component: Dict[str, Any]) -> Optional[Path]:
        for key in ("file", "path", "file_path", "local_path"):
            value = component.get(key)
            if value and Path(str(value)).exists():
                return Path(str(value))

        url = component.get("url")
        if url:
            return await self._download_image(url)
        return None

    async def _resolve_user_image_sources(self, sources: List[str]) -> List[Path]:
        paths: List[Path] = []
        for source in sources:
            if not source:
                continue
            parsed = urlparse(source)
            if parsed.scheme in {"http", "https"}:
                if not self.allow_external_urls:
                    raise RuntimeError("配置已禁用外部图片 URL。")
                paths.append(await self._download_image(source))
                continue
            if parsed.scheme == "file":
                source = parsed.path
            if not self.allow_local_image_paths:
                raise RuntimeError("配置默认禁用本地图片路径；请改用消息图片或 --image URL。")
            path = Path(source)
            if not path.exists():
                raise RuntimeError(f"找不到图片文件：{source}")
            paths.append(path)
        return paths

    async def _download_image(self, url: str) -> Path:
        image_bytes, content_type = await self._download_bytes(url, want_content_type=True)
        extension = self._extension_from_content_type(content_type) or Path(urlparse(url).path).suffix
        if extension.lower() not in IMAGE_EXTENSIONS:
            extension = ".png"
        path = self.tmp_dir / f"input_{int(time.time())}_{uuid.uuid4().hex}{extension}"
        path.write_bytes(image_bytes)
        return path

    async def _download_bytes(
        self, url: str, want_content_type: bool = False
    ) -> Any:
        async with self._client() as client:
            response = await client.get(url, follow_redirects=True)
            if response.status_code >= 400:
                raise RuntimeError(f"下载图片失败：HTTP {response.status_code}")
            max_bytes = self.max_download_mb * 1024 * 1024
            content_length = int(response.headers.get("content-length") or 0)
            if content_length > max_bytes or len(response.content) > max_bytes:
                raise RuntimeError(f"图片超过 {self.max_download_mb}MB 限制。")
            if want_content_type:
                return response.content, response.headers.get("content-type", "")
            return response.content

    def _parse_options(
        self, text: str, allow_image_flags: bool
    ) -> Tuple[str, Dict[str, Any], Optional[str]]:
        try:
            tokens = shlex.split(text)
        except ValueError as exc:
            return "", {}, f"参数解析失败：{exc}"

        prompt_parts: List[str] = []
        options: Dict[str, Any] = {}
        images: List[str] = []
        index = 0
        while index < len(tokens):
            token = tokens[index]
            if not token.startswith("-") or token == "-":
                prompt_parts.append(token)
                index += 1
                continue

            key, value = self._split_flag(token)
            key = FLAG_ALIASES.get(key, key).replace("-", "_")

            if key not in {
                "size",
                "quality",
                "output_format",
                "background",
                "moderation",
                "output_compression",
                "n",
                "model",
                "image",
                "mask",
            }:
                prompt_parts.append(token)
                index += 1
                continue

            if key in {"image", "mask"} and not allow_image_flags:
                return "", {}, f"--{key} 只能用于改图命令。"

            if value is None:
                index += 1
                if index >= len(tokens):
                    return "", {}, f"参数 --{key} 缺少值。"
                value = tokens[index]

            if key == "image":
                images.append(value)
            elif key == "mask":
                options["mask"] = value
            else:
                options[key] = value
            index += 1

        if images:
            options["images"] = images

        error = self._validate_options(options)
        if error:
            return "", {}, error
        return " ".join(prompt_parts).strip(), options, None

    def _validate_options(self, options: Dict[str, Any]) -> Optional[str]:
        if "n" in options:
            try:
                value = int(options["n"])
            except ValueError:
                return "--n 必须是整数。"
            if value < 1 or value > 4:
                return "--n 必须在 1 到 4 之间。"
            options["n"] = value

        if "output_compression" in options:
            try:
                value = int(options["output_compression"])
            except ValueError:
                return "--compression 必须是 0 到 100 的整数。"
            if value < 0 or value > 100:
                return "--compression 必须在 0 到 100 之间。"
            options["output_compression"] = value

        if "output_format" in options:
            options["output_format"] = str(options["output_format"]).lower()
            if options["output_format"] not in {"png", "jpeg", "webp"}:
                return "--format 仅支持 png、jpeg、webp。"

        if "background" in options:
            options["background"] = str(options["background"]).lower()
            if options["background"] not in {"auto", "opaque"}:
                return "gpt-image-2 的 --background 仅支持 auto、opaque。"

        if "quality" in options:
            options["quality"] = str(options["quality"]).lower()
            if options["quality"] not in {"auto", "low", "medium", "high"}:
                return "--quality 仅支持 auto、low、medium、high。"

        if "moderation" in options:
            options["moderation"] = str(options["moderation"]).lower()
            if options["moderation"] not in {"auto", "low"}:
                return "--moderation 仅支持 auto、low。"

        if "size" in options:
            size = str(options["size"]).lower()
            if size != "auto" and not re.fullmatch(r"\d{3,4}x\d{3,4}", size):
                return "--size 格式应为 auto 或类似 1024x1024。"
            if size != "auto":
                width, height = [int(part) for part in size.split("x", 1)]
                pixels = width * height
                if width > 3840 or height > 3840:
                    return "--size 单边不能超过 3840px。"
                if width % 16 != 0 or height % 16 != 0:
                    return "--size 的宽高都必须是 16 的倍数。"
                if max(width, height) / min(width, height) > 3:
                    return "--size 的长短边比例不能超过 3:1。"
                if pixels < 655360 or pixels > 8294400:
                    return "--size 总像素必须在 655360 到 8294400 之间。"
            options["size"] = size

        return None

    def _split_flag(self, token: str) -> Tuple[str, Optional[str]]:
        token = token.lstrip("-")
        if "=" in token:
            key, value = token.split("=", 1)
            return key, value
        return token, None

    def _strip_command(self, text: str, command_names: set) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        first, separator, rest = text.partition(" ")
        normalized = first.lstrip("/!！.").lower()
        command_names = {item.lower() for item in command_names}
        if normalized in command_names:
            return rest.strip() if separator else ""
        return text

    def _headers(self) -> Dict[str, str]:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        organization = self._get_config("organization")
        project = self._get_config("project")
        if organization:
            headers["OpenAI-Organization"] = organization
        if project:
            headers["OpenAI-Project"] = project
        return headers

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=httpx.Timeout(self.timeout))

    def _format_api_error(self, response: httpx.Response) -> str:
        try:
            body = response.json()
            message = body.get("error", {}).get("message")
            if message:
                return f"OpenAI API HTTP {response.status_code}: {message}"
        except json.JSONDecodeError:
            pass
        return f"OpenAI API HTTP {response.status_code}: {response.text[:300]}"

    def _usage_text(self) -> str:
        return (
            "用法：\n"
            "/gptimg 一只赛博风格的猫，电影灯光\n"
            "/gptedit 把图片背景改成雨夜霓虹城市（消息中附带图片）\n"
            "/gptedit --image https://example.com/a.png 给人物换成红色外套\n"
            "可选参数：--size 1024x1024 --quality high --format png|jpeg|webp "
            "--n 1 --compression 90 --background auto|opaque"
        )

    def _normalize_base_url(self, value: str) -> str:
        return (value or "https://api.openai.com/v1").rstrip("/")

    def _get_config(self, key: str, default: Any = None) -> Any:
        if hasattr(self.config, "get"):
            return self.config.get(key, default)
        return default

    def _int_config(
        self, key: str, default: int, minimum: int, maximum: int
    ) -> int:
        try:
            value = int(self._get_config(key, default))
        except (TypeError, ValueError):
            value = default
        return max(minimum, min(maximum, value))

    def _bool_config(self, key: str, default: bool) -> bool:
        value = self._get_config(key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "on"}
        return bool(value)

    def _dedupe_paths(self, paths: Iterable[Path]) -> List[Path]:
        seen = set()
        deduped: List[Path] = []
        for path in paths:
            resolved = str(path)
            if resolved in seen:
                continue
            seen.add(resolved)
            deduped.append(path)
        return deduped

    def _guess_mime_type(self, path: Path) -> str:
        return mimetypes.guess_type(str(path))[0] or IMAGE_EXTENSIONS.get(
            path.suffix.lower(), "image/png"
        )

    def _extension_from_content_type(self, content_type: str) -> Optional[str]:
        content_type = content_type.split(";", 1)[0].strip().lower()
        for extension, mime_type in IMAGE_EXTENSIONS.items():
            if content_type == mime_type:
                return extension
        return mimetypes.guess_extension(content_type)

    def _cleanup_old_outputs(self) -> None:
        cutoff = time.time() - 24 * 60 * 60
        for path in self.tmp_dir.glob("*"):
            try:
                if path.is_file() and path.stat().st_mtime < cutoff:
                    path.unlink()
            except OSError:
                logger.warning("Failed to clean temporary image file: %s", path)
