from __future__ import annotations

import re
from dataclasses import dataclass, field

import markdown
import nh3
import yaml

_FRONT_MATTER = re.compile(
    r"\A\ufeff?(?:[ \t]*\r?\n)*---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)",
    re.DOTALL,
)
_ATTR = re.compile(r"(src|href)=([\"'])([^\"']+)\2")

_EXTRA_TAGS = {
    "img",
    "table",
    "thead",
    "tbody",
    "tfoot",
    "tr",
    "th",
    "td",
    "hr",
    "br",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "pre",
    "code",
    "sup",
    "sub",
    "details",
    "summary",
    "div",
    "span",
    "blockquote",
}


def _attribute_map() -> dict[str, set[str]]:
    attrs = {tag: set(values) for tag, values in nh3.ALLOWED_ATTRIBUTES.items()}
    attrs.setdefault("img", set()).update({"src", "alt", "title", "width", "height"})
    attrs.setdefault("a", set()).update({"href", "title"})
    attrs.setdefault("code", set()).update({"class"})
    attrs.setdefault("pre", set()).update({"class"})
    for tag in ("td", "th"):
        attrs.setdefault(tag, set()).update({"colspan", "rowspan", "align"})
    return attrs


_TAGS = set(nh3.ALLOWED_TAGS) | _EXTRA_TAGS
_ATTRS = _attribute_map()


@dataclass
class Features:
    pipeline: str | None = None
    library: str | None = None
    license: str | None = None
    tags: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    base_model: str | None = None
    model_type: str | None = None
    architectures: list[str] = field(default_factory=list)
    dtype: str | None = None
    quantization: str | None = None

    @property
    def architecture_label(self) -> str | None:
        if not self.architectures:
            return None
        return ", ".join(self.architectures)


def _text(value) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        parts = [part for item in value if (part := _text(item))]
        return ", ".join(parts) if parts else None
    return None


def _texts(value, limit: int = 12) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    if isinstance(value, list):
        parts = [part for item in value if (part := _text(item))]
        return parts[:limit]
    return []


def split_front_matter(readme: str) -> tuple[dict, str]:
    match = _FRONT_MATTER.match(readme or "")
    if not match:
        return {}, readme or ""
    try:
        loaded = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return {}, readme or ""
    if not isinstance(loaded, dict):
        return {}, readme or ""
    return loaded, readme[match.end() :]


def parse_features(readme: str, config: dict | None) -> Features:
    front, _body = split_front_matter(readme or "")
    config = config or {}
    quant = config.get("quantization_config")
    if not isinstance(quant, dict):
        quant = {}
    architectures = config.get("architectures") or []
    if isinstance(architectures, str):
        architectures = [architectures]
    if not isinstance(architectures, list):
        architectures = []
    return Features(
        pipeline=_text(front.get("pipeline_tag")),
        library=_text(front.get("library_name")),
        license=_text(front.get("license")),
        tags=_texts(front.get("tags")),
        languages=_texts(front.get("language") or front.get("languages")),
        base_model=_text(front.get("base_model")),
        model_type=_text(config.get("model_type")),
        architectures=[str(item) for item in architectures if item],
        dtype=_text(config.get("torch_dtype") or config.get("dtype")),
        quantization=_text(quant.get("quant_method") or quant.get("quant_type")),
    )


def _rewrite_url(url: str, org: str, repo: str) -> str:
    target = url.strip()
    if not target or target.startswith(("#", "mailto:", "data:", "//")):
        return url
    lower = target.lower()
    if lower.startswith("http://") or lower.startswith("https://"):
        return url
    if target.startswith("/"):
        return url
    while target.startswith("./"):
        target = target[2:]
    parts = target.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return url
    return f"/models/{org}/{repo}/raw/{target}"


def _rewrite_html(html: str, org: str, repo: str) -> str:
    def replace(match: re.Match) -> str:
        attr, quote, url = match.group(1), match.group(2), match.group(3)
        return f"{attr}={quote}{_rewrite_url(url, org, repo)}{quote}"

    return _ATTR.sub(replace, html)


def render_readme(readme: str, org: str, repo: str) -> str:
    _front, body = split_front_matter(readme or "")
    if not body.strip():
        return ""
    html = markdown.markdown(
        body,
        extensions=["tables", "fenced_code", "sane_lists"],
        output_format="html",
    )
    html = _rewrite_html(html, org, repo)
    return nh3.clean(
        html,
        tags=_TAGS,
        attributes=_ATTRS,
        url_schemes={"http", "https", "mailto"},
        link_rel="noopener noreferrer",
    )


def detail_rows(features: Features) -> list[tuple[str, str]]:
    rows = [
        ("Pipeline", features.pipeline),
        ("Model type", features.model_type),
        ("Architecture", features.architecture_label),
        ("Quantization", features.quantization),
        ("Dtype", features.dtype),
        ("Library", features.library),
        ("License", features.license),
        ("Languages", ", ".join(features.languages) if features.languages else None),
        ("Base model", features.base_model),
        ("Tags", ", ".join(features.tags) if features.tags else None),
    ]
    return [(label, value) for label, value in rows if value]
