"""V5-A：只轻度强化 SVG 根闭合标签，不强化回合结束标记。

普通 assistant 内容权重：1.0
最后一个 </svg> 片段权重：1.5
<end_of_turn>：保持普通权重 1.0

设计理由：
V4-A 同时使用 </svg>=2、<end_of_turn>=4 后，部分输出在 50～77 token
就提前结束。V5-A 只轻度鼓励先完成 SVG 根闭合，避免直接强化过早结束。
"""

from __future__ import annotations

from typing import Any

from swift.loss_scale import LossScale, loss_scale_map

SVG_CLOSE = "</svg>"
SVG_CLOSE_WEIGHT = 1.5


class SvgCloseOnlyLossScale(LossScale):
    """只为回答中最后一个 </svg> 设置轻度加权。"""

    is_binary = False

    def get_loss_scale(
        self,
        context: Any,
        **kwargs: Any,
    ) -> tuple[list[Any], list[float]]:
        if not isinstance(context, str):
            return [context], [1.0]

        close_pos = context.lower().rfind(SVG_CLOSE)
        if close_pos < 0:
            return [context], [1.0]

        before = context[:close_pos]
        close_tag = context[close_pos:close_pos + len(SVG_CLOSE)]
        after = context[close_pos + len(SVG_CLOSE):]

        parts: list[str] = []
        weights: list[float] = []

        if before:
            parts.append(before)
            weights.append(1.0)

        parts.append(close_tag)
        weights.append(SVG_CLOSE_WEIGHT)

        if after:
            parts.append(after)
            weights.append(1.0)

        return parts, weights


loss_scale_map["svg_close_only"] = SvgCloseOnlyLossScale
