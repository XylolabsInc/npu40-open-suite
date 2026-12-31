# SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Summarize open-runtime runs in Markdown."""

import csv
import math
from pathlib import Path


def make_report(paths):
    rows = {}
    for path in paths:
        with Path(path).open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row.get("runtime") != "npu40-open-runtime":
                    raise ValueError("expected open-runtime results in {}".format(path))
                key = (row["model"], row["mode"])
                if key in rows:
                    raise ValueError("duplicate model/mode: {}".format(key))
                rows[key] = row
    if not rows:
        raise ValueError("no result rows")
    lines = [
        "| Model | Mode | FPS | Accuracy |",
        "| --- | --- | ---: | --- |",
    ]

    def escape(value):
        return str(value).replace("|", "\\|").replace("\n", " ")

    for (model, mode), row in sorted(rows.items()):
        fps = float(row["FPS"])
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("FPS must be finite and positive")
        lines.append(
            "| {} | {} | {:.2f} | {} |".format(
                escape(model), escape(mode), fps, escape(row["accuracy"])
            )
        )
    return "\n".join(lines) + "\n"
