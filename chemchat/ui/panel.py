"""ChemChat 悬浮面板（Tkinter 视图层，很薄：逻辑都在 controller.py）。

样子参照演示视频：置顶的小面板，标题 "ChemChat"，右上角是状态（Thinking → 总耗时）和 ··· ⤢ – × 四个小按钮；
一个输入框（占位符"描述一个结构…"）和一个深色的"发送 ↗"按钮。默认贴在 ChemDraw 窗口的右上角。"""
from __future__ import annotations
import math
import os
import sys
import threading
import tkinter as tk
from tkinter import ttk
import unicodedata

from ..config import get_active_profile_name, get_profile, list_profiles, load_config, save_config
from ..driver import winutil
from ..probe import API_BASE_PRESETS, CLOUD_LLM_PRESETS, LOCAL_LLM_PRESETS, get_recommended_models, probe_models
from ..styles import STYLE_CHOICES
from .controller import PanelController, build_followup_chips
from .slash import parse_slash_command

W = 440
PLACEHOLDER = "描述一个结构…"
BG, FG, MUTED, FIELD, DARK = "#fafafa", "#1f1f1f", "#8a8a8a", "#efeff0", "#1f1f1f"
LEVEL_COLOR = {"info": "#555555", "warn": "#b26a00", "error": "#c62828", "none": "#555555"}
FONT_UI = ("Microsoft YaHei UI", 10)
FONT_TITLE = ("Georgia", 12, "bold")
FONT_MSG = ("Microsoft YaHei UI", 9)

_STRUCTURED_MSG_MARKERS: tuple[str, ...] = (
    "Error（",
    "Error(",
    "Error (",
    "Warning（",
    "Warning(",
    "Warning (",
    "已自动修复",
    "未执行自动修改",
    "待确认",
    "可撤销步骤",
    "可重做步骤",
    "请选择目标",
    "请确认编号",
    "复检通过",
    "Slash 快捷命令",
    "会话化学记忆",
    "可用配置方案",
    "可用期刊样式",
    "命令用法",
)
_SLASH_MAX_VISIBLE = 8


def _is_structured_message(text: str) -> bool:
    """判断消息是否为结构化诊断/修复/确认报告（默认不按 3 行硬截断）。"""
    if not text:
        return False
    if any(marker in text for marker in _STRUCTURED_MSG_MARKERS):
        return True
    lines = text.splitlines()
    if len(lines) > 3 and any(
        ln.lstrip().startswith(("✓ ", "1. ", "1、")) for ln in lines
    ):
        return True
    return False


def _estimate_visual_lines(text: str, line_units: float = 58.0) -> int:
    """按全角=2、半角=1 的等效列宽估算自动换行后的可视行数（约 38–42 中英混排字符/行）。"""
    if not text:
        return 1
    total = 0
    for raw_line in text.splitlines():
        if not raw_line:
            total += 1
            continue
        units = 0.0
        for ch in raw_line:
            eaw = unicodedata.east_asian_width(ch)
            units += 2.0 if eaw in ("W", "F") else 1.0
        total += max(1, math.ceil(units / line_units))
    return max(1, total)


class _ScrollableMessage:
    """轻量可滚动消息视图适配器：真实 Tk 下用只读 Text + 按需 Scrollbar，faketk 下回退 Label。"""

    def __init__(
        self,
        master,
        *,
        bg: str = BG,
        fg: str = LEVEL_COLOR["info"],
        font=FONT_MSG,
        wraplength: int = W - 32,
        max_lines: int = 14,
    ):
        self.master = master
        self._text: str = ""
        self._packed: bool = False
        self._max_lines: int = max(1, int(max_lines))
        self._visible_lines: int = 1
        self._total_lines: int = 1
        self._scrollbar_visible: bool = False
        self._use_text: bool = hasattr(tk, "Text") and hasattr(tk, "Scrollbar")

        if self._use_text:
            self.cfg: dict = {"text": "", "bg": bg, "fg": fg, "font": font}
            self._container = tk.Frame(master, bg=bg)
            self._text_widget = tk.Text(
                self._container,
                wrap="word",
                state="disabled",
                relief="flat",
                borderwidth=0,
                highlightthickness=0,
                bg=bg,
                fg=fg,
                font=font,
                cursor="arrow",
                width=1,
                height=1,
                padx=0,
                pady=0,
            )
            self._scrollbar = tk.Scrollbar(
                self._container,
                orient="vertical",
                command=self._text_widget.yview,
            )
            self._text_widget.configure(yscrollcommand=self._scrollbar.set)
            self._text_widget.pack(side="left", fill="both", expand=True)
            self._text_widget.bind("<MouseWheel>", self._on_mousewheel)
            self._container.bind("<MouseWheel>", self._on_mousewheel)
            if hasattr(master, "bind"):
                master.bind("<MouseWheel>", self._on_master_mousewheel)
        else:
            self._label = tk.Label(
                master,
                text="",
                bg=bg,
                fg=fg,
                font=font,
                justify="left",
                anchor="w",
                wraplength=wraplength,
            )
            self.cfg = self._label.cfg if hasattr(self._label, "cfg") else {"text": "", "bg": bg, "fg": fg, "font": font}

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        self.configure(text=value)

    @property
    def packed(self) -> bool:
        return self._packed

    @property
    def scrollbar_visible(self) -> bool:
        return self._scrollbar_visible

    @property
    def visible_lines(self) -> int:
        return self._visible_lines

    @property
    def total_lines(self) -> int:
        return self._total_lines

    @property
    def max_lines(self) -> int:
        return self._max_lines

    def __getitem__(self, key: str):
        return self.cfg.get(key)

    def __setitem__(self, key: str, value) -> None:
        self.configure(**{key: value})

    def cget(self, key: str):
        return self.cfg.get(key)

    def _on_mousewheel(self, event):
        if not (self._use_text and self._packed and self._scrollbar_visible):
            return None
        if not hasattr(self._text_widget, "yview_scroll"):
            return None
        delta = getattr(event, "delta", 0)
        if delta:
            step = -1 if delta > 0 else 1
            units = max(1, abs(int(delta)) // 120)
            self._text_widget.yview_scroll(step * units, "units")
        elif getattr(event, "num", None) == 4:
            self._text_widget.yview_scroll(-1, "units")
        elif getattr(event, "num", None) == 5:
            self._text_widget.yview_scroll(1, "units")
        return "break"

    def _on_master_mousewheel(self, event):
        if self._packed and self._scrollbar_visible:
            return self._on_mousewheel(event)
        return None

    def _sync_text_widget(self) -> None:
        vis_lines = _estimate_visual_lines(self._text)
        max_lines = max(1, int(self._max_lines))
        height = min(vis_lines, max_lines)
        needs_scroll = vis_lines > max_lines
        self._total_lines = vis_lines
        self._visible_lines = height
        self._text_widget.configure(state="normal", height=height)
        self._text_widget.delete("1.0", "end")
        if self._text:
            self._text_widget.insert("1.0", self._text)
        self._text_widget.configure(state="disabled")
        if hasattr(self._text_widget, "yview_moveto"):
            self._text_widget.yview_moveto(0.0)
        if needs_scroll:
            if not self._scrollbar_visible:
                # 先 pack 右侧滚动条，再 pack 左侧 Text，避免 Text 抢占全宽把滚动条挤出容器
                self._text_widget.pack_forget()
                self._scrollbar.pack(side="right", fill="y", padx=(4, 0))
                self._text_widget.pack(side="left", fill="both", expand=True)
                self._scrollbar_visible = True
        else:
            if self._scrollbar_visible:
                self._scrollbar.pack_forget()
                self._scrollbar_visible = False

    def configure(self, **kw) -> None:
        text_changed = "text" in kw
        new_text = kw.pop("text", None)
        max_lines = kw.pop("max_lines", None)
        if max_lines is not None:
            self._max_lines = max(1, int(max_lines))
        if kw:
            self.cfg.update(kw)
        if text_changed:
            self._text = "" if new_text is None else str(new_text)
            self.cfg["text"] = self._text

        if self._use_text:
            style_kw = {k: v for k, v in kw.items() if k in ("fg", "bg", "font")}
            if style_kw:
                self._text_widget.configure(**style_kw)
            if text_changed or max_lines is not None:
                self._sync_text_widget()
        else:
            label_kw = dict(kw)
            if text_changed:
                label_kw["text"] = self._text
            if label_kw:
                self._label.configure(**label_kw)
            if text_changed or max_lines is not None:
                vis_lines = _estimate_visual_lines(self._text)
                self._total_lines = vis_lines
                self._visible_lines = min(vis_lines, self._max_lines)
                self._scrollbar_visible = False

    config = configure

    def pack(self, **kw) -> None:
        if self._use_text:
            self._container.pack(**kw)
        else:
            self._label.pack(**kw)
        self._packed = True

    def pack_forget(self) -> None:
        if self._use_text:
            self._container.pack_forget()
        else:
            self._label.pack_forget()
        self._packed = False

    def winfo_reqheight(self) -> int:
        if self._use_text:
            return int(self._container.winfo_reqheight())
        return int(self._label.winfo_reqheight())

    def bind(self, seq: str, fn):
        if self._use_text:
            return self._text_widget.bind(seq, fn)
        return self._label.bind(seq, fn)


class SettingsDialog(tk.Toplevel):
    def __init__(self, panel: "Panel"):
        super().__init__(panel.root)
        self.panel = panel
        c = panel.controller
        self.title("ChemChat 设置")
        self.resizable(False, False)
        self.attributes("-topmost", True)

        self.var_profile = tk.StringVar(value=getattr(c, "active_profile", "") or get_active_profile_name(c.cfg))
        self.var_key = tk.StringVar(value=c.api_key)
        self.var_base = tk.StringVar(value=c.cfg.get("api_base", ""))
        self.var_model = tk.StringVar(value=c.cfg.get("model", "deepseek-chat"))

        curr_style = c.cfg.get("style", "ACS 1996")
        init_style_display = next((desc for name, desc in STYLE_CHOICES if name.lower() == curr_style.lower()), curr_style)
        self.var_style = tk.StringVar(value=init_style_display)

        self.var_confidential = tk.BooleanVar(value=bool(getattr(c, "confidential_mode", c.cfg.get("confidential_mode", False))))
        self.var_remember = tk.BooleanVar(value=bool(c.cfg.get("api_key")))
        self.var_native = tk.BooleanVar(value=c.cfg.get("native_labels", True))
        self.var_compact = tk.BooleanVar(value=c.cfg.get("compact_rows", False))

        # ---- 行 0: 配置方案 (Profile) ----
        tk.Label(self, text="配置方案", font=FONT_UI).grid(row=0, column=0, sticky="w", padx=12, pady=5)
        profile_names = c.list_profiles() if hasattr(c, "list_profiles") else list_profiles(c.cfg)
        self.cb_profile = ttk.Combobox(self, textvariable=self.var_profile, values=profile_names, width=40, font=FONT_UI)
        self.cb_profile.grid(row=0, column=1, sticky="w", padx=12, pady=5)
        self.cb_profile.bind("<<ComboboxSelected>>", self._on_profile_selected)

        # ---- 行 1: 本地私有模型一键预设 ----
        tk.Label(self, text="一键预设", font=FONT_UI).grid(row=1, column=0, sticky="w", padx=12, pady=4)
        preset_frame = tk.Frame(self)
        preset_frame.grid(row=1, column=1, sticky="w", padx=12, pady=4)
        self.preset_buttons: dict[str, tk.Button] = {}
        for key, title in (("ollama", "Ollama"), ("vllm", "vLLM"), ("lmstudio", "LM Studio")):
            btn = tk.Button(
                preset_frame,
                text=title,
                command=lambda k=key: self.apply_local_preset(k),
                bg="#e8f5e9",
                fg="#1b5e20",
                relief="groove",
                font=("Microsoft YaHei UI", 9),
                padx=8,
                pady=2,
                cursor="hand2",
            )
            btn.pack(side="left", padx=(0, 6))
            self.preset_buttons[key] = btn
        tk.Label(preset_frame, text="｜云端", font=("Microsoft YaHei UI", 9), fg="#777777").pack(side="left", padx=(4, 6))
        for key, title in (("deepseek", "DeepSeek"), ("google", "Google AI Studio")):
            btn = tk.Button(
                preset_frame,
                text=title,
                command=lambda k=key: self.apply_cloud_preset(k),
                bg="#e3f2fd",
                fg="#0d47a1",
                relief="groove",
                font=("Microsoft YaHei UI", 9),
                padx=8,
                pady=2,
                cursor="hand2",
            )
            btn.pack(side="left", padx=(0, 6))
            self.preset_buttons[key] = btn

        # ---- 行 2: API Key ----
        tk.Label(self, text="API Key", font=FONT_UI).grid(row=2, column=0, sticky="w", padx=12, pady=5)
        self.entry_key = tk.Entry(self, textvariable=self.var_key, show="*", width=42, font=FONT_UI)
        self.entry_key.grid(row=2, column=1, sticky="w", padx=12, pady=5)

        # ---- 行 3: API 地址 ----
        tk.Label(self, text="API 地址", font=FONT_UI).grid(row=3, column=0, sticky="w", padx=12, pady=5)
        base_options = [url for url, _ in API_BASE_PRESETS]
        self.cb_base = ttk.Combobox(self, textvariable=self.var_base, values=base_options, width=40, font=FONT_UI)
        self.cb_base.grid(row=3, column=1, sticky="w", padx=12, pady=5)
        self.cb_base.bind("<<ComboboxSelected>>", self._on_base_changed)

        tk.Label(self, text="（留空为官方 DeepSeek，支持 Google AI Studio / Ollama / vLLM / LM Studio / SiliconFlow 等）",
                 font=("Microsoft YaHei UI", 8), fg="#777777").grid(row=4, column=1, sticky="w", padx=12)

        # ---- 行 5: 模型名称 + 探测刷新 ----
        tk.Label(self, text="模型名称", font=FONT_UI).grid(row=5, column=0, sticky="w", padx=12, pady=5)
        model_frame = tk.Frame(self)
        model_frame.grid(row=5, column=1, sticky="w", padx=12, pady=5)

        suggested_models = get_recommended_models(self.var_base.get(), self.var_key.get())
        self.cb_model = ttk.Combobox(model_frame, textvariable=self.var_model, values=suggested_models, width=28, font=FONT_UI)
        self.cb_model.pack(side="left", padx=(0, 6))

        self.btn_refresh = tk.Button(model_frame, text="刷新模型 ⟳", command=self.refresh_models,
                                     bg="#e0e0e0", fg=DARK, relief="groove", font=("Microsoft YaHei UI", 9), padx=6, pady=2, cursor="hand2")
        self.btn_refresh.pack(side="left")

        self.lbl_probe_status = tk.Label(self, text="（可根据 API 地址推荐模型，或点击 ⟳ 探测 /v1/models 可用模型）",
                                         font=("Microsoft YaHei UI", 8), fg="#777777")
        self.lbl_probe_status.grid(row=6, column=1, sticky="w", padx=12)

        # ---- 行 7: 期刊排版风格 ----
        tk.Label(self, text="期刊排版风格", font=FONT_UI).grid(row=7, column=0, sticky="w", padx=12, pady=5)
        style_options = [desc for _, desc in STYLE_CHOICES]
        self.cb_style = ttk.Combobox(self, textvariable=self.var_style, values=style_options, state="readonly", width=40, font=FONT_UI)
        self.cb_style.grid(row=7, column=1, sticky="w", padx=12, pady=5)

        # ---- 勾选项 ----
        tk.Checkbutton(
            self,
            text="保密离线模式（硬阻断 PubChem 等公网请求，仅允许本机/局域网模型）",
            variable=self.var_confidential,
            font=FONT_UI,
        ).grid(row=8, column=1, sticky="w", padx=12, pady=(6, 0))
        tk.Checkbutton(self, text="记住 Key（Windows 下用 DPAPI 加密保存在本机用户目录）", variable=self.var_remember, font=FONT_UI).grid(row=9, column=1, sticky="w", padx=12)
        tk.Checkbutton(self, text="原子标签由 ChemDraw 排版（推荐）", variable=self.var_native, font=FONT_UI).grid(row=10, column=1, sticky="w", padx=12)
        tk.Checkbutton(self, text="紧凑行距", variable=self.var_compact, font=FONT_UI).grid(row=11, column=1, sticky="w", padx=12)

        # ---- 底部保存 ----
        btn_frame = tk.Frame(self)
        btn_frame.grid(row=12, column=1, sticky="e", padx=12, pady=10)
        tk.Button(btn_frame, text="保存", command=self.save, bg=DARK, fg="white", relief="flat", padx=16,
                  font=FONT_UI).pack(side="right")

        self.bind("<Return>", lambda e: self.save())
        self.bind("<Escape>", lambda e: self.destroy())

    def _on_profile_selected(self, event=None):
        name = self.var_profile.get().strip()
        if not name:
            return
        prof = get_profile(self.panel.controller.cfg, name)
        self.var_base.set(prof.get("api_base", ""))
        self.var_model.set(prof.get("model", "") or "deepseek-chat")
        self.var_key.set(prof.get("api_key", ""))
        self.var_remember.set(bool(prof.get("api_key")))
        self.var_confidential.set(bool(prof.get("confidential_mode", False)))
        self.var_native.set(bool(prof.get("native_labels", True)))
        self.var_compact.set(bool(prof.get("compact_rows", False)))
        p_style = prof.get("style", "ACS 1996")
        disp = next((desc for sname, desc in STYLE_CHOICES if sname.lower() == p_style.lower()), p_style)
        self.var_style.set(disp)
        self._on_base_changed()

    def apply_local_preset(self, provider: str):
        preset = LOCAL_LLM_PRESETS.get(provider)
        if not preset:
            return
        self.var_base.set(preset["api_base"])
        self.var_model.set(preset["default_model"])
        self.var_confidential.set(bool(preset.get("confidential_mode", True)))
        recs = get_recommended_models(preset["api_base"], self.var_key.get())
        self.cb_model["values"] = recs
        self.lbl_probe_status.configure(
            text=f"已应用 {preset['label']} 预设并开启保密离线模式，可点击 ⟳ 探测可用模型",
            fg="#2e7d32",
        )

    def apply_cloud_preset(self, provider: str):
        preset = CLOUD_LLM_PRESETS.get(provider)
        if not preset:
            return
        prev_provider = get_recommended_models(self.var_base.get(), "")
        self.var_base.set(preset["api_base"])
        self.var_model.set(preset["default_model"])
        self.var_confidential.set(bool(preset.get("confidential_mode", False)))
        recs = get_recommended_models(preset["api_base"], "")
        self.cb_model["values"] = recs
        if recs != prev_provider:
            # 切换服务商时清空旧 Key，避免把 DeepSeek Key 发给 Google（或反之）
            self.var_key.set("")
        hint = "请填写 aistudio.google.com 申请的 API Key" if provider == "google" else "请填写 DeepSeek API Key"
        self.lbl_probe_status.configure(text=f"已应用 {preset['label']} 预设，{hint}，可点击 ⟳ 探测可用模型", fg="#1565c0")

    def _on_base_changed(self, event=None):
        base = self.var_base.get()
        key = self.var_key.get()
        recs = get_recommended_models(base, key)
        self.cb_model["values"] = recs
        if recs and (not self.var_model.get() or self.var_model.get() in (
            "deepseek-chat", "gpt-4o", "deepseek-ai/DeepSeek-V3", "deepseek-r1:latest", "qwen2.5-coder:latest", "default",
            "gemini-2.5-flash",
        )):
            self.var_model.set(recs[0])

    def refresh_models(self):
        base = self.var_base.get().strip()
        key = self.var_key.get().strip()
        conf = bool(self.var_confidential.get())
        self.btn_refresh.configure(state="disabled", text="探测中…")
        self.lbl_probe_status.configure(text="正在连接 API 端点探测可用模型…", fg="#555555")

        def _worker():
            try:
                models = probe_models(base, key, confidential=conf)
                self.after(0, lambda: self._on_probe_success(models))
            except Exception as e:
                err_msg = str(e)
                self.after(0, lambda: self._on_probe_fail(err_msg))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_probe_success(self, models: list[str]):
        self.btn_refresh.configure(state="normal", text="刷新模型 ⟳")
        self.cb_model["values"] = models
        if models:
            self.lbl_probe_status.configure(text=f"✓ 探测成功，已发现 {len(models)} 个可用模型", fg="#2e7d32")
            if not self.var_model.get() or self.var_model.get() not in models:
                self.var_model.set(models[0])

    def _on_probe_fail(self, err_msg: str):
        self.btn_refresh.configure(state="normal", text="刷新模型 ⟳")
        short = err_msg if len(err_msg) < 38 else err_msg[:35] + "…"
        self.lbl_probe_status.configure(text=f"✗ {short}", fg="#c62828")

    def save(self):
        style_val = self.var_style.get().strip()
        if "（" in style_val:
            style_val = style_val.split("（")[0].strip()
        elif "(" in style_val:
            from ..styles import resolve_style
            if resolve_style(style_val) is None:
                style_val = style_val.split("(")[0].strip()
        self.panel.controller.apply_settings(
            api_key=self.var_key.get(),
            model=self.var_model.get(),
            native_labels=self.var_native.get(),
            compact_rows=self.var_compact.get(),
            remember=self.var_remember.get(),
            api_base=self.var_base.get(),
            style=style_val,
            confidential_mode=self.var_confidential.get(),
            profile=self.var_profile.get().strip() or None,
        )
        self.destroy()
        self.panel.show_message("设置已保存。", "info")
        self.panel.focus_input()


class Panel:
    """实现 PanelController 需要的视图接口。"""

    def __init__(self):
        self.controller: PanelController | None = None
        self.root = tk.Tk()
        r = self.root
        r.title("ChemChat")
        r.overrideredirect(True)                       # 无边框，像视频里那样
        r.attributes("-topmost", True)
        r.configure(bg=BG, highlightthickness=1, highlightbackground="#d6d6d8", highlightcolor="#d6d6d8")
        self.expanded = False
        self.collapsed = False
        self._placeholder_on = False
        self._last_message = ("", "none")
        self._chips: list[dict] = []
        self._chip_rows: list[tk.Frame] = []
        self._chip_buttons: list[tk.Button] = []
        self._slash_items: list = []
        self._slash_rows: list = []
        self._slash_index: int = 0
        self._slash_visible: bool = False
        self._slash_navigated: bool = False

        # ---- 标题栏 ----
        self.header = tk.Frame(r, bg=BG)
        self.header.pack(fill="x", padx=14, pady=(10, 0))
        tk.Label(self.header, text="ChemChat", font=FONT_TITLE, bg=BG, fg=FG).pack(side="left")
        self.conf_badge = tk.Label(
            self.header,
            text="🔒 保密",
            bg="#e8f5e9",
            fg="#2e7d32",
            font=("Microsoft YaHei UI", 8, "bold"),
            padx=5,
            pady=1,
        )
        for text, cmd in (("×", self.quit), ("–", self.toggle_collapse), ("⤢", self.toggle_expand), ("···", self.open_menu)):
            b = tk.Label(self.header, text=text, bg=BG, fg=MUTED, font=FONT_UI, cursor="hand2", padx=5)
            b.pack(side="right")
            b.bind("<Button-1>", lambda e, c=cmd: c())
            if text == "···":
                self.menu_btn = b
        self.status = tk.Label(self.header, text="", bg=BG, fg=MUTED, font=("Microsoft YaHei UI", 9))
        self.status.pack(side="right", padx=(0, 8))
        for w in (self.header,):
            w.bind("<ButtonPress-1>", self._drag_start)
            w.bind("<B1-Motion>", self._drag_move)

        # ---- 输入行 ----
        self.body = tk.Frame(r, bg=BG)
        self.body.pack(fill="x", padx=14, pady=(8, 12))
        self.entry = tk.Entry(self.body, relief="flat", bg=FIELD, fg=FG, font=("Microsoft YaHei UI", 11),
                              insertbackground=FG, highlightthickness=1, highlightbackground=FIELD, highlightcolor="#bdbdc0")
        self.entry.pack(side="left", fill="x", expand=True, ipady=7, padx=(0, 8))
        self.entry.bind("<FocusIn>", self._focus_in)
        self.entry.bind("<FocusOut>", self._focus_out)
        self.entry.bind("<Return>", self._on_send)
        self.entry.bind("<Up>", self._on_history_up)
        self.entry.bind("<Down>", self._on_history_down)
        self.entry.bind("<Tab>", self._on_slash_tab)
        self.entry.bind("<Escape>", self._on_slash_escape)
        self.entry.bind("<KeyRelease>", self._on_entry_key)
        self.entry.bind("<Button-1>", lambda e: r.focus_force())          # 无边框窗口默认拿不到键盘焦点
        r.bind("<Control-z>", self._on_ctrl_z)
        r.bind("<Control-Z>", self._on_ctrl_z)
        r.bind("<Control-y>", self._on_ctrl_redo)
        r.bind("<Control-Y>", self._on_ctrl_redo)
        r.bind("<Control-Shift-z>", self._on_ctrl_redo)
        r.bind("<Control-Shift-Z>", self._on_ctrl_redo)
        r.bind("<Control-h>", self._on_ctrl_history)
        r.bind("<Control-H>", self._on_ctrl_history)
        r.bind("<Control-l>", lambda e: (self.clear_input(), self.show_message("", "none"), self.clear_followup_chips()))
        r.bind("<Control-L>", lambda e: (self.clear_input(), self.show_message("", "none"), self.clear_followup_chips()))
        self.send_btn = tk.Button(self.body, text="发送 ↗", command=self._on_send, bg=DARK, fg="white",
                                  activebackground="#000000", activeforeground="white", relief="flat",
                                  font=FONT_UI, padx=14, pady=5, cursor="hand2")
        self.send_btn.pack(side="right")
        self._slash_frame = tk.Frame(r, bg="#ffffff", highlightthickness=1, highlightbackground="#d6d6d8")
        self.msg = _ScrollableMessage(
            r,
            bg=BG,
            fg=LEVEL_COLOR["info"],
            font=FONT_MSG,
            wraplength=W - 32,
        )
        self._chip_frame = tk.Frame(r, bg=BG)
        self._show_placeholder()
        self._place_window()
        r.after(150, self._round_corners)
        r.after(80, self._tick)

    def bind_controller(self, controller: PanelController):
        self.controller = controller
        self.set_confidential_badge(
            bool(getattr(controller, "confidential_mode", False)),
            getattr(controller, "active_profile", ""),
        )

    def set_confidential_badge(self, enabled: bool, profile_name: str = "") -> None:
        """在标题栏显示或隐藏保密离线模式徽标。"""
        if enabled:
            label = f"🔒 {profile_name}" if profile_name else "🔒 保密"
            self.conf_badge.configure(text=label)
            self.conf_badge.pack(side="left", padx=(6, 0))
        else:
            self.conf_badge.pack_forget()

    # ---------------------------------------------------------- 视图接口（给控制器用）
    def get_input(self) -> str:
        return "" if self._placeholder_on else self.entry.get()

    def set_input(self, text: str) -> None:
        self._hide_placeholder()
        self.entry.delete(0, "end")
        self.entry.insert(0, text)

    def clear_input(self):
        self.hide_slash_menu()
        self.entry.delete(0, "end")
        self._show_placeholder()

    def set_status(self, text: str):
        self.status.configure(text=text)

    def set_busy(self, busy: bool):
        self.send_btn.configure(state="disabled" if busy else "normal", bg="#8a8a8a" if busy else DARK)

    def _screen_height(self) -> int:
        fn = getattr(self.root, "winfo_screenheight", None)
        if callable(fn):
            try:
                val = int(fn())
                if val > 0:
                    return val
            except Exception:                                        # noqa: BLE001
                pass
        return 1080

    def _max_message_lines(self) -> int:
        screen_h = self._screen_height()
        try:
            y = max(0, int(self.root.winfo_y()))
        except Exception:                                            # noqa: BLE001
            y = 80
        avail = max(0, screen_h - y - 160)
        cap = 20 if self.expanded else 14
        return max(4, min(cap, avail // 18))

    def _adjust_height(self):
        try:
            self.root.update_idletasks()
            req_h = int(self.root.winfo_reqheight())
            x = int(self.root.winfo_x())
            y = int(self.root.winfo_y())
            screen_h = self._screen_height()
            max_h = max(160, screen_h - max(0, y) - 48)
            h = min(req_h, max_h)
            self.root.geometry(f"{W}x{h}+{x}+{y}")
        except Exception:                                            # noqa: BLE001
            pass

    def show_message(self, text: str, level: str = "info"):
        self._last_message = (text, level)
        if not text:
            self.msg.configure(text="")
            self.msg.pack_forget()
            self._adjust_height()
            return
        keep_full = self.expanded or _is_structured_message(text)
        shown = text if keep_full else "\n".join(text.splitlines()[:3])
        self.msg.configure(
            text=shown,
            fg=LEVEL_COLOR.get(level, LEVEL_COLOR["info"]),
            max_lines=self._max_message_lines(),
        )
        self.msg.pack(fill="x", padx=14, pady=(0, 10))
        if self._chip_buttons and not self.collapsed:
            self._chip_frame.pack_forget()
            self._chip_frame.pack(fill="x", padx=14, pady=(0, 10))
        self._adjust_height()

    def clear_followup_chips(self) -> None:
        """收起并销毁轻量后续操作芯片栏。"""
        for btn in self._chip_buttons:
            try:
                btn.destroy()
            except Exception:                                        # noqa: BLE001
                pass
        for row in self._chip_rows:
            try:
                row.destroy()
            except Exception:                                        # noqa: BLE001
                pass
        self._chip_buttons.clear()
        self._chip_rows.clear()
        self._chips.clear()
        self._chip_frame.pack_forget()
        self._adjust_height()

    def show_followup_chips(self, chips: list[dict] | None) -> None:
        """渲染轻量后续操作芯片（零占位收起/展开）。"""
        self.clear_followup_chips()
        if not chips:
            return
        self._chips = [dict(c) for c in chips]
        row = tk.Frame(self._chip_frame, bg=BG)
        row.pack(fill="x", pady=(0, 4))
        self._chip_rows.append(row)
        row_chars = 0
        for chip in self._chips:
            label = str(chip.get("label") or "").strip()
            if not label:
                continue
            if row_chars > 0 and row_chars + len(label) + 4 > 34:
                row = tk.Frame(self._chip_frame, bg=BG)
                row.pack(fill="x", pady=(0, 4))
                self._chip_rows.append(row)
                row_chars = 0
            kind = chip.get("kind", "")
            if kind == "lint_fix":
                btn_bg, btn_fg, active_bg = "#e8f5e9", "#1b5e20", "#d4edda"
            elif kind == "cancel":
                btn_bg, btn_fg, active_bg = "#f2f2f3", MUTED, "#e4e4e7"
            else:
                btn_bg, btn_fg, active_bg = "#eef2f6", FG, "#dfe5ec"
            btn = tk.Button(
                row,
                text=label,
                command=lambda c=dict(chip): self._on_chip_click(c),
                bg=btn_bg,
                fg=btn_fg,
                activebackground=active_bg,
                activeforeground=btn_fg,
                relief="flat",
                bd=0,
                highlightthickness=1,
                highlightbackground="#d6d6d8",
                font=("Microsoft YaHei UI", 8),
                padx=8,
                pady=3,
                cursor="hand2",
            )
            btn.pack(side="left", padx=(0, 6))
            self._chip_buttons.append(btn)
            row_chars += len(label) + 4
        if self._chip_buttons and not self.collapsed:
            self._chip_frame.pack(fill="x", padx=14, pady=(0, 10))
        self._adjust_height()

    def _on_chip_click(self, chip: dict) -> None:
        self.clear_followup_chips()
        if not self.controller:
            return
        action = chip.get("action")
        if action == "submit":
            prompt = str(chip.get("prompt") or "").strip()
            if prompt:
                self.controller.submit(prompt)
        elif action == "cancel_confirm":
            if hasattr(self.controller, "cancel_confirmation"):
                self.controller.cancel_confirmation()
            else:
                self.controller.pending_confirmation = None
                self.show_message("已取消操作。", "info")

    # ---------------------------------------------------------- Slash 快捷补全下拉
    def hide_slash_menu(self) -> None:
        """收起并清理 Slash 快捷补全下拉列表（零占位、不抢焦点）。"""
        for row in self._slash_rows:
            try:
                row.destroy()
            except Exception:                                        # noqa: BLE001
                pass
        self._slash_rows.clear()
        self._slash_items.clear()
        self._slash_index = 0
        self._slash_navigated = False
        if self._slash_visible:
            self._slash_frame.pack_forget()
            self._slash_visible = False
            self._adjust_height()

    def _render_slash_rows(self) -> None:
        for row in self._slash_rows:
            try:
                row.destroy()
            except Exception:                                        # noqa: BLE001
                pass
        self._slash_rows.clear()
        total = len(self._slash_items)
        if total == 0:
            return
        max_vis = _SLASH_MAX_VISIBLE
        start = 0
        if total > max_vis:
            start = max(0, min(self._slash_index - max_vis // 2, total - max_vis))
        end = min(total, start + max_vis)
        for idx in range(start, end):
            item = self._slash_items[idx]
            active = idx == self._slash_index
            row_bg = "#eef2f6" if active else "#ffffff"
            row = tk.Frame(self._slash_frame, bg=row_bg, cursor="hand2")
            row.pack(fill="x", padx=2, pady=1)
            lbl_left = tk.Label(
                row,
                text=item.label,
                bg=row_bg,
                fg=DARK if active else FG,
                font=("Microsoft YaHei UI", 9, "bold" if active else "normal"),
                anchor="w",
                padx=6,
                pady=2,
            )
            lbl_left.pack(side="left")
            if item.detail:
                lbl_right = tk.Label(
                    row,
                    text=item.detail,
                    bg=row_bg,
                    fg=MUTED,
                    font=("Microsoft YaHei UI", 8),
                    anchor="e",
                    padx=6,
                    pady=2,
                )
                lbl_right.pack(side="right")
                lbl_right.bind("<Button-1>", lambda e, i=idx: self._on_slash_click(i))
            row.bind("<Button-1>", lambda e, i=idx: self._on_slash_click(i))
            lbl_left.bind("<Button-1>", lambda e, i=idx: self._on_slash_click(i))
            self._slash_rows.append(row)

    def _refresh_slash_menu(self) -> None:
        if self.collapsed or not self.controller:
            self.hide_slash_menu()
            return
        text = self.get_input()
        if not text.lstrip().startswith("/"):
            self.hide_slash_menu()
            return
        items = self.controller.get_slash_completions(text)
        if not items:
            self.hide_slash_menu()
            return
        self._slash_items = list(items)
        self._slash_index = 0
        self._slash_navigated = False
        self._render_slash_rows()
        if not self._slash_visible:
            self._slash_frame.pack(fill="x", padx=14, pady=(0, 8), after=self.body)
            self._slash_visible = True
        self._adjust_height()

    def _apply_slash_completion(self, idx: int) -> None:
        if not (0 <= idx < len(self._slash_items)):
            return
        item = self._slash_items[idx]
        self.set_input(item.insert_text)
        if hasattr(self.entry, "icursor"):
            self.entry.icursor("end")
        self.entry.focus_set()
        self._refresh_slash_menu()

    def _on_slash_click(self, idx: int):
        self._apply_slash_completion(idx)
        return "break"

    def _on_slash_tab(self, _=None):
        if self._slash_visible and self._slash_items:
            self._apply_slash_completion(self._slash_index)
            return "break"
        return None

    def _on_slash_escape(self, _=None):
        if self._slash_visible:
            self.hide_slash_menu()
            return "break"
        return None

    def _on_entry_key(self, event=None) -> None:
        keysym = getattr(event, "keysym", "") if event is not None else ""
        if keysym in (
            "Return", "KP_Enter", "Up", "Down", "Escape", "Tab",
            "Shift_L", "Shift_R", "Control_L", "Control_R", "Alt_L", "Alt_R",
        ):
            return
        if self._chip_buttons and self.get_input().strip():
            self.clear_followup_chips()
        self._refresh_slash_menu()

    def focus_input(self):
        self.root.focus_force()
        self.entry.focus_set()
        if self._placeholder_on:
            self._hide_placeholder()

    def open_settings(self):
        SettingsDialog(self)

    def after(self, ms, fn):
        return self.root.after(ms, fn)

    # ---------------------------------------------------------- 内部
    def _on_send(self, _=None):
        # Enter 规则：
        # 1) 若下拉可见且用户用 Up/Down 主动选中了某项，或当前输入是不完整前缀（如 "/"、"/st"、"/style w"），先应用高亮补全；
        # 2) 若当前输入已是完整可执行命令（如 "/help"、"/lint"、"/history"、"/style Wiley"），直接收起下拉并执行。
        if self._slash_visible and self._slash_items:
            cur = self.get_input().strip()
            sel = self._slash_items[self._slash_index]
            default_st = getattr(self.controller, "style", "ACS 1996") if self.controller else "ACS 1996"
            parsed = parse_slash_command(cur, default_style=default_st)
            is_incomplete = cur == "/" or (
                parsed is not None
                and parsed.kind == "error"
                and sel.insert_text.strip().lower() != cur.lower()
            )
            if self._slash_navigated or is_incomplete:
                self._apply_slash_completion(self._slash_index)
                return "break"
        self.hide_slash_menu()
        if self.controller:
            self.controller.submit()
        return None

    def _tick(self):
        if self.controller:
            self.controller.pump()
        self.root.after(80, self._tick)

    def _show_placeholder(self):
        if not self.entry.get():
            self._placeholder_on = True
            self.entry.insert(0, PLACEHOLDER)
            self.entry.configure(fg=MUTED)

    def _hide_placeholder(self):
        if self._placeholder_on:
            self.entry.delete(0, "end")
            self.entry.configure(fg=FG)
            self._placeholder_on = False

    def _focus_in(self, _=None):
        self._hide_placeholder()

    def _focus_out(self, _=None):
        if not self.entry.get():
            self._show_placeholder()

    def toggle_collapse(self):
        self.collapsed = not self.collapsed
        if self.collapsed:
            self.hide_slash_menu()
            self.body.pack_forget()
            self.msg.pack_forget()
            self._chip_frame.pack_forget()
        else:
            self.body.pack(fill="x", padx=14, pady=(8, 12))
            self.show_message(*self._last_message)
            if self._chip_buttons:
                self._chip_frame.pack(fill="x", padx=14, pady=(0, 10))
        self._adjust_height()

    def toggle_expand(self):
        self.expanded = not self.expanded
        self.show_message(*self._last_message)

    def open_menu(self):
        m = tk.Menu(self.root, tearoff=0)
        m.add_command(label="读取当前选区", command=self._on_read_selection)
        m.add_command(label="复制 SI 汇总表 / 最近消息", command=self._on_copy_last_report)
        m.add_command(label="撤销上一步 (Ctrl+Z)", command=self._on_undo)
        m.add_command(label="重做下一步 (Ctrl+Y)", command=self._on_redo)
        if self.controller and (self.controller.undo_stack or self.controller.redo_stack):
            u_cnt = len(self.controller.undo_stack)
            r_cnt = len(self.controller.redo_stack)
            m.add_command(label=f"查看操作历史 (撤销 {u_cnt} / 重做 {r_cnt})", command=self._on_show_history)
        if self.controller is not None:
            active_prof = getattr(self.controller, "active_profile", "")
            for prof_name in self.controller.list_profiles():
                mark = " ✓" if prof_name == active_prof else ""
                m.add_command(
                    label=f"配置：{prof_name}{mark}",
                    command=lambda n=prof_name: self._on_switch_profile(n),
                )
            toggle_lbl = "关闭保密离线模式" if getattr(self.controller, "confidential_mode", False) else "开启保密离线模式"
            m.add_command(label=toggle_lbl, command=self._on_toggle_confidential)
        m.add_command(label="设置…", command=self.open_settings)
        m.add_command(label="打开输出文件夹", command=self._open_output)
        m.add_command(label="退出", command=self.quit)
        x, y = self.menu_btn.winfo_rootx(), self.menu_btn.winfo_rooty() + 22
        m.tk_popup(x, y)

    def _on_switch_profile(self, name: str):
        if self.controller:
            self.controller.switch_profile(name)

    def _on_toggle_confidential(self):
        if self.controller:
            self.controller.set_confidential_mode(not getattr(self.controller, "confidential_mode", False))

    def _on_undo(self):
        if self.controller:
            self.controller.undo()

    def _on_redo(self):
        if self.controller:
            self.controller.redo()

    def _on_ctrl_z(self, _=None):
        if not self.get_input().strip():
            self._on_undo()
            return "break"
        return None

    def _on_ctrl_redo(self, _=None):
        if not self.get_input().strip():
            self._on_redo()
            return "break"
        return None

    def _on_show_history(self):
        if self.controller:
            self.controller.show_history()

    def _on_ctrl_history(self, _=None):
        if not self.get_input().strip():
            self._on_show_history()
            return "break"
        return None

    def _on_read_selection(self):
        if self.controller:
            self.controller.read_selection()
        else:
            self.show_message("尚未连接 ChemDraw 或未就绪。", "info")

    def _on_copy_last_report(self):
        table = getattr(self.controller, "last_markdown_table", "") if self.controller else ""
        text = table or self._last_message[0]
        if not text:
            self.show_message("暂无可复制的 SI 汇总表或消息。", "info")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.show_message("已复制到剪贴板。", "info")

    def _on_history_up(self, _=None):
        if self._slash_visible and self._slash_items:
            self._slash_index = (self._slash_index - 1) % len(self._slash_items)
            self._slash_navigated = True
            self._render_slash_rows()
            return "break"
        if self.controller:
            prev = self.controller.history_prev()
            if prev is not None:
                self._hide_placeholder()
                self.entry.delete(0, "end")
                self.entry.insert(0, prev)
        return None

    def _on_history_down(self, _=None):
        if self._slash_visible and self._slash_items:
            self._slash_index = (self._slash_index + 1) % len(self._slash_items)
            self._slash_navigated = True
            self._render_slash_rows()
            return "break"
        if self.controller:
            nxt = self.controller.history_next()
            if nxt is not None:
                self._hide_placeholder()
                self.entry.delete(0, "end")
                self.entry.insert(0, nxt)
        return None

    def _open_output(self):
        from ..runner import default_out_dir
        d = (self.controller.cfg.get("out_dir") if self.controller else None) or default_out_dir()
        try:
            os.makedirs(d, exist_ok=True)
            os.startfile(d)                            # noqa: S606  仅 Windows
        except (AttributeError, OSError):
            self.show_message(f"输出文件夹：{d}", "info")

    def quit(self):
        self.root.destroy()

    def _drag_start(self, e):
        self._dx, self._dy = e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y()

    def _drag_move(self, e):
        self.root.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")

    def _place_window(self):
        """贴在 ChemDraw 窗口的右上角（和视频里一样）；找不到就放在屏幕右上角。"""
        r = self.root
        r.update_idletasks()
        hw = winutil.find_chemdraw_window()
        if hw:
            rect = hw[1]
            x, y = int(rect.right - W - 24), int(rect.top + 78)
        else:
            x, y = r.winfo_screenwidth() - W - 24, 80
        r.geometry(f"{W}x{r.winfo_reqheight()}+{max(0, x)}+{max(0, y)}")

    def _round_corners(self):
        if not sys.platform.startswith("win"):
            return
        try:
            import ctypes
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            pref = ctypes.c_int(2)                     # DWMWCP_ROUND（Windows 11）
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(pref), ctypes.sizeof(pref))
        except Exception:                              # noqa: BLE001  装饰性的，失败就算了
            pass


def main():
    from ..runner import Runner
    cfg = load_config()
    panel = Panel()
    controller = PanelController(panel, cfg, save_cfg=save_config,
                                 runner_factory=lambda c, emit: Runner(c, save_cfg=save_config, emit=emit))
    panel.bind_controller(controller)
    panel.focus_input()
    panel.root.mainloop()
