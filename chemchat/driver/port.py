"""与 ChemDraw 对话的最小接口。Session 只依赖它，所以可以用假的 COM 对象在没有 ChemDraw 的机器上测试。"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..model import Rect


class ChemDrawError(RuntimeError):
    """与 ChemDraw 对话出错（信息面向用户）。"""


class NotAvailable(ChemDrawError):
    """没有 pywin32 / 没装 ChemDraw / 不是 Windows。"""


class InsertFailed(ChemDrawError):
    """所有插入格式都没有真正插入任何东西（ChemDraw 对错误的格式会静默成功但什么也不做）。"""


@dataclass
class InsertResult:
    atoms_added: int              # 0 = 静默失败（格式不对：ChemDraw 返回成功但什么也没插）
    groups_added: int
    group_index: int | None       # 新插入的组（从 1 起）；没有新组时为 None


class ChemDrawPort(ABC):
    @abstractmethod
    def attach(self) -> str:
        """连接到正在运行的 ChemDraw（没有就启动）。返回描述。"""

    @abstractmethod
    def ensure_document(self) -> str:
        """确保有一个可写的当前文档，返回它的名字。"""

    def new_document(self) -> str:
        """新建并切换到独立空白文档，返回文档名（默认回退 ensure_document）。"""
        return self.ensure_document()

    def close_document(self, *, save: bool = False) -> None:
        """安全关闭当前跟踪的文档（默认 no-op）。"""
        return None

    def export_png(self, path: str, *, dpi: int = 300) -> dict:
        """将当前文档导出为 PNG 文件（默认不支持并抛 ChemDrawError）。"""
        raise ChemDrawError("当前端口不支持 PNG 导出")

    @abstractmethod
    def export_cdxml(self) -> str:
        """当前文档全部内容的 CDXML。"""

    @abstractmethod
    def insert(self, payload: str, mime: str) -> InsertResult:
        """按 MIME 类型插入一段数据，并核对文档里原子数/组数的变化。"""

    @abstractmethod
    def bounds_of(self, group_index: int) -> Rect | None:
        """第 group_index（从 1 起）个组的外框；读不到返回 None。"""

    @abstractmethod
    def move_group(self, group_index: int, dx: float, dy: float) -> None:
        ...

    @abstractmethod
    def open_file(self, path: str) -> None:
        """在 ChemDraw 里打开一个文件（文件模式的兜底）。"""

    def ensure_page_size(self, needed_w: float, needed_h: float) -> tuple[int, int]:
        """根据内容所需的宽高，确保 ChemDraw 文档页面数足够（扩大 NumPagesWide / NumPagesHigh）。返回 (wp, hp)。"""
        return (1, 1)

    def set_poster_mode(self, min_w: float = 0.0, min_h: float = 0.0) -> None:
        """将空文档切换为连续海报画布模式（DrawingSpace=1）并预留呼吸边距，消除灰色分页虚线。"""
        return None

    def restore_snapshot(self, snapshot: str) -> None:
        """恢复到指定 CDXML 快照（撤销生成）。"""
        return None

    def get_selection_cdxml(self) -> str | None:
        """获取当前在 ChemDraw 中选中的内容 CDXML；未选中或不支持返回 None。"""
        return None

    def clear_selection(self) -> None:
        """取消当前文档中的对象选中高亮（避免导出或截图中出现蓝色选框与绿色锚点）。"""
        return None

    def bring_to_front(self) -> None:
        return None

    def reset_connection(self, *, kill_process: bool = False) -> None:
        """重置 COM 连接（重建 STA 工作线程）；kill_process=True 时可终止无响应的 ChemDraw 进程。"""
        return None

    def fast_status(self) -> dict:
        """非阻塞返回连接/工作线程/窗口进程状态快照（严禁触碰 COM 通道）。"""
        return {
            "connected": False,
            "wedged": False,
            "current_op": None,
            "op_elapsed": 0.0,
            "hwnd": None,
            "pid": None,
            "process_alive": None,
            "doc_name": None,
        }

    def close(self) -> None:
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()
