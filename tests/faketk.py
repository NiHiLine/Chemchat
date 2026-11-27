"""假 tkinter：只实现面板用到的那部分，在没有显示器/没装 tkinter 的环境里把界面逻辑走一遍。"""
import sys
import types


class Widget:
    registry = []

    def __init__(self, master=None, **kw):
        self.master, self.cfg, self.bindings, self.packed, self.text = master, dict(kw), {}, False, kw.get("text", "")
        self._value = ""
        Widget.registry.append(self)

    def configure(self, **kw):
        self.cfg.update(kw)
        if "text" in kw:
            self.text = kw["text"]

    config = configure

    def __getitem__(self, k):
        return self.cfg.get(k)

    def __setitem__(self, k, v):
        self.cfg[k] = v

    def cget(self, k):
        return self.cfg.get(k)

    def bind(self, seq, fn):
        self.bindings[seq] = fn

    def pack(self, **kw):
        self.packed = True

    def pack_forget(self):
        self.packed = False

    def grid(self, **kw):
        self.packed = True

    # Entry
    def get(self):
        return self._value

    def insert(self, i, s):
        self._value = s

    def delete(self, a, b=None):
        self._value = ""

    # Tk / Toplevel
    def title(self, *a): pass
    def overrideredirect(self, *a): pass
    def attributes(self, *a): pass
    def resizable(self, *a): pass
    def geometry(self, g=None):
        if g:
            self.geom = g
    def update_idletasks(self): pass
    def winfo_reqheight(self): return 90
    def winfo_screenwidth(self): return 1920
    def winfo_x(self): return 0
    def winfo_y(self): return 0
    def winfo_rootx(self): return 0
    def winfo_rooty(self): return 0
    def winfo_id(self): return 1
    def focus_force(self): self.focused = True
    def focus_set(self): self.focused = True
    def mainloop(self): pass
    def destroy(self): self.destroyed = True

    def after(self, ms, fn):
        Widget.scheduled = getattr(Widget, "scheduled", []) + [(ms, fn)]

    def invoke(self):
        self.cfg["command"]()


class Var:
    def __init__(self, master=None, value=None):
        self.v = value

    def get(self): return self.v
    def set(self, v): self.v = v


class Menu(Widget):
    def __init__(self, master=None, **kw):
        super().__init__(master, **kw)
        self.items = []

    def add_command(self, label, command):
        self.items.append((label, command))

    def tk_popup(self, x, y): self.popped = (x, y)


def install():
    tk = types.ModuleType("tkinter")
    for n in ("Tk", "Toplevel", "Frame", "Label", "Entry", "Button", "Checkbutton"):
        setattr(tk, n, type(n, (Widget,), {}))
    tk.Menu, tk.StringVar, tk.BooleanVar = Menu, Var, Var
    ttk = types.ModuleType("tkinter.ttk")
    class Combobox(Widget):
        def __init__(self, master=None, **kw):
            super().__init__(master, **kw)
            self._values = kw.get("values", ())
            if "values" not in self.cfg:
                self.cfg["values"] = self._values
        def current(self, *a): return 0
        def set(self, v):
            self._value = v
            tv = self.cfg.get("textvariable")
            if tv and hasattr(tv, "set"):
                tv.set(v)
        def get(self):
            tv = self.cfg.get("textvariable")
            if tv and hasattr(tv, "get"):
                return tv.get()
            return self._value
    ttk.Combobox = Combobox
    tk.ttk = ttk
    sys.modules["tkinter.ttk"] = ttk
    saved = sys.modules.get("tkinter")
    sys.modules["tkinter"] = tk
    return tk, saved


def uninstall(saved):
    sys.modules.pop("tkinter.ttk", None)
    if saved is None:
        sys.modules.pop("tkinter", None)
    else:
        sys.modules["tkinter"] = saved
