"""Minimal stand-in for streamlit/plotly so page scripts can be executed in tests without the real packages.
It records calls and returns widget defaults. It validates page LOGIC, not real rendering."""
import sys
import types


class StopPage(Exception):
    pass


class _Ctx:
    def __init__(self, fake):
        self._fake = fake

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getattr__(self, name):
        return getattr(self._fake, name)


class _Cache:
    def __call__(self, *a, **k):
        if a and callable(a[0]) and not k:
            return a[0]
        return lambda f: f

    def clear(self):
        pass


class FakeSt:
    def __init__(self, overrides=None):
        self.calls, self.overrides = [], overrides or {}
        self.session_state = {}
        self.cache_resource, self.cache_data = _Cache(), _Cache()

    def _rec(self, name, *a, **k):
        self.calls.append((name, a, k))

    def names(self, name):
        return [c for c in self.calls if c[0] == name]

    def text_of(self, *names):
        out = []
        for n in names or ("title", "header", "subheader", "markdown", "caption", "info", "warning", "error", "success", "write"):
            out += [str(c[1][0]) for c in self.names(n) if c[1]]
        return "\n".join(out)

    @property
    def sidebar(self):
        return _Ctx(self)

    # layout
    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [_Ctx(self) for _ in range(n)]

    def tabs(self, labels):
        self._rec("tabs", labels)
        return [_Ctx(self) for _ in labels]

    def expander(self, *a, **k):
        self._rec("expander", *a)
        return _Ctx(self)

    def spinner(self, *a, **k):
        return _Ctx(self)

    def stop(self):
        raise StopPage()

    def set_page_config(self, **k):
        self._rec("set_page_config", **k)

    # widgets
    def selectbox(self, label, options, index=0, format_func=str, **k):
        self._rec("selectbox", label, options)
        [format_func(o) for o in options]                      # exercise formatters
        return self.overrides.get(label, list(options)[index])

    def date_input(self, label, value=None, **k):
        self._rec("date_input", label, value, **k)
        return self.overrides.get(label, value)

    def button(self, label, **k):
        self._rec("button", label)
        return self.overrides.get(label, False)

    def checkbox(self, label, **k):
        self._rec("checkbox", label)
        return self.overrides.get(label, False)

    def number_input(self, label, min_value=None, max_value=None, value=None, **k):
        self._rec("number_input", label, value)
        return self.overrides.get(label, value)

    def text_input(self, label, value="", **k):
        self._rec("text_input", label, value)
        return self.overrides.get(label, value)

    def multiselect(self, label, options, default=None, **k):
        self._rec("multiselect", label, options)
        return self.overrides.get(label, list(default or []))

    def file_uploader(self, label, **k):
        self._rec("file_uploader", label)
        return self.overrides.get(label)

    def download_button(self, label, data=None, **k):
        self._rec("download_button", label, data, **k)
        return False

    @property
    def secrets(self):
        return {}

    def radio(self, label, options, **k):
        self._rec("radio", label, options)
        return self.overrides.get(label, options[0])

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: self._rec(name, *a, **k)


class _Fig:
    def __init__(self, *a, **k):
        pass

    def update_layout(self, *a, **k):
        return self

    def add_trace(self, *a, **k):
        return self


def install(fake: FakeSt):
    sys.modules["streamlit"] = fake
    px = types.ModuleType("plotly.express")
    for fn in ("imshow", "bar", "line", "scatter", "histogram"):
        setattr(px, fn, lambda *a, **k: _Fig())
    go = types.ModuleType("plotly.graph_objects"); go.Figure = _Fig; go.Bar = lambda *a, **k: None; go.Scatter = lambda *a, **k: None
    pl = types.ModuleType("plotly"); pl.express, pl.graph_objects = px, go
    sys.modules.update({"plotly": pl, "plotly.express": px, "plotly.graph_objects": go})
    for m in [m for m in sys.modules if m.startswith("src.ui.common")]:
        del sys.modules[m]
    pkg = sys.modules.get("src.ui")                      # `from src.ui import common` would otherwise reuse the stale attribute
    if pkg is not None and hasattr(pkg, "common"):
        delattr(pkg, "common")
