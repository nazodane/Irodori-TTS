#!/usr/bin/python3
import gi
gi.require_version("Gtk", "4.0")
from gi.repository import Gtk, Gio
import speechd


class ReaderWindow(Gtk.ApplicationWindow):
    def __init__(self, app):
        super().__init__(application=app, title="Speech Dispatcher Reader")
        self.set_default_size(700, 540)
        self.client = None
        self.modules = []
        self.voices = []

        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        root.set_margin_top(18)
        root.set_margin_bottom(18)
        root.set_margin_start(18)
        root.set_margin_end(18)
        self.set_child(root)

        title = Gtk.Label(label="Speech Dispatcher Reader")
        title.add_css_class("title-2")
        title.set_xalign(0)
        root.append(title)

        label = Gtk.Label(label="読み上げる文章")
        label.set_xalign(0)
        root.append(label)

        self.text_view = Gtk.TextView()
        self.text_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self.text_view.get_buffer().set_text(
            "こんにちは。Ubuntu 26.04 の Speech Dispatcher 読み上げテストです。"
        )
        scroll = Gtk.ScrolledWindow()
        scroll.set_vexpand(True)
        scroll.set_min_content_height(180)
        scroll.set_child(self.text_view)
        root.append(scroll)

        grid = Gtk.Grid(column_spacing=12, row_spacing=10)
        root.append(grid)

        grid.attach(Gtk.Label(label="出力モジュール", xalign=0), 0, 0, 1, 1)
        self.module_dropdown = Gtk.DropDown.new_from_strings(["取得中…"])
        self.module_dropdown.set_hexpand(True)
        grid.attach(self.module_dropdown, 1, 0, 1, 1)

        grid.attach(Gtk.Label(label="日本語音声", xalign=0), 0, 1, 1, 1)
        self.voice_dropdown = Gtk.DropDown.new_from_strings(["既定音声"])
        self.voice_dropdown.set_hexpand(True)
        grid.attach(self.voice_dropdown, 1, 1, 1, 1)

        grid.attach(Gtk.Label(label="読み上げ速度", xalign=0), 0, 2, 1, 1)
        self.rate_scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, -100, 100, 5)
        self.rate_scale.set_value(0)
        self.rate_scale.set_digits(0)
        self.rate_scale.set_hexpand(True)
        grid.attach(self.rate_scale, 1, 2, 1, 1)

        actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        root.append(actions)

        speak = Gtk.Button(label="▶ 読み上げ")
        speak.add_css_class("suggested-action")
        speak.connect("clicked", self.on_speak)
        actions.append(speak)

        stop = Gtk.Button(label="■ 停止")
        stop.connect("clicked", self.on_stop)
        actions.append(stop)

        refresh = Gtk.Button(label="↻ 再接続・再取得")
        refresh.connect("clicked", self.on_refresh)
        actions.append(refresh)

        self.status = Gtk.Label(label="Speech Dispatcher に接続しています…")
        self.status.set_xalign(0)
        self.status.set_wrap(True)
        root.append(self.status)

        self.module_dropdown.connect("notify::selected", self.on_module_changed)
        self.connect("close-request", self.on_close)
        self.connect_dispatcher()

    def connect_dispatcher(self):
        try:
            if self.client:
                try:
                    self.client.close()
                except Exception:
                    pass
            self.client = speechd.SSIPClient("gtk4-speech-reader")
            self.modules = list(self.client.list_output_modules())
            if not self.modules:
                self.module_dropdown.set_model(Gtk.StringList.new(["モジュールなし"]))
                self.status.set_text(
                    "接続できましたが出力モジュールがありません。"
                    "Speech Dispatcherのモジュール設定を確認してください。"
                )
                return

            self.module_dropdown.set_model(Gtk.StringList.new(self.modules))
            current = self.client.get_output_module()
            self.module_dropdown.set_selected(
                self.modules.index(current) if current in self.modules else 0
            )
            self.status.set_text("Speech Dispatcher に接続しました。")
            self.refresh_voices()
        except Exception as exc:
            self.status.set_text(
                f"接続エラー: {exc}\n"
                "speech-dispatcher が起動しているか確認してください。"
            )

    def on_refresh(self, _button):
        self.connect_dispatcher()

    def on_module_changed(self, dropdown, _pspec):
        if not self.client or not self.modules:
            return
        index = dropdown.get_selected()
        if index >= len(self.modules):
            return
        try:
            self.client.set_output_module(self.modules[index])
            self.refresh_voices()
            self.status.set_text("出力モジュール: " + self.modules[index])
        except Exception as exc:
            self.status.set_text("モジュール切替エラー: " + str(exc))

    def refresh_voices(self):
        self.voices = []
        try:
            self.client.set_language("ja")
            self.voices = list(self.client.list_synthesis_voices("ja"))
        except Exception:
            pass

        labels = ["既定音声"]
        for voice in self.voices:
            # python3-speechd returns voice tuples: name, language, variant.
            name, language, variant = (list(voice) + ["", "", ""])[:3]
            detail = " / ".join(x for x in (language, variant) if x)
            labels.append(name + (f" ({detail})" if detail else ""))
        self.voice_dropdown.set_model(Gtk.StringList.new(labels))
        self.voice_dropdown.set_selected(0)

    def on_speak(self, _button):
        if not self.client:
            self.status.set_text("Speech Dispatcher に接続されていません。")
            return
        start, end = self.text_view.get_buffer().get_bounds()
        text = self.text_view.get_buffer().get_text(start, end, True).strip()
        if not text:
            self.status.set_text("読み上げる文章を入力してください。")
            return
        try:
            module_index = self.module_dropdown.get_selected()
            if module_index < len(self.modules):
                self.client.set_output_module(self.modules[module_index])
            self.client.set_language("ja")

            voice_index = self.voice_dropdown.get_selected()
            if 0 < voice_index <= len(self.voices):
                voice = self.voices[voice_index - 1]
                self.client.set_synthesis_voice(voice[0])

            self.client.set_rate(int(self.rate_scale.get_value()))
            self.client.speak(text)
            self.status.set_text("読み上げをSpeech Dispatcherに送信しました。")
        except Exception as exc:
            self.status.set_text("読み上げエラー: " + str(exc))

    def on_stop(self, _button):
        if self.client:
            try:
                self.client.cancel()
                self.status.set_text("停止要求を送信しました。")
            except Exception as exc:
                self.status.set_text("停止エラー: " + str(exc))

    def on_close(self, _window):
        if self.client:
            try:
                self.client.close()
            except Exception:
                pass
            self.client = None
        return False


class ReaderApp(Gtk.Application):
    def __init__(self):
        super().__init__(
            application_id="org.example.SpeechDispatcherReader",
            flags=Gio.ApplicationFlags.DEFAULT_FLAGS,
        )

    def do_activate(self):
        window = self.props.active_window
        if window is None:
            window = ReaderWindow(self)
        window.present()


if __name__ == "__main__":
    ReaderApp().run()
