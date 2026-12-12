"""The NMU Assistant window. All slow work runs on one background thread."""
import queue
import threading
import tkinter as tk
from tkinter import font as tkfont

import customtkinter as ctk

from .assistant import DATASET, GROQ, NOTICE, WELCOME, build_assistant
from .config import load_settings
from .llm import reply_language

# Each colour is (light mode, dark mode).
BACKGROUND = ("#F3F5F9", "#12161F")
PANEL = ("#FFFFFF", "#1A202C")
BORDER = ("#DDE2EB", "#2C3547")
TEXT = ("#1B2433", "#E8ECF4")
MUTED = ("#5D687B", "#9AA6BA")
ACCENT = ("#1F5FBF", "#2F6FD0")
ACCENT_HOVER = ("#184C9A", "#3E7EDF")
GREEN = ("#1B7F4B", "#4CC38A")
PURPLE = ("#6B3FB5", "#B79AF0")
AMBER = ("#A15C00", "#F0B45A")
SOURCE_COLOURS = {DATASET: GREEN, GROQ: PURPLE, NOTICE: AMBER}

FONT = "Segoe UI"  # the default font has no Arabic letters
TEXT_SIZE = 14

STARTER_QUESTIONS = {
    "Location": "Where is the university located?",
    "Colleges": "What are the colleges in the university?",
    "Computer Science fees": "What are the tuition fees for the Computer Science program?",
    "Scholarships": "What are the scholarships provided by the university to students?",
}


def right_to_left(text, font, width):
    """Wrap Arabic text to a pixel width and mark every line as right-to-left.

    Tk draws each line left-to-right unless told otherwise, which scrambles the order
    of words, numbers and punctuation. Its own wrapping would lose the marks.
    """
    lines = []
    for paragraph in text.splitlines():
        line = ""
        for word in paragraph.split():
            longer = f"{line} {word}".strip()
            if line and font.measure(longer) > width:
                lines.append(line)
                line = word
            else:
                line = longer
        lines.append(line)
    return "\n".join(f"\u202b{line}\u202c" if line else "" for line in lines)


class ChatWindow(ctk.CTk):
    def __init__(self, assistant):
        ctk.ThemeManager.theme["CTkFont"]["family"] = FONT
        super().__init__(fg_color=BACKGROUND)
        self.assistant = assistant
        self.jobs = queue.Queue()
        self.results = queue.Queue()
        self.chat_number = 0  # replies to a cleared chat are dropped
        self.waiting = False
        self.labels = []
        self.thinking = None

        self.title("NMU Assistant")
        self.geometry("620x720")
        self.minsize(440, 520)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self._build_header()
        self._build_chat()
        self._build_input()
        self.start_new_chat()

        threading.Thread(target=self._work, daemon=True).start()
        self.after(100, self._show_results)
        self.after(200, self.entry.focus_set)

    # ---------------------------------------------------------------- layout
    def _build_header(self):
        header = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=0)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header, text="NMU Assistant", text_color=TEXT, font=ctk.CTkFont(size=19, weight="bold")
        ).grid(row=0, column=0, sticky="w", padx=18, pady=(12, 0))
        self.status = ctk.CTkLabel(header, text="", font=ctk.CTkFont(size=12), height=18)
        self.status.grid(row=1, column=0, sticky="w", padx=18, pady=(0, 12))
        self._set_status("Getting ready...", AMBER)

        quiet = dict(
            fg_color="transparent", border_width=1, border_color=BORDER,
            text_color=TEXT, hover_color=BORDER, height=32,
        )
        self.theme_button = ctk.CTkButton(header, width=96, command=self._switch_theme, **quiet)
        self.theme_button.grid(row=0, column=1, rowspan=2, padx=(0, 8))
        self._name_theme_button()
        ctk.CTkButton(header, text="New chat", width=86, command=self.start_new_chat, **quiet).grid(
            row=0, column=2, rowspan=2, padx=(0, 16)
        )

    def _build_chat(self):
        self.chat = ctk.CTkScrollableFrame(self, fg_color=BACKGROUND, corner_radius=0)
        self.chat.grid(row=1, column=0, sticky="nsew")
        self.chat.grid_columnconfigure(0, weight=1)
        self.chat.bind("<Configure>", self._fit_text, add="+")

    def _build_input(self):
        bar = ctk.CTkFrame(self, fg_color=PANEL, corner_radius=0)
        bar.grid(row=2, column=0, sticky="ew")
        bar.grid_columnconfigure(0, weight=1)
        self.entry = ctk.CTkEntry(
            bar, placeholder_text="Ask about NMU...", height=42, corner_radius=10,
            fg_color=BACKGROUND, border_color=BORDER, text_color=TEXT,
            placeholder_text_color=MUTED, font=ctk.CTkFont(size=14),
        )
        self.entry.grid(row=0, column=0, sticky="ew", padx=(16, 10), pady=14)
        self.entry.bind("<Return>", lambda event: self.send_message())
        self.send_button = ctk.CTkButton(
            bar, text="Send", width=84, height=42, corner_radius=10, command=self.send_message,
            fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color="#FFFFFF",
            text_color_disabled="#D5DEEE", font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.send_button.grid(row=0, column=1, padx=(0, 16))

    # -------------------------------------------------------------- messages
    def start_new_chat(self):
        self.chat_number += 1
        self.labels = []
        self.thinking = None
        for child in self.chat.winfo_children():
            child.destroy()
        self._set_waiting(False)
        self._add_message(WELCOME)
        self._add_choices(STARTER_QUESTIONS)

    def send_message(self, text=None):
        question = (self.entry.get() if text is None else text).strip()
        if not question or self.waiting:
            return
        if text is None:
            self.entry.delete(0, tk.END)
        self._add_message(question, mine=True)
        self.thinking = self._add_message("Looking that up...")
        self._set_waiting(True)
        self.jobs.put((self.chat_number, question))

    def _add_message(self, text, mine=False, source="", matched=""):
        side = "e" if mine else "w"
        row = ctk.CTkFrame(self.chat, fg_color="transparent")
        row.grid(sticky="ew", padx=8, pady=(8, 0))
        row.grid_columnconfigure(0, weight=1)
        bubble = ctk.CTkFrame(
            row, corner_radius=12, fg_color=ACCENT if mine else PANEL,
            border_width=0 if mine else 1, border_color=BORDER,
        )
        bubble.grid(row=0, column=0, sticky=side)
        arabic = reply_language(text) == "Arabic"
        label = ctk.CTkLabel(
            bubble, text=self._arrange(text) if arabic else text,
            justify="right" if arabic else "left", anchor="e" if arabic else "w", font=ctk.CTkFont(size=TEXT_SIZE),
            text_color="#FFFFFF" if mine else TEXT, wraplength=self._text_width(),
        )
        label.grid(row=0, column=0, sticky="w", padx=14, pady=10)
        label.arabic_text = text if arabic else None
        self.labels.append(label)

        if source:
            footer = ctk.CTkFrame(row, fg_color="transparent")
            footer.grid(row=1, column=0, sticky="w", padx=6, pady=(2, 0))
            footer.grid_columnconfigure(2, weight=1)
            ctk.CTkLabel(
                footer, text=source, text_color=SOURCE_COLOURS[source], height=20,
                font=ctk.CTkFont(size=12, weight="bold"),
            ).grid(row=0, column=0, sticky="w")
            if source != NOTICE:
                copy = ctk.CTkButton(
                    footer, text="Copy", width=44, height=20, fg_color="transparent",
                    hover_color=BORDER, text_color=MUTED, font=ctk.CTkFont(size=12),
                )
                copy.configure(command=lambda: self._copy(text, copy))
                copy.grid(row=0, column=1, sticky="w", padx=(6, 0))
            if matched:
                note = ctk.CTkLabel(
                    footer, text=f"Answer to: {matched}", text_color=MUTED, justify="left",
                    font=ctk.CTkFont(size=12), height=18, wraplength=self._text_width(),
                )
                note.grid(row=1, column=0, columnspan=3, sticky="w")
                self.labels.append(note)
        self._scroll_down()
        return row

    def _add_choices(self, choices):
        """Show questions the user can click. Maps button text to question."""
        box = ctk.CTkFrame(self.chat, fg_color="transparent")
        box.grid(sticky="w", padx=8, pady=(8, 0))
        for number, (name, question) in enumerate(choices.items()):
            button = ctk.CTkButton(
                box, text=name, height=32, corner_radius=16, fg_color="transparent",
                border_width=1, border_color=ACCENT, text_color=TEXT, hover_color=BORDER,
                command=lambda q=question: self.send_message(q),
            )
            button.grid(row=number // 2, column=number % 2, sticky="w", padx=(0, 8), pady=(0, 8))
            if any(len(text) > 30 for text in choices):  # full questions: one per line, wrapped
                button.grid(row=number, column=0)
                button._text_label.configure(wraplength=button._apply_widget_scaling(self._text_width()), justify="left")
        self._scroll_down()

    # ------------------------------------------------------- background work
    def _work(self):
        """Background thread. Talks to the window only through self.results."""
        try:
            self.assistant.prepare()
            self.results.put(("ready", None, None))
        except Exception as error:
            self.results.put(("offline", None, str(error)))
        while True:
            chat_number, question = self.jobs.get()
            try:
                self.results.put(("reply", chat_number, self.assistant.ask(question)))
            except Exception as error:
                self.results.put(("failed", chat_number, str(error)))

    def _show_results(self):
        while not self.results.empty():
            kind, chat_number, value = self.results.get()
            if kind == "ready":
                self._set_status("Connected", GREEN)
            elif kind == "offline":
                self._set_status(value, AMBER)
            elif chat_number == self.chat_number:
                self._show_reply(kind, value)
        self.after(100, self._show_results)

    def _show_reply(self, kind, value):
        self.thinking.destroy()
        self.thinking = None
        self._set_waiting(False)
        if kind == "failed":
            self._add_message(f"Something went wrong: {value}", source=NOTICE)
            return
        self._add_message(value.text, source=value.source, matched=value.matched)
        if value.suggestions:
            self._add_choices({question: question for question in value.suggestions})
        if self.assistant.ready:
            self._set_status("Connected", GREEN)
        elif value.source == NOTICE:
            self._set_status("Database unavailable", AMBER)

    # --------------------------------------------------------------- helpers
    def _set_status(self, text, colour):
        self.status.configure(text=f"●  {text}", text_color=colour)

    def _set_waiting(self, waiting):
        self.waiting = waiting
        self.send_button.configure(state="disabled" if waiting else "normal")

    def _text_width(self):
        scale = ctk.ScalingTracker.get_widget_scaling(self)
        return max(260, int(self.winfo_width() / scale * 0.72)) if self.winfo_width() > 1 else 440

    def _arrange(self, text):
        scale = ctk.ScalingTracker.get_widget_scaling(self)
        font = tkfont.Font(self, family=FONT, size=-round(TEXT_SIZE * scale))
        return right_to_left(text, font, self._text_width() * scale - 12)

    def _fit_text(self, event=None):
        width = self._text_width()
        self.labels = [label for label in self.labels if label.winfo_exists()]
        for label in self.labels:
            if label.cget("wraplength") != width:
                label.configure(wraplength=width)
                if getattr(label, "arabic_text", None):
                    label.configure(text=self._arrange(label.arabic_text))

    def _scroll_down(self):
        def scroll():
            self.update_idletasks()
            self.chat._parent_canvas.yview_moveto(1.0)

        self.after(30, scroll)

    def _copy(self, text, button):
        self.clipboard_clear()
        self.clipboard_append(text)
        button.configure(text="Copied")
        self.after(1500, lambda: button.winfo_exists() and button.configure(text="Copy"))

    def _switch_theme(self):
        ctk.set_appearance_mode("light" if ctk.get_appearance_mode() == "Dark" else "dark")
        self._name_theme_button()

    def _name_theme_button(self):
        dark = ctk.get_appearance_mode() == "Dark"
        self.theme_button.configure(text="Light mode" if dark else "Dark mode")


def main():
    ctk.set_appearance_mode("system")
    ChatWindow(build_assistant(load_settings())).mainloop()


if __name__ == "__main__":
    main()
