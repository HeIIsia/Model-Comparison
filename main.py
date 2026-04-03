import os
import io
import base64
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.scrolledtext import ScrolledText

import requests
from dotenv import load_dotenv
from PIL import Image, ImageTk
from openai import OpenAI


# ----------------------------
# Setup
# ----------------------------
load_dotenv("keys.env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
XAI_API_KEY = os.getenv("XAI_API_KEY")

OPENAI_MODELS = [
    "gpt-image-1.5",
    "gpt-image-1",
    "gpt-image-1-mini",
]

XAI_MODEL = "grok-imagine-image"
XAI_ASPECT_RATIOS = ["1:1", "16:9", "9:16", "4:3", "3:4", "auto"]


# ----------------------------
# API helpers
# ----------------------------
def make_openai_client() -> OpenAI:
    return OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))


def make_xai_client() -> OpenAI:
    return OpenAI(
        api_key=XAI_API_KEY,
        base_url="https://api.x.ai/v1",
    )


def image_bytes_from_response_item(item) -> bytes:
    """
    Accept either:
    - b64_json image data
    - a temporary image URL
    """
    b64_json = getattr(item, "b64_json", None)
    if b64_json:
        return base64.b64decode(b64_json)

    url = getattr(item, "url", None)
    if url:
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        return r.content

    if hasattr(item, "model_dump"):
        data = item.model_dump()
        if data.get("b64_json"):
            return base64.b64decode(data["b64_json"])
        if data.get("url"):
            r = requests.get(data["url"], timeout=120)
            r.raise_for_status()
            return r.content

    raise ValueError("No image data found in the response.")


def generate_openai_image(prompt_text: str, model_name: str) -> bytes:
    client = make_openai_client()
    result = client.images.generate(
        model=model_name,
        prompt=prompt_text,
        size="1024x1024",
    )
    return image_bytes_from_response_item(result.data[0])


def generate_xai_image(prompt_text: str, aspect_ratio: str) -> bytes:
    client = make_xai_client()
    result = client.images.generate(
        model=XAI_MODEL,
        prompt=prompt_text,
        n=1,
        extra_body={"aspect_ratio": aspect_ratio},
    )
    return image_bytes_from_response_item(result.data[0])


# ----------------------------
# Tkinter app
# ----------------------------
class ImageCompareApp(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("GPT vs Grok Image Prototype")
        self.geometry("1300x820")
        self.minsize(1100, 720)

        self.openai_photo = None
        self.xai_photo = None
        self.openai_raw = None
        self.xai_raw = None

        self.configure(bg="#ececec")

        self._build_ui()
        self.bind("<Configure>", self._on_resize)

    def _build_ui(self):
        # Top controls
        top = ttk.Frame(self, padding=12)
        top.pack(fill="x")

        ttk.Label(top, text="Prompt:").grid(row=0, column=0, sticky="nw", padx=(0, 8))

        self.prompt_box = ScrolledText(top, height=4, wrap="word")
        self.prompt_box.grid(row=0, column=1, columnspan=5, sticky="nsew")
        self.prompt_box.insert(
            "1.0",
            "A tiny cyberpunk fox sitting in a neon ramen shop, cinematic lighting"
        )

        ttk.Label(top, text="OpenAI model:").grid(row=1, column=0, sticky="w", pady=(10, 0))
        self.openai_model_var = tk.StringVar(value=OPENAI_MODELS[0])
        self.openai_model_combo = ttk.Combobox(
            top,
            textvariable=self.openai_model_var,
            values=OPENAI_MODELS,
            state="readonly",
            width=20,
        )
        self.openai_model_combo.grid(row=1, column=1, sticky="w", pady=(10, 0), padx=(0, 15))

        ttk.Label(top, text="Grok aspect ratio:").grid(row=1, column=2, sticky="w", pady=(10, 0))
        self.aspect_var = tk.StringVar(value="1:1")
        self.aspect_combo = ttk.Combobox(
            top,
            textvariable=self.aspect_var,
            values=XAI_ASPECT_RATIOS,
            state="readonly",
            width=10,
        )
        self.aspect_combo.grid(row=1, column=3, sticky="w", pady=(10, 0), padx=(0, 15))

        self.generate_btn = ttk.Button(top, text="Generate", command=self.start_generation)
        self.generate_btn.grid(row=1, column=4, sticky="w", pady=(10, 0), padx=(0, 8))

        self.clear_btn = ttk.Button(top, text="Clear", command=self.clear_images)
        self.clear_btn.grid(row=1, column=5, sticky="w", pady=(10, 0))

        top.columnconfigure(1, weight=1)

        # Status line
        self.status_var = tk.StringVar(value="Ready.")
        status_frame = ttk.Frame(self, padding=(12, 0, 12, 8))
        status_frame.pack(fill="x")
        ttk.Label(status_frame, textvariable=self.status_var).pack(anchor="w")

        # Image area
        content = ttk.Frame(self, padding=(12, 0, 12, 12))
        content.pack(fill="both", expand=True)

        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)

        self.left_panel = ttk.LabelFrame(content, text="OpenAI GPT Image", padding=10)
        self.left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        self.right_panel = ttk.LabelFrame(content, text="xAI Grok Image", padding=10)
        self.right_panel.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        self.openai_image_label = ttk.Label(self.left_panel, text="No image yet.", anchor="center")
        self.openai_image_label.pack(fill="both", expand=True)

        self.xai_image_label = ttk.Label(self.right_panel, text="No image yet.", anchor="center")
        self.xai_image_label.pack(fill="both", expand=True)

    def clear_images(self):
        self.openai_raw = None
        self.xai_raw = None
        self.openai_photo = None
        self.xai_photo = None

        self.openai_image_label.configure(image="", text="No image yet.")
        self.xai_image_label.configure(image="", text="No image yet.")
        self.status_var.set("Cleared.")

    def start_generation(self):
        prompt_text = self.prompt_box.get("1.0", "end").strip()

        if not prompt_text:
            messagebox.showerror("Missing prompt", "Please enter a prompt.")
            return

        if not OPENAI_API_KEY:
            messagebox.showerror("Missing key", "OPENAI_API_KEY was not found in your .env file.")
            return

        if not XAI_API_KEY:
            messagebox.showerror("Missing key", "XAI_API_KEY was not found in your .env file.")
            return

        self.generate_btn.configure(state="disabled")
        self.status_var.set("Generating images...")

        self.openai_image_label.configure(image="", text="Generating OpenAI image...")
        self.xai_image_label.configure(image="", text="Generating xAI image...")

        thread = threading.Thread(
            target=self._generate_images_worker,
            args=(prompt_text, self.openai_model_var.get(), self.aspect_var.get()),
            daemon=True,
        )
        thread.start()

    def _generate_images_worker(self, prompt_text: str, openai_model: str, aspect_ratio: str):
        openai_result = None
        xai_result = None
        openai_error = None
        xai_error = None

        try:
            openai_result = generate_openai_image(prompt_text, openai_model)
        except Exception as e:
            openai_error = str(e)

        try:
            xai_result = generate_xai_image(prompt_text, aspect_ratio)
        except Exception as e:
            xai_error = str(e)

        self.after(
            0,
            lambda: self._finish_generation(
                openai_result, xai_result, openai_error, xai_error
            )
        )

    def _finish_generation(self, openai_bytes, xai_bytes, openai_error, xai_error):
        self.generate_btn.configure(state="normal")

        messages = []

        if openai_bytes:
            self.openai_raw = openai_bytes
            self._show_image(self.openai_raw, self.openai_image_label, is_openai=True)
            messages.append("OpenAI done")
        else:
            self.openai_image_label.configure(
                image="",
                text=f"OpenAI error:\n{openai_error or 'Unknown error'}"
            )

        if xai_bytes:
            self.xai_raw = xai_bytes
            self._show_image(self.xai_raw, self.xai_image_label, is_openai=False)
            messages.append("xAI done")
        else:
            self.xai_image_label.configure(
                image="",
                text=f"xAI error:\n{xai_error or 'Unknown error'}"
            )

        if messages:
            self.status_var.set(" | ".join(messages))
        else:
            self.status_var.set("Both requests failed.")

    def _show_image(self, raw_bytes: bytes, label: ttk.Label, is_openai: bool):
        try:
            img = Image.open(io.BytesIO(raw_bytes))
            display = self._fit_image_to_label(img, label)

            photo = ImageTk.PhotoImage(display)

            if is_openai:
                self.openai_photo = photo
            else:
                self.xai_photo = photo

            label.configure(image=photo, text="")
        except Exception as e:
            label.configure(image="", text=f"Display error:\n{e}")

    def _fit_image_to_label(self, image: Image.Image, label: ttk.Label) -> Image.Image:
        label.update_idletasks()

        max_w = max(label.winfo_width() - 10, 250)
        max_h = max(label.winfo_height() - 10, 250)

        img = image.copy()
        img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        return img

    def _on_resize(self, _event):
        if self.openai_raw:
            self._show_image(self.openai_raw, self.openai_image_label, is_openai=True)
        if self.xai_raw:
            self._show_image(self.xai_raw, self.xai_image_label, is_openai=False)


if __name__ == "__main__":
    app = ImageCompareApp()
    app.mainloop()
