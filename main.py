import os
import io
import base64
import mimetypes
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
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

OPENAI_IMAGE_MODELS = [
    "gpt-image-1.5",
    "gpt-image-1",
    "gpt-image-1-mini",
]

# Image -> text
OPENAI_VISION_MODEL = "gpt-4.1-mini"
XAI_VISION_MODEL = "grok-4.20-reasoning"

# Text -> image
XAI_IMAGE_MODEL = "grok-imagine-image"
XAI_ASPECT_RATIOS = ["1:1", "16:9", "9:16", "4:3", "3:4", "auto"]

ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
MAX_IMAGE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MiB


# ----------------------------
# API helpers
# ----------------------------
def make_openai_client() -> OpenAI:
    return OpenAI(api_key=OPENAI_API_KEY)


def make_xai_client() -> OpenAI:
    return OpenAI(
        api_key=XAI_API_KEY,
        base_url="https://api.x.ai/v1",
        timeout=300.0,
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
        model=XAI_IMAGE_MODEL,
        prompt=prompt_text,
        n=1,
        extra_body={"aspect_ratio": aspect_ratio},
    )
    return image_bytes_from_response_item(result.data[0])


def file_to_data_url(file_path: str) -> str:
    mime_type, _ = mimetypes.guess_type(file_path)

    if mime_type not in ("image/png", "image/jpeg"):
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".png":
            mime_type = "image/png"
        elif ext in (".jpg", ".jpeg"):
            mime_type = "image/jpeg"
        else:
            raise ValueError("Only PNG and JPG/JPEG images are supported.")

    with open(file_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    return f"data:{mime_type};base64,{encoded}"


def describe_openai_image(file_path: str) -> str:
    client = make_openai_client()
    image_data_url = file_to_data_url(file_path)

    response = client.responses.create(
        model=OPENAI_VISION_MODEL,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "Describe this image clearly and specifically. "
                            "Mention the main subject, setting, colors, style, "
                            "and notable details."
                        ),
                    },
                    {
                        "type": "input_image",
                        "image_url": image_data_url,
                        "detail": "high",
                    },
                ],
            }
        ],
    )
    return (response.output_text or "").strip()


def describe_xai_image(file_path: str) -> str:
    client = make_xai_client()
    image_data_url = file_to_data_url(file_path)

    response = client.responses.create(
        model=XAI_VISION_MODEL,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": image_data_url,
                        "detail": "high",
                    },
                    {
                        "type": "input_text",
                        "text": (
                            "Describe this image clearly and specifically. "
                            "Mention the main subject, setting, colors, style, "
                            "and notable details."
                        ),
                    },
                ],
            }
        ],
    )
    return (response.output_text or "").strip()


# ----------------------------
# Tkinter app
# ----------------------------
class ImageCompareApp(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("GPT vs Grok Image Prototype")
        self.geometry("1380x980")
        self.minsize(1160, 760)

        self.openai_photo = None
        self.xai_photo = None
        self.source_photo = None

        self.openai_raw = None
        self.xai_raw = None
        self.selected_image_path = None

        self.configure(bg="#ececec")

        self._build_ui()
        self._update_mode_ui()
        self.bind("<Configure>", self._on_resize)

    def _build_ui(self):
        # ---------------- Top controls ----------------
        top = ttk.Frame(self, padding=12)
        top.pack(fill="x")

        ttk.Label(top, text="Mode:").grid(row=0, column=0, sticky="w", padx=(0, 8))

        self.mode_var = tk.StringVar(value="text_to_image")

        ttk.Radiobutton(
            top,
            text="Text → Image",
            variable=self.mode_var,
            value="text_to_image",
            command=self._update_mode_ui,
        ).grid(row=0, column=1, sticky="w")

        ttk.Radiobutton(
            top,
            text="Image → Text",
            variable=self.mode_var,
            value="image_to_text",
            command=self._update_mode_ui,
        ).grid(row=0, column=2, sticky="w", padx=(12, 0))

        # Prompt row
        self.prompt_label = ttk.Label(top, text="Prompt:")
        self.prompt_label.grid(row=1, column=0, sticky="nw", pady=(12, 0), padx=(0, 8))

        self.prompt_box = ScrolledText(top, height=4, wrap="word")
        self.prompt_box.grid(row=1, column=1, columnspan=6, sticky="nsew", pady=(12, 0))
        self.prompt_box.insert(
            "1.0",
            "A tiny cyberpunk fox sitting in a neon ramen shop, cinematic lighting"
        )

        # Image input row
        self.image_input_label = ttk.Label(top, text="Image:")
        self.image_input_label.grid(row=2, column=0, sticky="w", pady=(12, 0), padx=(0, 8))

        self.browse_btn = ttk.Button(top, text="Choose Image", command=self.choose_image)
        self.browse_btn.grid(row=2, column=1, sticky="w", pady=(12, 0))

        self.image_path_var = tk.StringVar(value="No file selected.")
        self.image_path_label = ttk.Label(
            top,
            textvariable=self.image_path_var,
            anchor="w",
        )
        self.image_path_label.grid(row=2, column=2, columnspan=5, sticky="ew", pady=(12, 0), padx=(10, 0))

        # Options row
        self.openai_model_label = ttk.Label(top, text="OpenAI model:")
        self.openai_model_label.grid(row=3, column=0, sticky="w", pady=(12, 0))

        self.openai_model_var = tk.StringVar(value=OPENAI_IMAGE_MODELS[0])
        self.openai_model_combo = ttk.Combobox(
            top,
            textvariable=self.openai_model_var,
            values=OPENAI_IMAGE_MODELS,
            state="readonly",
            width=20,
        )
        self.openai_model_combo.grid(row=3, column=1, sticky="w", pady=(12, 0), padx=(0, 15))

        self.aspect_label = ttk.Label(top, text="Grok aspect ratio:")
        self.aspect_label.grid(row=3, column=2, sticky="w", pady=(12, 0))

        self.aspect_var = tk.StringVar(value="1:1")
        self.aspect_combo = ttk.Combobox(
            top,
            textvariable=self.aspect_var,
            values=XAI_ASPECT_RATIOS,
            state="readonly",
            width=10,
        )
        self.aspect_combo.grid(row=3, column=3, sticky="w", pady=(12, 0), padx=(0, 15))

        self.generate_btn = ttk.Button(top, text="Generate", command=self.start_generation)
        self.generate_btn.grid(row=3, column=4, sticky="w", pady=(12, 0), padx=(0, 8))

        self.clear_btn = ttk.Button(top, text="Clear Results", command=self.clear_results)
        self.clear_btn.grid(row=3, column=5, sticky="w", pady=(12, 0))

        top.columnconfigure(6, weight=1)

        # ---------------- Status ----------------
        self.status_var = tk.StringVar(value="Ready.")
        status_frame = ttk.Frame(self, padding=(12, 0, 12, 8))
        status_frame.pack(fill="x")
        ttk.Label(status_frame, textvariable=self.status_var).pack(anchor="w")

        # ---------------- Source preview ----------------
        self.source_frame = ttk.LabelFrame(self, text="Selected Source Image", padding=10, height=650)
        self.source_frame.pack_propagate(False)
        self.source_frame.pack(fill="both", padx=12, pady=(0, 8))

        self.source_image_label = ttk.Label(self.source_frame, text="No image selected.", anchor="center")
        self.source_image_label.pack(fill="both", expand=True)

        # ---------------- Results area ----------------
        content = ttk.Frame(self, padding=(12, 0, 12, 12))
        content.pack(fill="both", expand=True)

        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, weight=1)
        content.rowconfigure(0, weight=1)

        self.left_panel = ttk.LabelFrame(content, text="OpenAI GPT Image", padding=10)
        self.left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        self.right_panel = ttk.LabelFrame(content, text="xAI Grok Image", padding=10)
        self.right_panel.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        # Left panel widgets
        self.openai_image_label = ttk.Label(self.left_panel, text="No image yet.", anchor="center")
        self.openai_text_box = ScrolledText(self.left_panel, wrap="word")
        self.openai_text_box.configure(state="disabled")

        # Right panel widgets
        self.xai_image_label = ttk.Label(self.right_panel, text="No image yet.", anchor="center")
        self.xai_text_box = ScrolledText(self.right_panel, wrap="word")
        self.xai_text_box.configure(state="disabled")

    def _update_mode_ui(self):
        mode = self.mode_var.get()

        # Hide everything first
        self.prompt_label.grid_remove()
        self.prompt_box.grid_remove()

        self.image_input_label.grid_remove()
        self.browse_btn.grid_remove()
        self.image_path_label.grid_remove()

        self.openai_model_label.grid_remove()
        self.openai_model_combo.grid_remove()
        self.aspect_label.grid_remove()
        self.aspect_combo.grid_remove()

        self.source_frame.pack_forget()

        self.openai_image_label.pack_forget()
        self.xai_image_label.pack_forget()
        self.openai_text_box.pack_forget()
        self.xai_text_box.pack_forget()

        if mode == "text_to_image":
            self.prompt_label.grid(row=1, column=0, sticky="nw", pady=(12, 0), padx=(0, 8))
            self.prompt_box.grid(row=1, column=1, columnspan=6, sticky="nsew", pady=(12, 0))

            self.openai_model_label.grid(row=3, column=0, sticky="w", pady=(12, 0))
            self.openai_model_combo.grid(row=3, column=1, sticky="w", pady=(12, 0), padx=(0, 15))
            self.aspect_label.grid(row=3, column=2, sticky="w", pady=(12, 0))
            self.aspect_combo.grid(row=3, column=3, sticky="w", pady=(12, 0), padx=(0, 15))

            self.left_panel.configure(text="OpenAI GPT Image")
            self.right_panel.configure(text="xAI Grok Image")

            self.openai_image_label.pack(fill="both", expand=True)
            self.xai_image_label.pack(fill="both", expand=True)

        else:
            self.image_input_label.grid(row=2, column=0, sticky="w", pady=(12, 0), padx=(0, 8))
            self.browse_btn.grid(row=2, column=1, sticky="w", pady=(12, 0))
            self.image_path_label.grid(row=2, column=2, columnspan=5, sticky="ew", pady=(12, 0), padx=(10, 0))

            self.source_frame.pack(fill="both", padx=12, pady=(0, 8))

            self.left_panel.configure(text="OpenAI Description")
            self.right_panel.configure(text="xAI Description")

            self.openai_text_box.pack(fill="both", expand=True)
            self.xai_text_box.pack(fill="both", expand=True)

            if self.selected_image_path:
                self._show_source_preview()

    def choose_image(self):
        file_path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg"),
                ("PNG files", "*.png"),
                ("JPEG files", "*.jpg *.jpeg"),
            ],
        )

        if not file_path:
            return

        ext = os.path.splitext(file_path)[1].lower()
        if ext not in ALLOWED_IMAGE_EXTS:
            messagebox.showerror("Unsupported file", "Please choose a PNG or JPG/JPEG image.")
            return

        try:
            file_size = os.path.getsize(file_path)
        except OSError:
            messagebox.showerror("File error", "Could not read the selected file.")
            return

        if file_size > MAX_IMAGE_SIZE_BYTES:
            messagebox.showerror(
                "File too large",
                "Please choose an image that is 20 MB or smaller."
            )
            return

        self.selected_image_path = file_path
        self.image_path_var.set(file_path)
        self._show_source_preview()
        self.status_var.set("Image selected.")

    def clear_results(self):
        self.openai_raw = None
        self.xai_raw = None
        self.openai_photo = None
        self.xai_photo = None

        self.openai_image_label.configure(image="", text="No image yet.")
        self.xai_image_label.configure(image="", text="No image yet.")

        self._set_textbox_text(self.openai_text_box, "")
        self._set_textbox_text(self.xai_text_box, "")

        self.status_var.set("Results cleared.")

    def start_generation(self):
        if not OPENAI_API_KEY:
            messagebox.showerror("Missing key", "OPENAI_API_KEY was not found in your keys.env file.")
            return

        if not XAI_API_KEY:
            messagebox.showerror("Missing key", "XAI_API_KEY was not found in your keys.env file.")
            return

        mode = self.mode_var.get()

        self.generate_btn.configure(state="disabled")

        if mode == "text_to_image":
            prompt_text = self.prompt_box.get("1.0", "end").strip()

            if not prompt_text:
                self.generate_btn.configure(state="normal")
                messagebox.showerror("Missing prompt", "Please enter a prompt.")
                return

            self.status_var.set("Generating images...")
            self.openai_image_label.configure(image="", text="Generating OpenAI image...")
            self.xai_image_label.configure(image="", text="Generating xAI image...")

            thread = threading.Thread(
                target=self._generate_images_worker,
                args=(prompt_text, self.openai_model_var.get(), self.aspect_var.get()),
                daemon=True,
            )
            thread.start()

        else:
            if not self.selected_image_path:
                self.generate_btn.configure(state="normal")
                messagebox.showerror("Missing image", "Please choose an image first.")
                return

            self.status_var.set("Describing image...")
            self._set_textbox_text(self.openai_text_box, "Generating OpenAI description...")
            self._set_textbox_text(self.xai_text_box, "Generating xAI description...")

            thread = threading.Thread(
                target=self._describe_images_worker,
                args=(self.selected_image_path,),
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
            lambda: self._finish_text_to_image(
                openai_result, xai_result, openai_error, xai_error
            )
        )

    def _describe_images_worker(self, file_path: str):
        openai_text = None
        xai_text = None
        openai_error = None
        xai_error = None

        try:
            openai_text = describe_openai_image(file_path)
        except Exception as e:
            openai_error = str(e)

        try:
            xai_text = describe_xai_image(file_path)
        except Exception as e:
            xai_error = str(e)

        self.after(
            0,
            lambda: self._finish_image_to_text(
                openai_text, xai_text, openai_error, xai_error
            )
        )

    def _finish_text_to_image(self, openai_bytes, xai_bytes, openai_error, xai_error):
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

        self.status_var.set(" | ".join(messages) if messages else "Both requests failed.")

    def _finish_image_to_text(self, openai_text, xai_text, openai_error, xai_error):
        self.generate_btn.configure(state="normal")
        messages = []

        if openai_text:
            self._set_textbox_text(self.openai_text_box, openai_text)
            messages.append("OpenAI done")
        else:
            self._set_textbox_text(
                self.openai_text_box,
                f"OpenAI error:\n{openai_error or 'Unknown error'}"
            )

        if xai_text:
            self._set_textbox_text(self.xai_text_box, xai_text)
            messages.append("xAI done")
        else:
            self._set_textbox_text(
                self.xai_text_box,
                f"xAI error:\n{xai_error or 'Unknown error'}"
            )

        self.status_var.set(" | ".join(messages) if messages else "Both requests failed.")

    def _set_textbox_text(self, textbox: ScrolledText, text: str):
        textbox.configure(state="normal")
        textbox.delete("1.0", "end")
        textbox.insert("1.0", text)
        textbox.configure(state="disabled")

    def _show_source_preview(self):
        if not self.selected_image_path:
            self.source_image_label.configure(image="", text="No image selected.")
            return

        try:
            img = Image.open(self.selected_image_path)
            display = self._fit_image_to_label(img, self.source_image_label, max_height_cap=450)
            photo = ImageTk.PhotoImage(display)
            self.source_photo = photo
            self.source_image_label.configure(image=photo, text="")
        except Exception as e:
            self.source_image_label.configure(image="", text=f"Preview error:\n{e}")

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

    def _fit_image_to_label(self, image: Image.Image, label: ttk.Label, max_height_cap=None) -> Image.Image:
        label.update_idletasks()

        max_w = max(label.winfo_width() - 10, 200)
        max_h = max(label.winfo_height() - 10, 200)

        if max_height_cap is not None:
            max_h = min(max_h, max_height_cap)

        img = image.copy()
        img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        return img

    def _on_resize(self, _event):
        if self.mode_var.get() == "text_to_image":
            if self.openai_raw:
                self._show_image(self.openai_raw, self.openai_image_label, is_openai=True)
            if self.xai_raw:
                self._show_image(self.xai_raw, self.xai_image_label, is_openai=False)
        else:
            if self.selected_image_path:
                self._show_source_preview()


if __name__ == "__main__":
    app = ImageCompareApp()
    app.mainloop()
