import gradio as gr
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

# Load the saved CNN once when the app starts
model = tf.keras.models.load_model("models/mnist_cnn.keras")


def preprocess_image(sketch):
    """Convert a Sketchpad drawing into an MNIST-style (1, 28, 28, 1) tensor."""
    if sketch is None:
        return None

    # Gradio 4/5 passes a dict containing the "composite" canvas array
    img_array = sketch["composite"] if isinstance(sketch, dict) else sketch
    if img_array is None:
        return None

    # Place the RGBA drawing onto a solid white background, then convert to grayscale
    pil_img = Image.fromarray(img_array.astype("uint8")).convert("RGBA")
    white_bg = Image.new("RGBA", pil_img.size, (255, 255, 255, 255))
    composited = Image.alpha_composite(white_bg, pil_img).convert("L")

    # Invert colors so the digit is white on a black background (MNIST format)
    inverted = ImageOps.invert(composited)

    # Ignore blank canvases
    if np.max(np.array(inverted)) < 15:
        return None

    bbox = inverted.getbbox()
    if bbox is None:
        return None

    # Crop tight to the drawn digit and pad into a square to keep aspect ratio
    cropped = inverted.crop(bbox)
    max_side = max(cropped.size)
    square = Image.new("L", (max_side, max_side), 0)
    offset = ((max_side - cropped.width) // 2, (max_side - cropped.height) // 2)
    square.paste(cropped, offset)

    # Resize digit to 20x20 and center it in a 28x28 frame (4px margin)
    resized = square.resize((20, 20), Image.Resampling.LANCZOS)
    canvas_28 = Image.new("L", (28, 28), 0)
    canvas_28.paste(resized, (4, 4))

    # Normalize to [0, 1] and add batch + channel dimensions
    arr = np.array(canvas_28, dtype="float32") / 255.0
    return arr.reshape(1, 28, 28, 1)


def predict_digit(sketch):
    processed = preprocess_image(sketch)
    if processed is None:
        return {}

    preds = model.predict(processed, verbose=0)[0]
    return {str(digit): float(prob) for digit, prob in enumerate(preds)}


demo = gr.Interface(
    fn=predict_digit,
    inputs=gr.Sketchpad(
        type="numpy",
        image_mode="RGBA",
        canvas_size=(280, 280),
        brush=gr.Brush(default_size=18, colors=["#000000"], color_mode="fixed"),
        label="Draw a Digit (0-9)",
    ),
    outputs=gr.Label(num_top_classes=3, label="Top Predictions"),
    title="Handwritten Digit Recognizer (MNIST CNN)",
    description="Draw a single digit (0-9) with your mouse to see real-time predictions from the trained CNN.",
    live=True,
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)