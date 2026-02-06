import gradio as gr
from fastai.vision.all import *

learn = load_learner("instrument_classifier.pkl")

def classify(img):
    pred, pred_idx, probs = learn.predict(img)
    return {learn.dls.vocab[i]: float(probs[i]) for i in range(len(probs))}

demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3),
    title="Musical Instrument Classifier",
    description="Upload a photo of a musical instrument and I will predict what it is."
)

demo.queue()
demo.launch()
