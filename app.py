import gradio as gr
from model import predict_disease
from chatbot import get_farming_advice

def florafix_pipeline(image):
    disease = predict_disease(image)
    advice = get_farming_advice(disease)
    return disease, advice

gr.Interface(
    fn=florafix_pipeline,
    inputs=gr.Image(type="numpy", label="Upload Leaf Image"),
    outputs=[
        gr.Label(label="Detected Disease"),
        gr.Textbox(label="Farmer Advisory", lines=15)
    ],
    title="FloraFix – Plant Disease Advisory System",
    description="Upload a leaf image to detect plant disease and receive offline farming advice."
).launch()
